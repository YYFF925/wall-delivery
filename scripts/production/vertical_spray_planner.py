#!/usr/bin/env python3
"""General wall-frame vertical up-and-down (上下喷涂) trajectory planner for P320_Max,
featuring 4-layer deterministic perturbations and a 4-layer zero-collision safety gate
(self-collision + environment + IK/smoothness + 6-camera raycast occlusion).

Also provides:
  - DynamicPaintWall3D (horizontal-fan Beer-Lambert live latex paint on any wall normal)
  - inject_horizontal_spray_mist (90-deg rotated horizontal airless fan + mist droplets)
  - build_production_model (P320_Max + 3.15 m baked hall + dynamic canvas + light jitter)
  - make_6_cameras_and_poses (6 independent cameras + exact 7D world poses)
"""

from __future__ import annotations

import hashlib
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import cv2
import mujoco
import numpy as np
import yaml
from scipy.spatial import ConvexHull, cKDTree

ROOT = Path(__file__).resolve().parents[2]
FPS = 30
CANVAS_OFFSET = 0.006

# Single source of truth for asymmetric flush-corner insets (also imported by review/audit scripts)
TCP_INSET_L = 0.15
TCP_INSET_R = 0.24
BASE_INSET_L = 0.52
BASE_INSET_R = 0.58


@dataclass
class WallFrame:
    station_id: str
    origin: np.ndarray   # (3,) bottom-left corner on wall face
    normal: np.ndarray   # (3,) unit outward normal into open room
    tangent: np.ndarray  # (3,) unit horizontal vector along wall
    width_m: float
    height_m: float
    is_left_corner: bool
    is_right_corner: bool

    @property
    def R_wall_to_world(self) -> np.ndarray:
        """Columns: [-normal (into wall / robot fwd), -tangent (robot left), +Z (up)]."""
        up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        return np.column_stack([-self.normal, -self.tangent, up])

    def to_world(self, d_n: float, u: float, z: float) -> np.ndarray:
        return self.origin + d_n * self.normal + u * self.tangent + np.array([0.0, 0.0, z], dtype=np.float64)

    def world_to_local(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rel = pts - self.origin[None, :]
        return rel @ self.normal, rel @ self.tangent, pts[:, 2]


def load_robot_profile(profile_path: Path | None = None) -> dict:
    p = profile_path or (ROOT / "configs" / "robots" / "p320_max_spray.yaml")
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def load_wall_stations(catalog_path: Path | None = None) -> list[WallFrame]:
    p = catalog_path or (ROOT / "configs" / "wall_stations_3m2.json")
    raw = json.loads(p.read_text(encoding="utf-8"))
    out = []
    for item in raw:
        out.append(
            WallFrame(
                station_id=item["station_id"],
                origin=np.asarray(item["origin"], dtype=np.float64),
                normal=np.asarray(item["normal"], dtype=np.float64),
                tangent=np.asarray(item["tangent"], dtype=np.float64),
                width_m=float(item["width_m"]),
                height_m=float(item["height_m"]),
                is_left_corner=bool(item.get("is_left_corner", False)),
                is_right_corner=bool(item.get("is_right_corner", False)),
            )
        )
    return out


def _lerp(a: float, b: float, s: float) -> float:
    return a + (b - a) * s


def _lerp_vec(a: np.ndarray, b: np.ndarray, s: float) -> np.ndarray:
    return a + (b - a) * s


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, float(t)))
    return t * t * (3.0 - 2.0 * t)


def _quat_from_yaw(yaw: float) -> np.ndarray:
    return np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)], dtype=np.float64)


def _lookat_cam(eye: np.ndarray | list[float], tgt: np.ndarray | list[float]) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    e = np.asarray(eye, dtype=np.float64)
    t = np.asarray(tgt, dtype=np.float64)
    v = t - e
    dist = float(np.linalg.norm(v))
    cam.lookat[:] = t
    cam.distance = max(0.15, dist)
    cam.azimuth = float(np.degrees(np.arctan2(v[1], v[0])))
    cam.elevation = float(np.degrees(np.arcsin(np.clip(v[2] / max(dist, 1e-6), -1.0, 1.0))))
    return cam


def _camera_pose_7d(eye: np.ndarray, tgt: np.ndarray) -> np.ndarray:
    """Return [x, y, z, qx, qy, qz, qw] camera world pose (matching datasetTest1.zip convention)."""
    e = np.asarray(eye, dtype=np.float64)
    t = np.asarray(tgt, dtype=np.float64)
    fwd = t - e
    fwd /= max(float(np.linalg.norm(fwd)), 1e-8)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(fwd, world_up))) > 0.99:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    right /= max(float(np.linalg.norm(right)), 1e-8)
    up = np.cross(right, fwd)
    # OpenGL/MuJoCo camera axes: +X right, +Y up, -Z forward
    R = np.column_stack([right, up, -fwd])
    quat_wxyz = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat_wxyz, R.ravel())
    # datasetTest1.zip uses [x, y, z, qx, qy, qz, qw]
    return np.array(
        [e[0], e[1], e[2], quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]],
        dtype=np.float32,
    )


def _solve_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    site_id: int,
    arm_qadr: list[int],
    arm_dadr: list[int],
    arm_ranges: np.ndarray,
    target_pos: np.ndarray,
    target_R: np.ndarray,
    q_init: np.ndarray,
    max_iters: int = 55,
    damping: float = 0.015,
) -> tuple[np.ndarray, float, float]:
    q = np.clip(q_init.copy(), arm_ranges[:, 0], arm_ranges[:, 1])
    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)
    pos_err = 0.0
    rot_err = 0.0
    for _ in range(max_iters):
        for i, qa in enumerate(arm_qadr):
            data.qpos[qa] = q[i]
        mujoco.mj_forward(model, data)
        cur_p = data.site_xpos[site_id]
        cur_R = data.site_xmat[site_id].reshape(3, 3)
        ep = target_pos - cur_p
        # Orientation error in world frame
        R_err = target_R @ cur_R.T
        q_err = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(q_err, R_err.ravel())
        if q_err[0] < 0.0:
            q_err = -q_err
        er = 2.0 * q_err[1:4] * (1.0 / max(float(np.linalg.norm(q_err[1:4])), 1e-12)) * math.atan2(
            float(np.linalg.norm(q_err[1:4])), float(q_err[0])
        )
        pos_err = float(np.linalg.norm(ep))
        rot_err = float(np.linalg.norm(er))
        if pos_err < 0.0009 and rot_err < 0.008:
            break
        mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
        J = np.vstack([jacp[:, arm_dadr], 0.35 * jacr[:, arm_dadr]])
        err = np.concatenate([ep, 0.35 * er])
        JJt = J @ J.T + (damping ** 2) * np.eye(6, dtype=np.float64)
        dq = J.T @ np.linalg.solve(JJt, err)
        max_dq = float(np.max(np.abs(dq)))
        if max_dq > 0.25:
            dq *= 0.25 / max_dq
        q = np.clip(q + dq, arm_ranges[:, 0], arm_ranges[:, 1])
    for i, qa in enumerate(arm_qadr):
        data.qpos[qa] = q[i]
    mujoco.mj_forward(model, data)
    return q, pos_err, rot_err


def _write_wall_canvas_obj(path: Path, wall: WallFrame, canvas_w: float, canvas_h: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    p00 = wall.to_world(CANVAS_OFFSET, 0.0, 0.0)
    p10 = wall.to_world(CANVAS_OFFSET, canvas_w, 0.0)
    p11 = wall.to_world(CANVAS_OFFSET, canvas_w, canvas_h)
    p01 = wall.to_world(CANVAS_OFFSET, 0.0, canvas_h)
    n = wall.normal
    # Ensure outward winding matches wall.normal
    e1 = p10 - p00
    e2 = p11 - p00
    if float(np.dot(np.cross(e1, e2), n)) >= 0.0:
        f1, f2 = "f 1/1/1 2/2/1 3/3/1", "f 1/1/1 3/3/1 4/4/1"
    else:
        f1, f2 = "f 1/1/1 4/4/1 3/3/1", "f 1/1/1 3/3/1 2/2/1"
    text = f"""# Dynamic vertical-spray paint canvas for {wall.station_id}
v {p00[0]:.5f} {p00[1]:.5f} {p00[2]:.5f}
v {p10[0]:.5f} {p10[1]:.5f} {p10[2]:.5f}
v {p11[0]:.5f} {p11[1]:.5f} {p11[2]:.5f}
v {p01[0]:.5f} {p01[1]:.5f} {p01[2]:.5f}
vt 0.0 0.0
vt 1.0 0.0
vt 1.0 1.0
vt 0.0 1.0
vn {n[0]:.5f} {n[1]:.5f} {n[2]:.5f}
{f1}
{f2}
"""
    path.write_text(text, encoding="utf-8")


WALL_PALETTE_PRESETS = [
    {
        "id": "default_putty",
        "lum": 155.0,
        "rgb_off": (1.5, 0.0, -3.5),
        "grain": (7.0, 4.0, 2.8),
        "paint_rgb": (220.0, 222.0, 221.0),
        "key_diff": (0.79, 0.76, 0.72),
        "head_amb": (0.36, 0.36, 0.38),
    },
    {
        "id": "cement_mortar",
        "lum": 131.0,
        "rgb_off": (-1.5, -0.5, 1.5),
        "grain": (8.5, 5.5, 4.2),
        "paint_rgb": (224.0, 225.0, 224.0),
        "key_diff": (0.76, 0.77, 0.78),
        "head_amb": (0.34, 0.35, 0.37),
    },
    {
        "id": "warm_gypsum",
        "lum": 163.0,
        "rgb_off": (5.0, 1.5, -5.0),
        "grain": (6.0, 3.2, 2.2),
        "paint_rgb": (226.0, 223.0, 217.0),
        "key_diff": (0.83, 0.78, 0.72),
        "head_amb": (0.38, 0.36, 0.35),
    },
    {
        "id": "cool_primer",
        "lum": 146.0,
        "rgb_off": (-2.5, 0.0, 3.5),
        "grain": (6.5, 3.8, 2.6),
        "paint_rgb": (218.0, 221.0, 225.0),
        "key_diff": (0.77, 0.79, 0.82),
        "head_amb": (0.35, 0.36, 0.39),
    },
]


def select_wall_palette(seed: int) -> dict:
    return WALL_PALETTE_PRESETS[int(seed) % len(WALL_PALETTE_PRESETS)]


def _generate_raw_putty_texture(w: int, h: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pal = select_wall_palette(seed)
    base_lum = float(pal["lum"]) + float(rng.uniform(-4.0, 4.0))
    g1, g2, g3 = pal["grain"]
    ro, go, bo = pal["rgb_off"]
    n_lo = cv2.GaussianBlur(rng.normal(0.0, 1.0, (max(4, h // 8), max(4, w // 8))).astype(np.float32), (0, 0), 2.2)
    n_lo = cv2.resize(n_lo, (w, h), interpolation=cv2.INTER_CUBIC)
    n_mid = cv2.GaussianBlur(rng.normal(0.0, 1.0, (max(8, h // 2), max(8, w // 2))).astype(np.float32), (0, 0), 1.4)
    n_mid = cv2.resize(n_mid, (w, h), interpolation=cv2.INTER_LINEAR)
    n_hi = rng.normal(0.0, 1.0, (h, w)).astype(np.float32)

    lum = base_lum + g1 * n_lo + g2 * n_mid + g3 * n_hi
    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    ao_bot = 1.0 - 0.16 * np.clip((y_norm - 0.78) / 0.22, 0.0, 1.0) ** 1.6
    ao_top = 1.0 - 0.06 * np.clip((0.12 - y_norm) / 0.12, 0.0, 1.0) ** 1.4
    lum = lum * ao_bot * ao_top
    rgb = np.stack([lum + ro, lum + go, lum + bo], axis=-1)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _generate_latex_texture(raw_rgb: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 10007)
    pal = select_wall_palette(seed)
    h, w, _ = raw_rgb.shape
    fine = rng.normal(0.0, 1.3, (h, w, 1)).astype(np.float32)
    pr, pg, pb = pal["paint_rgb"]
    tint = float(rng.uniform(-2.0, 2.0))
    paint_base = np.full((h, w, 3), [pr + tint, pg + 0.5 * tint, pb], dtype=np.float32) + fine
    return np.clip(0.83 * paint_base + 0.17 * raw_rgb.astype(np.float32), 0, 255).astype(np.uint8)


class DynamicPaintWall3D:
    """Horizontal-fan Beer-Lambert additive live paint wall aligned to any WallFrame."""

    def __init__(
        self,
        model: mujoco.MjModel,
        canvas_w: float,
        canvas_h: float,
        sweep_speed: float,
        seed: int,
        tex_name: str = "tex_paint_canvas",
    ) -> None:
        self.model = model
        self.canvas_w = canvas_w
        self.canvas_h = canvas_h
        self.tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, tex_name)
        if self.tid < 0:
            raise RuntimeError(f"Texture {tex_name} not found")
        self.adr = int(model.tex_adr[self.tid])
        self.w = int(model.tex_width[self.tid])
        self.h = int(model.tex_height[self.tid])

        self.palette_id = select_wall_palette(seed)["id"]
        self.raw = _generate_raw_putty_texture(self.w, self.h, seed)
        self.painted = _generate_latex_texture(self.raw, seed)
        self.thickness = np.zeros((self.h, self.w), dtype=np.float32)
        self.coverage = np.zeros((self.h, self.w), dtype=np.float32)
        self.current = self.raw.copy()
        self.prev_uz: tuple[float, float] | None = None

        # Horizontal fan brush (rotated 90 deg for VERTICAL up-and-down spraying!)
        px_per_m_u = self.w / max(canvas_w, 0.5)
        px_per_m_z = self.h / max(canvas_h, 0.5)
        self.ru = max(8, int(round(0.20 * px_per_m_u)))   # ~0.40 m wide horizontal fan
        self.rz = max(6, int(round(0.095 * px_per_m_z)))  # ~0.19 m soft vertical footprint
        zz, uu = np.mgrid[-self.rz : self.rz + 1, -self.ru : self.ru + 1].astype(np.float32)
        dist = ((uu / max(self.ru * 0.72, 1.0)) ** 4) + ((zz / max(self.rz * 0.65, 1.0)) ** 2)
        # Speed-invariant amplitude so 0.11..0.22 m/s all build rich uniform coat
        amp = 0.46 * (sweep_speed / 0.52)
        self.stamp = np.exp(-1.5 * dist).astype(np.float32) * amp
        self.dirty = True

    def reset_stroke(self) -> None:
        self.prev_uz = None

    def _deposit(self, u_m: float, z_m: float, scale: float) -> None:
        u = u_m / self.canvas_w
        v = z_m / self.canvas_h
        if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
            return
        cx = int(round(u * (self.w - 1)))
        cy = int(round((1.0 - v) * (self.h - 1)))
        x0, x1 = max(0, cx - self.ru), min(self.w, cx + self.ru + 1)
        y0, y1 = max(0, cy - self.rz), min(self.h, cy + self.rz + 1)
        if x1 <= x0 or y1 <= y0:
            return
        sx0 = x0 - (cx - self.ru)
        sx1 = sx0 + (x1 - x0)
        sy0 = y0 - (cy - self.rz)
        sy1 = sy0 + (y1 - y0)

        pt = self.thickness[y0:y1, x0:x1]
        pt += self.stamp[sy0:sy1, sx0:sx1] * scale
        cov = 1.0 - np.exp(-2.6 * pt)
        self.coverage[y0:y1, x0:x1] = cov
        a = cov[..., None]
        blended = self.raw[y0:y1, x0:x1].astype(np.float32) * (1.0 - a) + self.painted[y0:y1, x0:x1].astype(np.float32) * a
        self.current[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)
        self.dirty = True

    def apply_spray(self, u_m: float, z_m: float, intensity: float = 1.0) -> None:
        if self.prev_uz is not None:
            pu, pz = self.prev_uz
            if math.hypot(u_m - pu, z_m - pz) < 0.12:
                n_sub = 4
                sc = intensity * (1.0 / n_sub)
                for k in range(1, n_sub + 1):
                    f = k / n_sub
                    self._deposit(pu + (u_m - pu) * f, pz + (z_m - pz) * f, sc)
            else:
                self._deposit(u_m, z_m, intensity)
        else:
            self._deposit(u_m, z_m, intensity)
        self.prev_uz = (u_m, z_m)

    def upload_if_dirty(self, mjr_context: mujoco.MjrContext) -> None:
        if not self.dirty:
            return
        self.model.tex_data[self.adr : self.adr + self.w * self.h * 3] = self.current.ravel()
        mujoco.mjr_uploadTexture(self.model, mjr_context, self.tid)
        self.dirty = False


# Deterministic mist particle seeds (horizontal wide fan for vertical spraying!)
_MRNG = np.random.default_rng(2027)
_N_MIST = 150
_M_PHASE = _MRNG.random(_N_MIST)
_M_FAN_U = _MRNG.uniform(-1.0, 1.0, _N_MIST)
_M_SPREAD_Z = _MRNG.normal(0.0, 0.24, _N_MIST)
_M_SPEED = _MRNG.uniform(2.8, 4.2, _N_MIST)


def _add_mist_geom(scene: mujoco.MjvScene, gtype: int, size: np.ndarray, pos: np.ndarray, mat: np.ndarray, rgba: np.ndarray) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, gtype, size, pos, mat.ravel(), rgba)
    g.category = mujoco.mjtCatBit.mjCAT_DECOR
    g.emission = 0.90
    g.specular = 0.0
    g.shininess = 0.0
    g.reflectance = 0.0
    scene.ngeom += 1


def inject_horizontal_spray_mist(
    scene: mujoco.MjvScene,
    tcp_pos: np.ndarray,
    nozzle_dir: np.ndarray,
    wall_tangent: np.ndarray,
    reach: float,
    spray_alpha: float,
    time_s: float,
) -> None:
    """90-deg rotated horizontal wide airless fan matching vertical up-and-down spraying."""
    if spray_alpha <= 0.01:
        return
    reach = max(0.08, float(reach))
    ax = np.asarray(nozzle_dir, dtype=np.float64)
    ax /= max(float(np.linalg.norm(ax)), 1e-6)
    ay = np.asarray(wall_tangent, dtype=np.float64)
    ay = ay - np.dot(ay, ax) * ax
    ay /= max(float(np.linalg.norm(ay)), 1e-6)
    az = np.cross(ax, ay)
    fan_half_w = 0.165
    id_mat = np.eye(3, dtype=np.float64)

    for frac in np.linspace(-0.92, 0.92, 9):
        for seg in range(3):
            t0, t1 = seg / 3.0, (seg + 1) / 3.0
            tm = 0.5 * (t0 + t1)
            ps = tcp_pos + (t0 * reach) * ax + (frac * fan_half_w * t0) * ay
            pe = tcp_pos + (t1 * reach) * ax + (frac * fan_half_w * t1) * ay
            mid = 0.5 * (ps + pe)
            vec = pe - ps
            length = float(np.linalg.norm(vec))
            rax = vec / max(length, 1e-6)
            ray = np.asarray(wall_tangent, dtype=np.float64)
            ray = ray - np.dot(ray, rax) * rax
            ray /= max(float(np.linalg.norm(ray)), 1e-6)
            raz = np.cross(rax, ray)
            rR = np.column_stack([rax, ray, raz])
            ry = 0.004 + 0.015 * tm
            rz = 0.002 + 0.007 * tm
            core_w = 1.0 - 0.42 * abs(float(frac))
            alpha = spray_alpha * core_w * (0.24 * (1.0 - 0.65 * tm))
            _add_mist_geom(
                scene, mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                np.array([0.60 * length, ry, rz], dtype=np.float64), mid, rR,
                np.array([0.92, 0.96, 1.0, alpha], dtype=np.float32),
            )

    for i in range(_N_MIST):
        u = (_M_PHASE[i] + time_s * _M_SPEED[i]) % 1.0
        pos = tcp_pos + (u * reach) * ax + (_M_FAN_U[i] * fan_half_w * (u ** 0.92)) * ay + (_M_SPREAD_Z[i] * 0.042 * u) * az
        rad = 0.0018 + 0.0040 * u
        alpha = spray_alpha * 0.42 * min(1.0, u * 6.0) * (1.0 - 0.70 * u)
        _add_mist_geom(
            scene, mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([rad, rad, rad], dtype=np.float64), pos, id_mat,
            np.array([0.94, 0.97, 1.0, alpha], dtype=np.float32),
        )


def build_production_model(
    profile: dict,
    wall: WallFrame,
    canvas_obj_path: Path,
    seed: int,
    tex_w: int = 1024,
    tex_h: int = 512,
    fov_deg: float = 52.0,
) -> mujoco.MjModel:
    rng = np.random.default_rng(seed + 5003)
    pal = select_wall_palette(seed)
    robot_xml = ROOT / profile["model_xml"]
    scene_xml = ROOT / profile["scene_xml"]
    spec = mujoco.MjSpec.from_file(str(robot_xml))
    spec.visual.global_.offwidth = int(profile["video_width"])
    spec.visual.global_.offheight = int(profile["video_height"])
    spec.visual.global_.fovy = float(fov_deg)
    ha = pal["head_amb"]
    hj = float(rng.uniform(-0.015, 0.015))
    spec.visual.headlight.ambient[:] = [ha[0] + hj, ha[1] + hj, ha[2] + hj]
    dif = float(rng.uniform(0.44, 0.54))
    spec.visual.headlight.diffuse[:] = [dif, dif - 0.01, dif - 0.04]
    spec.visual.headlight.specular[:] = [0.22, 0.22, 0.22]
    spec.visual.quality.shadowsize = 2048
    spec.visual.map.znear = 0.002
    spec.visual.map.zfar = 3.5
    spec.stat.center[:] = wall.to_world(2.0, 0.5 * wall.width_m, 1.5)
    spec.stat.extent = 40.0

    spec.add_texture(
        name="sky_daylight",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.84, 0.87, 0.91],
        rgb2=[0.58, 0.63, 0.70],
        width=512,
        height=512,
    )

    scene_dir = scene_xml.parent
    sroot = ET.parse(scene_xml).getroot()
    for m_el in sroot.findall("./asset/mesh"):
        me = spec.add_mesh(name=m_el.attrib["name"], file=str((scene_dir / m_el.attrib["file"]).resolve()))
        if m_el.attrib.get("inertia") == "shell":
            me.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    for t_el in sroot.findall("./asset/texture"):
        spec.add_texture(
            name=t_el.attrib["name"],
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            file=str((scene_dir / t_el.attrib["file"]).resolve()),
        )
    for mat_el in sroot.findall("./asset/material"):
        mat = spec.add_material(name=mat_el.attrib["name"])
        if "texture" in mat_el.attrib:
            mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = mat_el.attrib["texture"]
        if "rgba" in mat_el.attrib:
            mat.rgba[:] = [float(x) for x in mat_el.attrib["rgba"].split()]
        if "emission" in mat_el.attrib:
            mat.emission = float(mat_el.attrib["emission"])
        if "specular" in mat_el.attrib:
            mat.specular = float(mat_el.attrib["specular"])
        if "shininess" in mat_el.attrib:
            mat.shininess = float(mat_el.attrib["shininess"])
        if "reflectance" in mat_el.attrib:
            mat.reflectance = float(mat_el.attrib["reflectance"])

    wb = spec.worldbody
    for g_el in sroot.findall("./worldbody/geom"):
        gtype = g_el.attrib["type"]
        if gtype == "plane":
            wb.add_geom(
                name=g_el.attrib["name"],
                type=mujoco.mjtGeom.mjGEOM_PLANE,
                pos=[float(x) for x in g_el.attrib["pos"].split()],
                size=[float(x) for x in g_el.attrib["size"].split()],
                group=int(g_el.attrib.get("group", 3)),
                contype=int(g_el.attrib.get("contype", 1)),
                conaffinity=int(g_el.attrib.get("conaffinity", 1)),
            )
        elif gtype == "mesh":
            wb.add_geom(
                name=g_el.attrib["name"],
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=g_el.attrib["mesh"],
                material=g_el.attrib["material"],
                group=int(g_el.attrib.get("group", 2)),
                contype=0,
                conaffinity=0,
            )

    _write_wall_canvas_obj(canvas_obj_path, wall, wall.width_m, float(profile["wall_height"]))
    cm = spec.add_mesh(name="paint_canvas_mesh", file=str(canvas_obj_path.resolve()))
    cm.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
    spec.add_texture(
        name="tex_paint_canvas",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
        rgb1=[0.7, 0.7, 0.7],
        width=tex_w,
        height=tex_h,
    )
    pmat = spec.add_material(name="mat_paint_canvas")
    pmat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "tex_paint_canvas"
    pmat.emission = 0.24
    pmat.specular = 0.03
    pmat.shininess = 0.08
    wb.add_geom(
        name="vis_paint_canvas",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="paint_canvas_mesh",
        material="mat_paint_canvas",
        group=2,
        contype=0,
        conaffinity=0,
    )

    # Perturbed overhead key & fill lighting aligned relative to wall frame
    k_pos = wall.to_world(float(rng.uniform(3.2, 4.4)), float(rng.uniform(0.1, 0.5)) * wall.width_m, float(rng.uniform(5.2, 6.2)))
    k_dir = wall.to_world(0.4, 0.5 * wall.width_m, 0.8) - k_pos
    k_dir /= max(float(np.linalg.norm(k_dir)), 1e-6)
    kd = pal["key_diff"]
    kj = float(rng.uniform(-0.02, 0.02))
    wb.add_light(name="hall_key_light", pos=k_pos, dir=k_dir, diffuse=[kd[0] + kj, kd[1] + kj, kd[2] + kj], specular=[0.28, 0.28, 0.28], castshadow=True)

    f_pos = wall.to_world(float(rng.uniform(2.8, 3.8)), float(rng.uniform(0.7, 1.0)) * wall.width_m, 5.0)
    f_dir = wall.to_world(0.5, 0.5 * wall.width_m, 1.2) - f_pos
    f_dir /= max(float(np.linalg.norm(f_dir)), 1e-6)
    wb.add_light(name="hall_fill_light", pos=f_pos, dir=f_dir, diffuse=[0.44, 0.46, 0.50], specular=[0.12, 0.12, 0.12], castshadow=False)

    model = spec.compile()
    fan_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "vis_spray_fan")
    if fan_gid >= 0:
        model.geom_rgba[fan_gid, 3] = 0.0
    return model


def _R_local_pitch_yaw(pitch_deg: float, yaw_deg: float) -> np.ndarray:
    """In wall-local frame where +X = into wall (-normal), +Y = robot left (-tangent), +Z = up."""
    R0 = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    ap = math.radians(-pitch_deg)
    ay = math.radians(yaw_deg)
    cp, sp = math.cos(ap), math.sin(ap)
    cy, sy = math.cos(ay), math.sin(ay)
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ R0


def make_6_cameras_and_poses(
    wall: WallFrame,
    base_u: float,
    lift_val: float,
    tcp_pos: np.ndarray,
    cam_jitter: dict,
    standoff: float,
    work_u_center: float,
    smoke_mode: bool = False,
) -> tuple[list[tuple[str, mujoco.MjvCamera]], dict[str, np.ndarray]]:
    """Build 6 independent cameras & exact 7D world poses [x,y,z,qx,qy,qz,qw]."""
    tz = float(tcp_pos[2])
    j_l = cam_jitter["LeftCamera"]
    j_r = cam_jitter["RightCamera"]
    j_b = cam_jitter["BackCamera"]
    j_t = cam_jitter["TopCamera"]

    u_lo = 0.30
    u_hi = max(0.35, wall.width_m - 0.30)
    side = 1.0 if work_u_center < 0.5 * wall.width_m else -1.0

    # WristCamera: shoulder-height oblique view tracking tool height; when clipped close to robot,
    # smoothly blend forward & slightly up (opt_c) so it never enters the chassis/mast envelope.
    w_u = float(np.clip(base_u + side * 1.24, u_lo, u_hi))
    gap_w = abs(w_u - base_u)
    t_blend = float(np.clip((0.75 - gap_w) / 0.35, 0.0, 1.0))
    w_dn = (standoff - 0.14) * (1.0 - t_blend) + 0.45 * t_blend
    z_orig = float(np.clip(0.75 * tz + 0.50, 0.65, 2.75))
    z_fwd = float(np.clip(tz + 0.40, 0.90, 2.85))
    w_z = z_orig * (1.0 - t_blend) + z_fwd * t_blend
    w_eye = wall.to_world(w_dn, w_u, w_z)
    w_tgt = wall.to_world(0.10, base_u + 0.02, float(np.clip(tz, 0.30, 2.85)))

    # FollowCamera: elevated shoulder-back 3/4 view fitting cleanly in open room
    f_u = float(np.clip(base_u + side * 2.05, u_lo, u_hi))
    f_eye = wall.to_world(standoff + 1.15, f_u, 1.85 + 0.25 * lift_val)
    f_tgt = wall.to_world(max(0.45, standoff - 0.72), base_u + 0.12, 1.48)

    # BackCamera: rear-quarter angle showing chassis, swerve wheels & arm reach
    b_u = float(np.clip(base_u - side * 1.25 + j_b[1], 0.35, max(0.40, wall.width_m - 0.35)))
    b_eye = wall.to_world(standoff + 1.45 + j_b[0], b_u, 1.55 + j_b[2])
    b_tgt = wall.to_world(0.40, base_u, 1.35) + j_b[3:6]

    # LeftCamera & RightCamera: wide framing covering full working wall span
    l_u = float(np.clip(work_u_center + 2.25 + j_l[1], u_lo, u_hi))
    l_eye = wall.to_world(standoff + 1.35 + j_l[0], l_u, 1.92 + j_l[2])
    l_tgt = wall.to_world(0.55, work_u_center, 1.45) + j_l[3:6]

    r_u = float(np.clip(work_u_center - 2.25 + j_r[1], u_lo, u_hi))
    r_eye = wall.to_world(standoff + 1.35 + j_r[0], r_u, 1.92 + j_r[2])
    r_tgt = wall.to_world(0.55, work_u_center, 1.45) + j_r[3:6]

    # TopCamera: elevated overhead view (inside open 3.15 m rooms with no blocking ceiling slab)
    t_eye = wall.to_world(standoff + 2.65 + j_t[0], work_u_center + j_t[1], 5.65 + j_t[2])
    t_tgt = wall.to_world(0.85, work_u_center, 1.25) + j_t[3:6]

    specs = [
        ("WristCamera", w_eye, w_tgt),
        ("FollowCamera", f_eye, f_tgt),
        ("LeftCamera", l_eye, l_tgt),
        ("BackCamera", b_eye, b_tgt),
        ("RightCamera", r_eye, r_tgt),
        ("TopCamera", t_eye, t_tgt),
    ]
    cams = [(name, _lookat_cam(eye, tgt)) for name, eye, tgt in specs]
    poses = {name: _camera_pose_7d(eye, tgt) for name, eye, tgt in specs}
    return cams, poses


def _build_cam_jitter(rng: np.random.Generator) -> dict:
    out = {}
    for name in ("LeftCamera", "RightCamera", "BackCamera", "TopCamera"):
        pos_j = rng.uniform(-0.15, 0.15, size=3)
        # +/- 3 deg lookat offset (~0.15m at 3m distance)
        tgt_j = rng.uniform(-0.12, 0.12, size=3)
        out[name] = np.concatenate([pos_j, tgt_j])
    return out


def probe_side_wall_bounds(model: mujoco.MjModel, wall: WallFrame) -> dict:
    """Raycast laterally from wall midpoint across the full robot work volume (d_n x z)
    to detect flush corners or intruding perpendicular walls/glass/mullions.
    """
    data = mujoco.MjData(model)
    fb_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint")
    if fb_jid >= 0:
        fb_qa = int(model.jnt_qposadr[fb_jid])
        data.qpos[fb_qa : fb_qa + 3] = [0.0, 0.0, -100.0]
    mujoco.mj_forward(model, data)
    geomgroup = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
    geomid = np.array([-1], dtype=np.int32)
    u_mid = 0.5 * wall.width_m
    max_scan = wall.width_m + 3.0
    u_wall_left = -99.0
    u_wall_right = wall.width_m + 99.0
    geom_left = ""
    geom_right = ""
    for dn in (0.12, 0.25, 0.45, 0.85, 1.42, 1.85):
        for z in (0.25, 0.90, 1.55, 2.20, 2.85):
            pt = wall.to_world(dn, u_mid, z)
            # Shoot left (-tangent)
            hit_l = float(mujoco.mj_ray(model, data, pt, -wall.tangent, geomgroup, 1, -1, geomid))
            if 0.0 <= hit_l < max_scan and int(geomid[0]) >= 0:
                gid = int(geomid[0])
                if int(model.geom_bodyid[gid]) == 0 and model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_PLANE:
                    gn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
                    if gn != "vis_paint_canvas":
                        ul = u_mid - hit_l
                        if ul > u_wall_left:
                            u_wall_left = ul
                            geom_left = gn
            # Shoot right (+tangent)
            hit_r = float(mujoco.mj_ray(model, data, pt, wall.tangent, geomgroup, 1, -1, geomid))
            if 0.0 <= hit_r < max_scan and int(geomid[0]) >= 0:
                gid = int(geomid[0])
                if int(model.geom_bodyid[gid]) == 0 and model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_PLANE:
                    gn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
                    if gn != "vis_paint_canvas":
                        ur = u_mid + hit_r
                        if ur < u_wall_right:
                            u_wall_right = ur
                            geom_right = gn
    clear_l = -u_wall_left if u_wall_left > -50.0 else 99.0
    clear_r = (u_wall_right - wall.width_m) if u_wall_right < (wall.width_m + 50.0) else 99.0
    return {
        "u_wall_left": float(u_wall_left),
        "u_wall_right": float(u_wall_right),
        "clear_L_m": round(float(clear_l), 4),
        "clear_R_m": round(float(clear_r), 4),
        "geom_left": geom_left,
        "geom_right": geom_right,
    }


def _plan_single_attempt(
    model: mujoco.MjModel,
    profile: dict,
    wall: WallFrame,
    seed: int,
    smoke_mode: bool = False,
    standoff_bump: float = 0.0,
    full_wall: bool = True,
) -> dict:
    rng = np.random.default_rng(seed)
    tcp_off = float(profile["tcp_wall_offset"])
    lo_s, hi_s = profile["standoff_range"]
    standoff = float(np.clip(rng.uniform(lo_s, hi_s) + standoff_bump, lo_s, hi_s + 0.06))
    yaw_perturb = math.radians(float(rng.uniform(-1.5, 1.5)))
    base_yaw = math.atan2(wall.normal[1], wall.normal[0]) + yaw_perturb
    base_quat = _quat_from_yaw(base_yaw)

    bay_width = float(profile["bay_width"])
    lo_step, hi_step = profile["bay_step_range"]
    left_to_right = bool(rng.random() < 0.5)
    lo_c, hi_c = (5, 5) if smoke_mode else profile["cols_per_bay"]
    n_cols = int(rng.integers(lo_c, hi_c + 1))

    # Lateral side-wall probing & flush-corner inset (P320_Max elbow Joint_04 bulges asymmetrically toward robot right / +u!)
    side_bounds = probe_side_wall_bounds(model, wall)
    u_tcp_lo = max(0.0, side_bounds["u_wall_left"] + TCP_INSET_L) if side_bounds["clear_L_m"] < 0.22 else 0.0
    u_tcp_hi = min(wall.width_m, side_bounds["u_wall_right"] - TCP_INSET_R) if side_bounds["clear_R_m"] < 0.30 else wall.width_m
    u_base_lo = max(0.5 * bay_width, side_bounds["u_wall_left"] + BASE_INSET_L) if side_bounds["clear_L_m"] < BASE_INSET_L else 0.5 * bay_width
    u_base_hi = min(wall.width_m - 0.5 * bay_width, side_bounds["u_wall_right"] - BASE_INSET_R) if side_bounds["clear_R_m"] < BASE_INSET_R else wall.width_m - 0.5 * bay_width

    if (not smoke_mode) and full_wall:
        target_step = float(rng.uniform(lo_step, hi_step))
        base_span = max(0.01, u_base_hi - u_base_lo)
        n_bays = max(2, int(math.ceil(base_span / target_step)) + 1)
        bay_step = base_span / max(1, n_bays - 1)
        if bay_step > 0.74:
            n_bays += 1
            bay_step = base_span / max(1, n_bays - 1)
        if left_to_right:
            u_cur = u_base_lo
            step_dir = 1.0
        else:
            u_cur = u_base_hi
            step_dir = -1.0
        work_u_center = 0.5 * (u_base_lo + u_base_hi)
    else:
        bay_step = float(rng.uniform(lo_step, hi_step))
        max_fit_bays = max(1, int(max(0.0, u_base_hi - u_base_lo) // bay_step) + 1)
        lo_b, hi_b = (1, 1) if smoke_mode else profile["bays_per_episode"]
        n_bays = int(min(max_fit_bays, rng.integers(lo_b, hi_b + 1)))
        start_pad = float(rng.uniform(0.00, min(0.08, max(0.0, u_base_hi - u_base_lo))))
        if left_to_right:
            u_cur = u_base_lo + start_pad
            step_dir = 1.0
        else:
            u_cur = u_base_hi - start_pad
            step_dir = -1.0
        u_cur = float(np.clip(u_cur, u_base_lo, max(u_base_lo, u_base_hi)))
        if u_cur + step_dir * (n_bays - 1) * bay_step < u_base_lo or u_cur + step_dir * (n_bays - 1) * bay_step > u_base_hi:
            step_dir = -step_dir
        work_u_center = u_cur + 0.5 * step_dir * (n_bays - 1) * bay_step

    lo_v, hi_v = profile["sweep_speed_range"]
    sweep_speed = 0.36 if smoke_mode else float(rng.uniform(lo_v, hi_v))
    lo_st, hi_st = profile["step_time_range"]
    step_time = 0.55 if smoke_mode else float(rng.uniform(lo_st, hi_st))
    t_scale = 0.95 if smoke_mode else float(rng.uniform(0.92, 1.18)) * (0.16 / sweep_speed)
    t_scale = float(np.clip(t_scale, 0.90, 1.65))

    # Smooth low-frequency trajectory float (ground micro-unevenness / hose drag)
    ph1, ph2, ph3 = rng.uniform(0.0, 2.0 * math.pi, size=3)
    amp_n = float(rng.uniform(0.003, 0.006))
    amp_u = float(rng.uniform(0.003, 0.006))
    amp_pitch = float(rng.uniform(0.6, 1.5))
    amp_yaw = float(rng.uniform(0.6, 1.5))
    lo_pitch_deg = -27.0 + float(rng.uniform(-2.0, 2.0))
    hi_pitch_deg = 30.0 + float(rng.uniform(-2.0, 2.0))

    # Lower & upper vertical column spans (pitch smoothly ramps at floor/ceiling!)
    def _pitch_for_z(z: float, is_upper: bool) -> float:
        if not is_upper and z < 0.56:
            return lo_pitch_deg * _smoothstep((0.56 - z) / (0.56 - 0.26))
        if is_upper and z > 2.54:
            return hi_pitch_deg * _smoothstep((z - 2.54) / (2.86 - 2.54))
        return 0.0

    lower_lift, upper_lift = float(profile["lift_bounds"][0]), float(profile["lift_bounds"][1])
    z_lo0, z_lo1 = 0.26, 1.58
    z_hi0, z_hi1 = 1.58, 2.86
    # Retract 6 cm during lift_up; retract 14 cm + stow at +24 cm before centered joint-space stow
    safe_dn = tcp_off + 0.06
    stow_dn = tcp_off + 0.24
    stow_z = 0.98

    R_w2w = wall.R_wall_to_world
    data = mujoco.MjData(model)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "spray_tcp")
    fb_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint")])
    lift_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "lift_joint")])
    steer_qadrs = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"steer_{i}")]) for i in range(1, 5)]
    drive_qadrs = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"drive_{i}")]) for i in range(1, 5)]
    arm_qadr, arm_dadr, arm_ranges = [], [], []
    for i in range(1, 7):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"arm_j{i}")
        arm_qadr.append(int(model.jnt_qposadr[jid]))
        arm_dadr.append(int(model.jnt_dofadr[jid]))
        arm_ranges.append(model.jnt_range[jid])
    arm_ranges_np = np.array(arm_ranges, dtype=np.float64)
    wheel_r = float(profile["wheel_radius"])

    q_seed = np.array([0.0, 0.15, -0.25, 0.10, 0.0, 0.0], dtype=np.float64)
    qpos_list, clean_state_list, tcp_list, dir_list, hit_list, phase_list, active_list = [], [], [], [], [], [], []
    ik_errs, rot_errs = [], []
    global_t = 0.0

    def _ik_at(u_base: float, lv: float, d_n: float, u_tcp: float, z_tcp: float, pdeg: float, ydeg: float, seed_q: np.ndarray):
        mujoco.mj_resetData(model, data)
        bp = wall.to_world(standoff, u_base, 0.0)
        data.qpos[fb_qadr : fb_qadr + 3] = bp
        data.qpos[fb_qadr + 3 : fb_qadr + 7] = base_quat
        data.qpos[lift_qadr] = lv
        tgt = wall.to_world(d_n, u_tcp, z_tcp)
        tgt_R = R_w2w @ _R_local_pitch_yaw(pdeg, ydeg)
        return _solve_ik(model, data, site_id, arm_qadr, arm_dadr, arm_ranges_np, tgt, tgt_R, seed_q, max_iters=55)

    def _rec(u_base: float, steer: float, drive: float, lv: float, arm_q: np.ndarray, active: bool, ph: str, pe: float = 0.0, re: float = 0.0):
        nonlocal global_t
        mujoco.mj_resetData(model, data)
        bp = wall.to_world(standoff, u_base, 0.0)
        data.qpos[fb_qadr : fb_qadr + 3] = bp
        data.qpos[fb_qadr + 3 : fb_qadr + 7] = base_quat
        for qa in steer_qadrs:
            data.qpos[qa] = steer
        for qa in drive_qadrs:
            data.qpos[qa] = drive
        data.qpos[lift_qadr] = lv
        for i, qa in enumerate(arm_qadr):
            data.qpos[qa] = arm_q[i]
        mujoco.mj_forward(model, data)
        tp = data.site_xpos[site_id].copy()
        tq = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(tq, data.site_xmat[site_id])
        ndir = -data.site_xmat[site_id].reshape(3, 3)[:, 0].copy()
        # Exact ray-wall hit point in wall-local (u, z)
        denom = max(float(-np.dot(ndir, wall.normal)), 0.25)
        dn_tcp = float(np.dot(tp - wall.origin, wall.normal))
        reach = max(0.08, dn_tcp / denom)
        hp = tp + reach * ndir
        hu = float(np.dot(hp - wall.origin, wall.tangent))
        hz = float(hp[2])
        # Exact 11D datasetTest1.zip state layout!
        st = np.array(
            [bp[0], bp[1], bp[2], lv, arm_q[0], arm_q[1], arm_q[2], arm_q[3], arm_q[4], arm_q[5], float(active)],
            dtype=np.float32,
        )
        qpos_list.append(data.qpos.copy())
        clean_state_list.append(st)
        tcp_list.append(np.concatenate([tp, tq]).astype(np.float32))
        dir_list.append(ndir.astype(np.float32))
        hit_list.append([hu, hz, reach])
        phase_list.append(ph)
        active_list.append(active)
        if active:
            ik_errs.append(pe)
            rot_errs.append(re)
        global_t += 1.0 / FPS

    def _vertical_cols(u_base: float, is_upper: bool, start_left: bool) -> list[tuple[float, float, float, float, float, bool]]:
        """Yield (d_n, u_tcp, z_tcp, pitch_deg, yaw_deg, active) for vertical up-and-down columns."""
        frames = []
        u_lo = max(u_tcp_lo, u_base - 0.5 * bay_width)
        u_hi = min(u_tcp_hi, u_base + 0.5 * bay_width)
        us = np.linspace(u_lo, u_hi, n_cols) if start_left else np.linspace(u_hi, u_lo, n_cols)
        z_a0, z_b0 = (z_hi0, z_hi1) if is_upper else (z_lo0, z_lo1)
        prev = None
        t_acc = 0.0
        for ci, u_col in enumerate(us):
            za, zb = (z_a0, z_b0) if (ci % 2 == 0) else (z_b0, z_a0)
            p_start = (tcp_off, float(u_col), float(za), _pitch_for_z(float(za), is_upper))
            p_end = (tcp_off, float(u_col), float(zb), _pitch_for_z(float(zb), is_upper))
            if prev is not None:
                ns = max(6, int(round(step_time * FPS)))
                for k in range(1, ns + 1):
                    s = _smoothstep(k / ns)
                    uu = _lerp(prev[1], p_start[1], s)
                    zz = _lerp(prev[2], p_start[2], s)
                    pd = _lerp(prev[3], p_start[3], s)
                    frames.append((tcp_off, uu, zz, pd, 0.0, False))
            dist = abs(zb - za)
            nw = max(14, int(round((dist / sweep_speed) * FPS)))
            # Low-frequency smooth speed modulation (+/- 8%)
            vs = 1.0 + 0.08 * np.sin(np.linspace(0.0, math.pi, nw) * 2.0 + ph1 + ci)
            s_arr = np.cumsum(vs)
            s_arr /= s_arr[-1]
            for s in s_arr:
                t_acc += 1.0 / FPS
                dn_f = tcp_off + amp_n * math.sin(0.55 * t_acc + ph1)
                u_f = float(np.clip(float(u_col) + amp_u * math.sin(0.42 * t_acc + ph2), u_tcp_lo, u_tcp_hi))
                zz = _lerp(float(za), float(zb), float(s))
                pd = _pitch_for_z(zz, is_upper) + amp_pitch * math.sin(0.38 * t_acc + ph3)
                yd = amp_yaw * math.sin(0.31 * t_acc + ph2)
                frames.append((dn_f, u_f, zz, pd, yd, True))
            prev = p_end
        return frames

    def _solve_cart(u_base: float, lv0: float, lv1: float, a: tuple, b: tuple, n_steps: int, seed_q: np.ndarray):
        out = []
        qc = seed_q.copy()
        for k in range(1, n_steps + 1):
            s = _smoothstep(k / n_steps)
            lv = _lerp(lv0, lv1, s)
            dn = _lerp(a[0], b[0], s)
            uu = _lerp(a[1], b[1], s)
            zz = _lerp(a[2], b[2], s)
            pd = _lerp(a[3], b[3], s)
            qc, pe, re = _ik_at(u_base, lv, dn, uu, zz, pd, 0.0, qc)
            out.append((lv, qc.copy(), pe, re))
        return out

    def _move_cart(u_base: float, steer: float, drive: float, lv0: float, lv1: float, a: tuple, b: tuple, n_steps: int, ph: str, seed_q: np.ndarray) -> np.ndarray:
        path = _solve_cart(u_base, lv0, lv1, a, b, n_steps, seed_q)
        for lv, qc, pe, re in path:
            _rec(u_base, steer, drive, lv, qc, False, ph, pe, re)
        return path[-1][1].copy()

    def _unfold_from_q0(u_base: float, steer: float, drive: float, n_steps: int, ph: str) -> tuple[np.ndarray, np.ndarray]:
        u0 = max(u_tcp_lo, u_base - 0.5 * bay_width) if left_to_right else min(u_tcp_hi, u_base + 0.5 * bay_width)
        p0 = (tcp_off, u0, z_lo0, _pitch_for_z(z_lo0, False))
        p_stow = (stow_dn, u_base, stow_z, 0.0)
        q0, _, _ = _ik_at(u_base, lower_lift, p0[0], p0[1], p0[2], p0[3], 0.0, q_seed)
        rev_path = list(reversed(_solve_cart(u_base, lower_lift, lower_lift, p0, p_stow, n_steps, q0)))
        for lv, qc, pe, re in rev_path:
            _rec(u_base, steer, drive, lv, qc, False, ph, pe, re)
        _rec(u_base, steer, drive, lower_lift, q0, False, ph)
        return rev_path[0][1].copy(), q0

    cur_steer, cur_drive, cur_lift = 0.0, 0.0, lower_lift
    q_stow, cur_arm = _unfold_from_q0(u_cur, cur_steer, cur_drive, int(round(3.4 * t_scale * FPS)), "unfold")

    for bi in range(n_bays):
        bl = f"bay{bi + 1}"
        # LOWER vertical up-and-down columns
        lo_cols = _vertical_cols(u_cur, is_upper=False, start_left=left_to_right)
        for dn, uu, zz, pd, yd, act in lo_cols:
            cur_arm, pe, re = _ik_at(u_cur, cur_lift, dn, uu, zz, pd, yd, cur_arm)
            _rec(u_cur, cur_steer, cur_drive, cur_lift, cur_arm, act, f"{bl}_lower", pe, re)

        # Retract slightly -> lift STRAIGHT UP on the same column side -> approach upper start
        p_lo_end = (lo_cols[-1][0], lo_cols[-1][1], lo_cols[-1][2], lo_cols[-1][3])
        p_ret = (safe_dn, p_lo_end[1], p_lo_end[2], p_lo_end[3])
        cur_arm = _move_cart(u_cur, cur_steer, cur_drive, cur_lift, cur_lift, p_lo_end, p_ret, int(round(1.0 * t_scale * FPS)), f"{bl}_retract", cur_arm)

        # Start upper zone on the EXACT same side where lower ended (zero cross-body swing!)
        u_up0 = p_lo_end[1]
        p_up0 = (tcp_off, u_up0, z_hi0, _pitch_for_z(z_hi0, True))
        p_up0_safe = (safe_dn, u_up0, z_hi0, _pitch_for_z(z_hi0, True))
        cur_arm = _move_cart(u_cur, cur_steer, cur_drive, cur_lift, upper_lift, p_ret, p_up0_safe, int(round(4.6 * t_scale * FPS)), f"{bl}_lift_up", cur_arm)
        cur_lift = upper_lift
        cur_arm = _move_cart(u_cur, cur_steer, cur_drive, cur_lift, cur_lift, p_up0_safe, p_up0, int(round(1.0 * t_scale * FPS)), f"{bl}_approach_upper", cur_arm)

        # UPPER vertical up-and-down columns returning toward starting side
        hi_cols = _vertical_cols(u_cur, is_upper=True, start_left=(not left_to_right))
        for dn, uu, zz, pd, yd, act in hi_cols:
            cur_arm, pe, re = _ik_at(u_cur, cur_lift, dn, uu, zz, pd, yd, cur_arm)
            _rec(u_cur, cur_steer, cur_drive, cur_lift, cur_arm, act, f"{bl}_upper", pe, re)

        p_hi_end = (hi_cols[-1][0], hi_cols[-1][1], hi_cols[-1][2], hi_cols[-1][3])
        p_hi_ret = (safe_dn + 0.08, p_hi_end[1], p_hi_end[2], p_hi_end[3])
        u_stow_here = p_hi_end[1]
        p_stow_here = (stow_dn, u_stow_here, stow_z, 0.0)

        if bi < n_bays - 1:
            cur_arm = _move_cart(u_cur, 0.0, cur_drive, cur_lift, cur_lift, p_hi_end, p_hi_ret, int(round(1.2 * t_scale * FPS)), "reposition_lower", cur_arm)
            n_stow = int(round(4.6 * t_scale * FPS))
            a_end = cur_arm.copy()
            lv_end = cur_lift
            for k in range(1, n_stow + 1):
                s = _smoothstep(k / n_stow)
                _rec(u_cur, 0.0, cur_drive, _lerp(lv_end, lower_lift, s), _lerp_vec(a_end, q_stow, s), False, "reposition_lower")
            cur_lift, cur_arm = lower_lift, q_stow.copy()

            n_st = int(round(1.6 * t_scale * FPS))
            for k in range(1, n_st + 1):
                _rec(u_cur, _lerp(0.0, math.pi / 2.0, _smoothstep(k / n_st)), cur_drive, cur_lift, cur_arm, False, "reposition_steer_90")
            cur_steer = math.pi / 2.0

            n_mv = int(round(4.5 * t_scale * FPS))
            u0_m, u1_m, d0 = u_cur, u_cur + step_dir * bay_step, cur_drive
            for k in range(1, n_mv + 1):
                uk = _lerp(u0_m, u1_m, _smoothstep(k / n_mv))
                dk = d0 + abs(uk - u0_m) / wheel_r
                _rec(uk, cur_steer, dk, cur_lift, cur_arm, False, "reposition_crab_move")
            u_cur = u1_m
            cur_drive = d0 + bay_step / wheel_r

            for k in range(1, n_st + 1):
                _rec(u_cur, _lerp(math.pi / 2.0, 0.0, _smoothstep(k / n_st)), cur_drive, cur_lift, cur_arm, False, "reposition_steer_0")
            cur_steer = 0.0

            _, cur_arm = _unfold_from_q0(u_cur, 0.0, cur_drive, int(round(2.8 * t_scale * FPS)), f"bay{bi + 2}_unfold")
        else:
            cur_arm = _move_cart(u_cur, 0.0, cur_drive, cur_lift, cur_lift, p_hi_end, p_hi_ret, int(round(1.2 * t_scale * FPS)), "finish_stow", cur_arm)
            n_stow = int(round(4.6 * t_scale * FPS))
            a_end = cur_arm.copy()
            lv_end = cur_lift
            for k in range(1, n_stow + 1):
                s = _smoothstep(k / n_stow)
                _rec(u_cur, 0.0, cur_drive, _lerp(lv_end, 0.0, s), _lerp_vec(a_end, q_stow, s), False, "finish_stow")
            cur_lift, cur_arm = 0.0, q_stow.copy()

    clean_states = np.stack(clean_state_list, axis=0)
    # Causal action[t] = clean_state[t+1] (last repeats)
    actions = np.vstack([clean_states[1:], clean_states[-1:]])
    # Realistic encoder micro-noise (~0.0005 rad) on observation.state joints only
    obs_states = clean_states.copy()
    obs_states[:, 4:10] += rng.normal(0.0, 0.0005, size=(len(obs_states), 6)).astype(np.float32)

    state_sha = hashlib.sha256(obs_states.tobytes()).hexdigest()
    return {
        "qpos": np.stack(qpos_list, axis=0),
        "obs_state": obs_states,
        "action": actions,
        "tcp_pose": np.stack(tcp_list, axis=0),
        "nozzle_dir": np.stack(dir_list, axis=0),
        "hit_uzr": np.asarray(hit_list, dtype=np.float32),
        "phases": phase_list,
        "active": active_list,
        "num_frames": len(qpos_list),
        "duration_sec": round(len(qpos_list) / FPS, 3),
        "ik_pos_err_mean_mm": round(float(np.mean(ik_errs) * 1000.0), 3) if ik_errs else 0.0,
        "ik_pos_err_max_mm": round(float(np.max(ik_errs) * 1000.0), 3) if ik_errs else 0.0,
        "ik_rot_err_mean_deg": round(float(math.degrees(np.mean(rot_errs))), 3) if rot_errs else 0.0,
        "ik_rot_err_max_deg": round(float(math.degrees(np.max(rot_errs))), 3) if rot_errs else 0.0,
        "standoff": standoff,
        "base_yaw": base_yaw,
        "sweep_speed": sweep_speed,
        "n_bays": n_bays,
        "n_cols": n_cols,
        "left_to_right": left_to_right,
        "work_u_center": work_u_center,
        "side_bounds": side_bounds,
        "cam_jitter": _build_cam_jitter(rng),
        "state_sha256": state_sha,
        "seed": seed,
        "palette_id": select_wall_palette(seed)["id"],
        "station_id": wall.station_id,
    }


def audit_episode_safety(
    model: mujoco.MjModel,
    plan: dict,
    wall: WallFrame,
    profile: dict,
    step: int = 2,
) -> dict:
    """4-layer automatic zero-collision gate executed BEFORE rendering starts:
      1. Exact 3D self-collision (Joint_04..07 vs Joint_00 chassis boxes & Joint_01 carriage)
      2. Full environment clearance (active wall, floor, ceiling)
      3. Kinematics bounds (IK pos/rot errors & max single-frame joint velocity)
      4. 6-camera mj_ray occlusion check
    """
    saf = profile["safety"]
    data = mujoco.MjData(model)

    # Precompute exact 3D ConvexHull vertices for every robot mesh geom
    # (mathematically exact for all plane clearances: wall, side-wall, floor, ceiling!)
    arm_check_geoms = []
    all_robot_geoms = []
    wheel_bodies = {"Joint_09", "Joint_11", "Joint_13", "Joint_15"}
    self_arm_bodies = {"Joint_04", "Joint_05", "Joint_06", "Joint_07"}
    chassis_pts_list = []

    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    for g in range(model.ngeom):
        bid = int(model.geom_bodyid[g])
        if bid <= 0 or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or model.geom_dataid[g] < 0:
            continue
        bn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
        mid = int(model.geom_dataid[g])
        va, vn = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
        verts = model.mesh_vert[va : va + vn]
        if vn >= 4:
            try:
                hull_pts = verts[ConvexHull(verts).vertices]
            except Exception:
                hull_pts = verts
        else:
            hull_pts = verts
        all_robot_geoms.append((g, bn, hull_pts))
        if bn in self_arm_bodies:
            arm_check_geoms.append((g, bn, hull_pts))
        if bn == "Joint_00":
            wv = verts @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
            # Flip X,Y so +X faces wall (matching base_yaw = atan2(n_y, n_x))
            chassis_pts_list.append(np.column_stack([-wv[:, 0], -wv[:, 1], wv[:, 2]]))

    chassis_pts = np.vstack(chassis_pts_list)
    chassis_tree = cKDTree(chassis_pts)

    # Robot base axes in world frame (forward = -normal rotated by yaw_perturb)
    side_bounds = plan.get("side_bounds") or probe_side_wall_bounds(model, wall)
    u_wall_left = float(side_bounds["u_wall_left"])
    u_wall_right = float(side_bounds["u_wall_right"])
    w_orig = wall.origin
    w_norm = wall.normal
    w_tang = wall.tangent
    fb_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint")])
    min_self_d = 99.0
    min_wall_d = 99.0
    min_side_d = 99.0
    min_arm_z = 99.0
    min_wheel_z = 99.0
    max_z = -99.0
    min_wrist_chassis_d = 99.0
    wrist_in_chassis_frames = 0
    worst_self_ph = ""
    worst_wall_ph = ""
    worst_side_ph = ""
    worst_side_body = ""
    worst_side_fi = 0
    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    for fi in range(0, plan["num_frames"], step):
        data.qpos[:] = plan["qpos"][fi]
        mujoco.mj_forward(model, data)
        ph = plan["phases"][fi]
        bp = data.qpos[fb_qadr : fb_qadr + 3]
        bq = data.qpos[fb_qadr + 3 : fb_qadr + 7]
        R_base = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(R_base, bq)
        R_base = R_base.reshape(3, 3)

        # Layer 4b: WristCamera chassis-envelope check (0 frames may enter Joint_00!)
        c_u = float(np.dot(bp - w_orig, w_tang))
        c_tcp = plan["tcp_pose"][fi, :3]
        _, w_poses = make_6_cameras_and_poses(
            wall, c_u, float(plan["obs_state"][fi, 3]), c_tcp,
            plan["cam_jitter"], plan["standoff"], plan["work_u_center"],
        )
        w_eye = w_poses["WristCamera"][:3].astype(np.float64)
        wb_loc = (w_eye - bp) @ R_base
        wrl = np.array([-wb_loc[0], -wb_loc[1], wb_loc[2]], dtype=np.float64)
        wd_ch = float(chassis_tree.query(wrl, k=1)[0])
        in_ch_box = (
            (-0.55 <= wrl[0] <= 0.475 and abs(wrl[1]) <= 0.435 and 0.0 <= wrl[2] <= 1.83)
        )
        if in_ch_box or wd_ch < 0.080:
            wrist_in_chassis_frames += 1
        if wd_ch < min_wrist_chassis_d:
            min_wrist_chassis_d = wd_ch

        # Fast mathematically exact ConvexHull plane projections (0.000 mm sampling error!)
        for g, bn, lv in all_robot_geoms:
            xmat = data.geom_xmat[g].reshape(3, 3)
            xpos = data.geom_xpos[g]
            rel_p = xpos - w_orig

            # Active wall distance: min((lv @ xmat.T + rel_p) @ w_norm)
            n_loc = xmat.T @ w_norm
            wd = float((lv @ n_loc).min()) + float(np.dot(rel_p, w_norm))
            if wd < min_wall_d:
                min_wall_d = wd
                worst_wall_ph = ph

            # Layer 2b: Exact ConvexHull lateral clearance against perpendicular side walls/glass
            t_loc = xmat.T @ w_tang
            proj_t = lv @ t_loc
            u_base_p = float(np.dot(rel_p, w_tang))
            u_min = float(proj_t.min()) + u_base_p
            u_max = float(proj_t.max()) + u_base_p
            d_side = min(u_min - u_wall_left, u_wall_right - u_max)
            if d_side < min_side_d:
                min_side_d = d_side
                worst_side_ph = ph
                worst_side_body = bn
                worst_side_fi = fi

            # Floor / ceiling Z bounds
            z_loc = xmat.T @ z_axis
            proj_z = lv @ z_loc
            zmin = float(proj_z.min()) + float(xpos[2])
            zmax = float(proj_z.max()) + float(xpos[2])
            if zmax > max_z:
                max_z = zmax
            if bn in wheel_bodies:
                min_wheel_z = min(min_wheel_z, zmin)
            elif bn != "Joint_00":
                min_arm_z = min(min_arm_z, zmin)

            if bn in self_arm_bodies:
                # Transform into robot-local wall-facing frame (+X toward wall)
                # Fast subsample for KDTree self-collision + exact box check on all hull verts
                b_loc = (lv @ xmat.T + (xpos - bp)) @ R_base
                rl = np.column_stack([-b_loc[:, 0], -b_loc[:, 1], b_loc[:, 2]])
                in_box = (
                    ((rl[:, 2] >= 0.05) & (rl[:, 2] < 0.50) & (rl[:, 0] < 0.425) & (np.abs(rl[:, 1]) < 0.384))
                    | ((rl[:, 2] >= 0.50) & (rl[:, 2] < 0.85) & (rl[:, 0] < 0.405) & (np.abs(rl[:, 1]) < 0.365))
                    | ((rl[:, 2] >= 0.85) & (rl[:, 2] < 1.30) & (rl[:, 0] < 0.260) & (np.abs(rl[:, 1]) < 0.371))
                    | ((rl[:, 2] >= 1.30) & (rl[:, 2] < 1.78) & (rl[:, 0] < 0.178) & (np.abs(rl[:, 1]) < 0.366))
                )
                if in_box.any():
                    dists, _ = chassis_tree.query(rl[in_box], k=1)
                    dmin = -abs(float(dists.min()))
                elif float(rl[:, 0].min()) < 0.65 and float(np.abs(rl[:, 1]).min()) < 0.60 and float(rl[:, 2].min()) < 1.98:
                    sub_rl = rl[:: max(1, len(rl) // 48)]
                    dists, _ = chassis_tree.query(sub_rl, k=1)
                    dmin = float(dists.min())
                else:
                    dmin = 0.25
                if dmin < min_self_d:
                    min_self_d = dmin
                    worst_self_ph = ph

    # Layer 3: Kinematics jump check
    joint_q = plan["obs_state"][:, 4:10]
    if len(joint_q) > 1:
        dq_deg = np.degrees(np.abs(np.diff(joint_q, axis=0)))
        j_fi, j_ji = np.unravel_index(np.argmax(dq_deg), dq_deg.shape)
        max_jstep_deg = float(dq_deg[j_fi, j_ji])
        worst_jstep_ph = str(plan["phases"][int(j_fi)])
        worst_jstep_joint = int(j_ji) + 1
    else:
        max_jstep_deg = 0.0
        worst_jstep_ph = ""
        worst_jstep_joint = 0

    # Layer 4: 6-camera raycast occlusion check across 3 checkpoints (15%, 50%, 85%)
    geomgroup = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
    geomid = np.array([-1], dtype=np.int32)
    occluded_set: set[str] = set()
    check_idxs = sorted({
        max(0, int(plan["num_frames"] * 0.15)),
        plan["num_frames"] // 2,
        min(plan["num_frames"] - 1, int(plan["num_frames"] * 0.85)),
    })
    for c_fi in check_idxs:
        data.qpos[:] = plan["qpos"][c_fi]
        mujoco.mj_forward(model, data)
        c_bp = data.qpos[fb_qadr : fb_qadr + 3]
        c_u = float(np.dot(c_bp - wall.origin, wall.tangent))
        c_tcp = plan["tcp_pose"][c_fi, :3]
        _, poses = make_6_cameras_and_poses(
            wall, c_u, float(plan["obs_state"][c_fi, 3]), c_tcp,
            plan["cam_jitter"], plan["standoff"], plan["work_u_center"],
        )
        for cname, p7 in poses.items():
            eye = p7[:3].astype(np.float64)
            tgt = c_tcp if cname == "WristCamera" else (c_bp + np.array([0.0, 0.0, 1.30]))
            ray = tgt - eye
            dist_tgt = float(np.linalg.norm(ray))
            if dist_tgt < 0.2:
                occluded_set.add(cname)
                continue
            ray_u = ray / dist_tgt
            hit = float(mujoco.mj_ray(model, data, eye, ray_u, geomgroup, 1, -1, geomid))
            if 0.0 <= hit < dist_tgt - 0.55:
                if int(geomid[0]) >= 0 and int(model.geom_bodyid[int(geomid[0])]) == 0:
                    occluded_set.add(cname)
    occluded = sorted(occluded_set)

    reasons = []
    if min_self_d < float(saf["min_self_clearance_m"]):
        reasons.append(f"self_collision({min_self_d*1000:.1f}mm @ {worst_self_ph})")
    if min_wall_d < float(saf["min_wall_clearance_m"]):
        reasons.append(f"wall_collision({min_wall_d*1000:.1f}mm @ {worst_wall_ph})")
    if side_bounds["clear_L_m"] < -0.015 or side_bounds["clear_R_m"] < -0.015:
        reasons.append(f"wall_intrusion(L={side_bounds['clear_L_m']:.3f}m,R={side_bounds['clear_R_m']:.3f}m)")
    if min_side_d < float(saf.get("min_side_wall_clearance_m", 0.040)):
        reasons.append(f"side_wall_collision({min_side_d*1000:.1f}mm @ {worst_side_ph} {worst_side_body})")
    if min_arm_z < float(saf["min_arm_floor_z_m"]):
        reasons.append(f"arm_floor({min_arm_z*1000:.1f}mm)")
    if min_wheel_z < float(saf["min_wheel_floor_z_m"]):
        reasons.append(f"wheel_floor({min_wheel_z*1000:.1f}mm)")
    if max_z > float(saf["max_ceiling_z_m"]):
        reasons.append(f"ceiling({max_z:.3f}m)")
    if plan["ik_pos_err_max_mm"] > float(saf["max_ik_pos_err_mm"]):
        reasons.append(f"ik_pos({plan['ik_pos_err_max_mm']}mm)")
    if plan["ik_rot_err_max_deg"] > float(saf["max_ik_rot_err_deg"]):
        reasons.append(f"ik_rot({plan['ik_rot_err_max_deg']}deg)")
    if max_jstep_deg > float(saf["max_joint_step_deg"]):
        reasons.append(f"joint_jump({max_jstep_deg:.2f}deg @ {worst_jstep_ph} j{worst_jstep_joint})")
    if occluded:
        reasons.append(f"cam_occluded({','.join(occluded)})")
    if wrist_in_chassis_frames > 0 or min_wrist_chassis_d < 0.080:
        reasons.append(f"wrist_in_chassis({wrist_in_chassis_frames}f, min={min_wrist_chassis_d*1000:.1f}mm)")

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "audit_step": int(step),
        "min_self_clearance_mm": round(min_self_d * 1000.0, 2),
        "min_wall_clearance_mm": round(min_wall_d * 1000.0, 2),
        "min_side_wall_mm": round(min_side_d * 1000.0, 2),
        "worst_side_body": worst_side_body,
        "worst_side_ph": worst_side_ph,
        "worst_side_fi": int(worst_side_fi),
        "min_wrist_chassis_mm": round(min_wrist_chassis_d * 1000.0, 2),
        "wrist_in_chassis_frames": int(wrist_in_chassis_frames),
        "clear_L_m": side_bounds["clear_L_m"],
        "clear_R_m": side_bounds["clear_R_m"],
        "min_arm_floor_mm": round(min_arm_z * 1000.0, 2),
        "min_wheel_floor_mm": round(min_wheel_z * 1000.0, 2),
        "max_z_m": round(max_z, 3),
        "max_joint_step_deg": round(max_jstep_deg, 3),
        "worst_jstep_ph": worst_jstep_ph,
        "worst_jstep_joint": worst_jstep_joint,
        "ik_pos_err_mean_mm": plan["ik_pos_err_mean_mm"],
        "ik_pos_err_max_mm": plan["ik_pos_err_max_mm"],
        "ik_rot_err_max_deg": plan["ik_rot_err_max_deg"],
        "occluded_cameras": occluded,
    }


def plan_safe_vertical_episode(
    profile: dict,
    wall: WallFrame,
    base_seed: int,
    work_dir: Path,
    smoke_mode: bool = False,
    full_wall: bool = True,
) -> tuple[mujoco.MjModel, dict, dict]:
    """Plan with automatic retry on any safety-gate rejection. Returns (model, plan, safety_report)."""
    max_retries = int(profile["safety"]["max_retries"])
    canvas_obj = work_dir / f"_canvas_{wall.station_id}_{base_seed}.obj"
    bumps = [0.0, -0.015, 0.015, -0.025, 0.025]
    last_report: dict = {}
    for attempt in range(max_retries):
        seed = base_seed + attempt * 97
        bump = bumps[attempt % len(bumps)]
        fov = float(np.random.default_rng(seed + 13).uniform(50.0, 54.0))
        model = build_production_model(profile, wall, canvas_obj, seed=seed, fov_deg=fov)
        plan = _plan_single_attempt(model, profile, wall, seed=seed, smoke_mode=smoke_mode, standoff_bump=bump, full_wall=full_wall)
        report = audit_episode_safety(model, plan, wall, profile, step=6)
        report["attempt"] = attempt + 1
        last_report = report
        if report["passed"]:
            return model, plan, report
    raise RuntimeError(f"Safety gate rejected all {max_retries} attempts for {wall.station_id} seed={base_seed}: {last_report}")
