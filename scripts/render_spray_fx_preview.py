#!/usr/bin/env python3
"""Opt-in visual FX evaluation for P320_Max.usd inside interior_baked_scene.xml.

All outputs are isolated under outputs/poc/fx_eval/ — zero modifications to the
approved baseline robot/scene XMLs or previous POC datasets.

Features (each independently toggleable & revertible):
  1. --no-mist   : disable realistic multi-layer airless spray mist & particles
  2. --no-paint  : disable micro-textured raw wall & live latex painting coverage
  3. Upgraded cam 1 (`wrist_shoulder`): shoulder-height oblique angle inspired by
     colleague's FollowCamera so arm motion, nozzle, mist & painted wall all read clearly.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
_PROD_DIR = _SCRIPTS_DIR / "production"
for _p in (str(_PROD_DIR), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gl_backend
import platform_hw

gl_backend.configure_mujoco_gl_env()

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from fast_rgbd_renderer import FFmpegPipeWriter
from run_p320_spray_poc import (
    FPS,
    POC_DIR,
    ROBOT_XML,
    SCENE_XML,
    _lookat_cam,
    plan_p320_spray,
)

SCENE_3M2_XML = Path(__file__).resolve().parents[1] / "assets" / "scenes" / "interior_baked_3m2_mjcf" / "interior_baked_3m2_scene.xml"

FX_DIR = POC_DIR / "fx_eval"
CANVAS_FULL_OBJ = FX_DIR / "_paint_canvas_fullwall.obj"
CANVAS_OBJ = FX_DIR / "_paint_canvas.obj"
PROG_PNG = FX_DIR / "p320_spray_fx_v3_progression.png"
SHEET_6CAM_PNG = FX_DIR / "p320_spray_fx_v3_6cam_check.png"
OUT_6CAM_MP4 = FX_DIR / "p320_spray_fx_v3_6cam.mp4"
OUT_CLOSEUP_MP4 = FX_DIR / "p320_spray_fx_v3_closeup_720p.mp4"

TILE_W, TILE_H = 640, 360
GRID_W, GRID_H = TILE_W * 3, TILE_H * 2
CLOSEUP_W, CLOSEUP_H = 1280, 720

# Dynamic paint canvas placement (6 mm in front of hognbei001 west wall at X=4.58)
CANVAS_X = 4.574
CANVAS_Y0, CANVAS_Y1 = 5.10, 8.20
CANVAS_Z0, CANVAS_Z1 = 0.00, 3.15
TEX_W, TEX_H = 512, 512

PHASE_LABELS = {
    "approach_station": "Drive In -> Wall Corner",
    "unfold": "Unfold / Approach",
    "reposition_lower": "Stow & Mast Down",
    "reposition_steer_90": "4-Wheel Steer -> 90 deg",
    "reposition_crab_move": "Crab Move +0.90 m",
    "reposition_steer_0": "4-Wheel Steer -> 0 deg",
    "finish_stow": "Finish & Stow",
}


def _phase_label(ph: str) -> str:
    if ph in PHASE_LABELS:
        return PHASE_LABELS[ph]
    if ph.startswith("bay") and "_" in ph:
        b, rest = ph.split("_", 1)
        bname = f"Bay {b[3:]}"
        mapping = {
            "lower": f"{bname} Lower (Spraying)",
            "upper": f"{bname} Upper (Spraying)",
            "retract": f"{bname} Retract",
            "lift_up": f"{bname} Mast Lift UP",
            "approach_upper": f"Approach {bname} Upper",
            "unfold": f"{bname} Unfold",
        }
        return mapping.get(rest, ph)
    return ph


def _write_canvas_obj(path: Path) -> None:
    """Write a 2-triangle vertical quad at X=CANVAS_X facing -X (normal = [-1, 0, 0]).
    UV mapping: u=0 -> Y0, u=1 -> Y1; v=0 -> Z0, v=1 -> Z1.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    text = f"""# Dynamic paint canvas facing -X
v {CANVAS_X:.4f} {CANVAS_Y0:.4f} {CANVAS_Z0:.4f}
v {CANVAS_X:.4f} {CANVAS_Y1:.4f} {CANVAS_Z0:.4f}
v {CANVAS_X:.4f} {CANVAS_Y1:.4f} {CANVAS_Z1:.4f}
v {CANVAS_X:.4f} {CANVAS_Y0:.4f} {CANVAS_Z1:.4f}
vt 0.0 0.0
vt 1.0 0.0
vt 1.0 1.0
vt 0.0 1.0
vn -1.0 0.0 0.0
f 1/1/1 4/4/1 3/3/1
f 1/1/1 3/3/1 2/2/1
"""
    path.write_text(text, encoding="utf-8")


def _generate_raw_wall_texture(w: int = TEX_W, h: int = TEX_H) -> np.ndarray:
    """Create realistic warm-grey raw putty / concrete micro-textured wall (RGB uint8, row 0 = Z1 top)."""
    rng = np.random.default_rng(108)
    n_lo = cv2.GaussianBlur(rng.normal(0.0, 1.0, (h // 8, w // 8)).astype(np.float32), (0, 0), 2.2)
    n_lo = cv2.resize(n_lo, (w, h), interpolation=cv2.INTER_CUBIC)
    n_mid = cv2.GaussianBlur(rng.normal(0.0, 1.0, (h // 2, w // 2)).astype(np.float32), (0, 0), 1.4)
    n_mid = cv2.resize(n_mid, (w, h), interpolation=cv2.INTER_LINEAR)
    n_hi = rng.normal(0.0, 1.0, (h, w)).astype(np.float32)

    lum = 156.0 + 7.5 * n_lo + 4.2 * n_mid + 3.0 * n_hi

    # No artificial dark vertical seams — keep natural putty micro-grain + soft floor/ceiling AO
    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    ao_bot = 1.0 - 0.16 * np.clip((y_norm - 0.78) / 0.22, 0.0, 1.0) ** 1.6
    ao_top = 1.0 - 0.06 * np.clip((0.12 - y_norm) / 0.12, 0.0, 1.0) ** 1.4
    lum = lum * ao_bot * ao_top

    rgb = np.stack([lum + 2.5, lum, lum - 4.0], axis=-1)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _generate_painted_texture(raw_rgb: np.ndarray) -> np.ndarray:
    """Natural matte white latex paint (non-clipping) keeping subtle 18% substrate grain."""
    rng = np.random.default_rng(202)
    h, w, _ = raw_rgb.shape
    fine = rng.normal(0.0, 1.4, (h, w, 1)).astype(np.float32)
    paint_base = np.full((h, w, 3), [220.0, 222.0, 221.0], dtype=np.float32) + fine
    out = 0.82 * paint_base + 0.18 * raw_rgb.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


class DynamicPaintWall:
    """Maintains a GPU-synced dynamic texture on the work wall."""

    def __init__(self, model: mujoco.MjModel, tex_name: str = "tex_paint_canvas", sweep_speed: float = 0.26) -> None:
        self.model = model
        self.tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, tex_name)
        if self.tid < 0:
            raise RuntimeError(f"Texture {tex_name} not found")
        self.adr = int(model.tex_adr[self.tid])
        self.w = int(model.tex_width[self.tid])
        self.h = int(model.tex_height[self.tid])
        self.nchan = int(model.tex_nchannel[self.tid])

        self.raw = _generate_raw_wall_texture(self.w, self.h)
        self.painted = _generate_painted_texture(self.raw)
        self.thickness = np.zeros((self.h, self.w), dtype=np.float32)
        self.coverage = np.zeros((self.h, self.w), dtype=np.float32)
        self.current = self.raw.copy()
        self.prev_yz: tuple[float, float] | None = None

        # Smooth wide airless fan stamp (no high-freq speckle) for Beer-Lambert accumulation
        # Physical fan height at wall ~0.42m (ry=0.21m), smooth horizontal spread ~0.17m (rx=0.085m)
        px_per_m_y = self.w / (CANVAS_Y1 - CANVAS_Y0)
        px_per_m_z = self.h / (CANVAS_Z1 - CANVAS_Z0)
        self.ry = max(8, int(round(0.21 * px_per_m_z)))  # half-height in pixels
        self.rx = max(6, int(round(0.085 * px_per_m_y)))  # half-width in pixels
        yy, xx = np.mgrid[-self.ry : self.ry + 1, -self.rx : self.rx + 1].astype(np.float32)
        # Flat-top super-Gaussian vertically + smooth Gaussian horizontally
        # Scale amplitude proportionally to sweep_speed so film thickness is speed-invariant
        dist = ((yy / max(self.ry * 0.72, 1.0)) ** 4) + ((xx / max(self.rx * 0.60, 1.0)) ** 2)
        amp = 0.38 * (sweep_speed / 0.52)
        self.stamp = np.exp(-1.5 * dist).astype(np.float32) * amp
        self.dirty = True

    def reset(self) -> None:
        self.thickness.fill(0.0)
        self.coverage.fill(0.0)
        self.current[:] = self.raw
        self.prev_yz = None
        self.dirty = True

    def reset_stroke(self) -> None:
        self.prev_yz = None

    def _deposit_stamp(self, hit_y: float, hit_z: float, scale: float) -> None:
        u = (hit_y - CANVAS_Y0) / (CANVAS_Y1 - CANVAS_Y0)
        v = (hit_z - CANVAS_Z0) / (CANVAS_Z1 - CANVAS_Z0)
        if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
            return
        cx = int(round(u * (self.w - 1)))
        # Row 0 of MuJoCo 2D texture corresponds to v = 1 (top of wall Z1)
        cy = int(round((1.0 - v) * (self.h - 1)))

        x0, x1 = max(0, cx - self.rx), min(self.w, cx + self.rx + 1)
        y0, y1 = max(0, cy - self.ry), min(self.h, cy + self.ry + 1)
        if x1 <= x0 or y1 <= y0:
            return
        sx0 = x0 - (cx - self.rx)
        sx1 = sx0 + (x1 - x0)
        sy0 = y0 - (cy - self.ry)
        sy1 = sy0 + (y1 - y0)

        patch_t = self.thickness[y0:y1, x0:x1]
        patch_t += self.stamp[sy0:sy1, sx0:sx1] * scale
        new_cov = 1.0 - np.exp(-2.6 * patch_t)
        self.coverage[y0:y1, x0:x1] = new_cov

        alpha = new_cov[..., None]
        blended = (
            self.raw[y0:y1, x0:x1].astype(np.float32) * (1.0 - alpha)
            + self.painted[y0:y1, x0:x1].astype(np.float32) * alpha
        )
        self.current[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)
        self.dirty = True

    def apply_spray(self, hit_y: float, hit_z: float, intensity: float = 1.0) -> None:
        if self.prev_yz is not None:
            py, pz = self.prev_yz
            step_dist = math.hypot(hit_y - py, hit_z - pz)
            if step_dist < 0.12:
                n_sub = 4
                sub_scale = intensity * (1.0 / n_sub)
                for k in range(1, n_sub + 1):
                    frac = k / n_sub
                    self._deposit_stamp(py + (hit_y - py) * frac, pz + (hit_z - pz) * frac, sub_scale)
            else:
                self._deposit_stamp(hit_y, hit_z, intensity)
        else:
            self._deposit_stamp(hit_y, hit_z, intensity)
        self.prev_yz = (hit_y, hit_z)

    def upload_if_dirty(self, mjr_context: mujoco.MjrContext) -> None:
        if not self.dirty:
            return
        # MuJoCo stores 2D texture bytes row-major starting bottom or top depending on loader;
        # matching builtin flat/image convention: direct copy matches PNG orientation!
        nbytes = self.w * self.h * 3
        self.model.tex_data[self.adr : self.adr + nbytes] = self.current.ravel()
        mujoco.mjr_uploadTexture(self.model, mjr_context, self.tid)
        self.dirty = False


def build_fx_model(enable_paint: bool, scene_xml: Path = SCENE_XML, canvas_obj: Path = CANVAS_OBJ) -> mujoco.MjModel:
    """Build combined P320_Max + baked hall model, optionally adding dynamic paint canvas."""
    spec = mujoco.MjSpec.from_file(str(ROBOT_XML))
    spec.visual.global_.offwidth = CLOSEUP_W
    spec.visual.global_.offheight = CLOSEUP_H
    spec.visual.global_.fovy = 52.0
    spec.visual.headlight.ambient[:] = [0.36, 0.36, 0.38]
    spec.visual.headlight.diffuse[:] = [0.48, 0.47, 0.44]
    spec.visual.headlight.specular[:] = [0.22, 0.22, 0.22]
    spec.visual.quality.shadowsize = 2048
    spec.visual.map.znear = 0.002
    spec.visual.map.zfar = 3.5
    spec.stat.center[:] = [10.0, 8.0, 2.0]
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
        spec.add_mesh(name=m_el.attrib["name"], file=str((scene_dir / m_el.attrib["file"]).resolve()))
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

    if enable_paint:
        _write_canvas_obj(canvas_obj)
        cm = spec.add_mesh(name="paint_canvas_mesh", file=str(canvas_obj.resolve()))
        cm.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        spec.add_texture(
            name="tex_paint_canvas",
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
            rgb1=[0.7, 0.7, 0.7],
            width=TEX_W,
            height=TEX_H,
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

    wb.add_light(
        name="hall_key_light",
        pos=[1.0, 2.5, 5.5],
        dir=[0.42, 0.40, -0.81],
        diffuse=[0.80, 0.77, 0.72],
        specular=[0.30, 0.30, 0.30],
        castshadow=True,
    )
    wb.add_light(
        name="hall_fill_light",
        pos=[2.0, 12.0, 5.0],
        dir=[0.25, -0.45, -0.85],
        diffuse=[0.45, 0.47, 0.50],
        specular=[0.14, 0.14, 0.14],
        castshadow=False,
    )
    return spec.compile()


# Precompute deterministic particle seeds for crisp, flicker-free airless spray mist
_RNG = np.random.default_rng(2026)
_N_MIST_PARTICLES = 150
_P_PHASE0 = _RNG.random(_N_MIST_PARTICLES)
_P_FAN_Z = _RNG.uniform(-1.0, 1.0, _N_MIST_PARTICLES)
_P_SPREAD_Y = _RNG.normal(0.0, 0.24, _N_MIST_PARTICLES)
_P_SPEED = _RNG.uniform(2.8, 4.2, _N_MIST_PARTICLES)


def _add_scene_geom(
    scene: mujoco.MjvScene,
    gtype: int,
    size: np.ndarray,
    pos: np.ndarray,
    mat: np.ndarray,
    rgba: np.ndarray,
) -> None:
    if scene.ngeom >= scene.maxgeom:
        return
    g = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(g, gtype, size, pos, mat.ravel(), rgba)
    g.category = mujoco.mjtCatBit.mjCAT_DECOR
    # High emission + zero specular/shininess eliminates dark shaded "bubble" rims!
    g.emission = 0.90
    g.specular = 0.0
    g.shininess = 0.0
    g.reflectance = 0.0
    scene.ngeom += 1


def inject_spray_mist(
    scene: mujoco.MjvScene,
    tcp_pos: np.ndarray,
    nozzle_dir: np.ndarray,
    reach: float,
    spray_alpha: float,
    time_s: float,
) -> None:
    """Inject realistic unlit soft airless spray mist fan + fine flowing droplets along nozzle_dir."""
    if spray_alpha <= 0.01:
        return

    reach = max(0.08, float(reach))
    ax = np.asarray(nozzle_dir, dtype=np.float64)
    ax = ax / max(float(np.linalg.norm(ax)), 1e-6)
    ay = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    az = np.cross(ax, ay)
    az /= max(float(np.linalg.norm(az)), 1e-6)
    ay = np.cross(az, ax)
    R = np.column_stack([ax, ay, az])
    fan_half_h = 0.165
    id_mat = np.eye(3, dtype=np.float64)

    # 1. Soft overlapping unlit fan veil (9 slender rays x 3 fade segments)
    for frac in np.linspace(-0.92, 0.92, 9):
        for seg in range(3):
            t0 = seg / 3.0
            t1 = (seg + 1) / 3.0
            tm = 0.5 * (t0 + t1)
            p_start = tcp_pos + (t0 * reach) * ax + (frac * fan_half_h * t0) * az
            p_end = tcp_pos + (t1 * reach) * ax + (frac * fan_half_h * t1) * az
            mid = 0.5 * (p_start + p_end)
            vec = p_end - p_start
            length = float(np.linalg.norm(vec))
            rax = vec / max(length, 1e-6)
            ray = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            raz = np.cross(rax, ray)
            raz /= max(float(np.linalg.norm(raz)), 1e-6)
            ray = np.cross(raz, rax)
            rR = np.column_stack([rax, ray, raz])
            ry = 0.002 + 0.007 * tm
            rz = 0.004 + 0.015 * tm
            core_w = 1.0 - 0.42 * abs(float(frac))
            alpha = spray_alpha * core_w * (0.24 * (1.0 - 0.65 * tm))
            _add_scene_geom(
                scene,
                mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                np.array([0.60 * length, ry, rz], dtype=np.float64),
                mid,
                rR,
                np.array([0.92, 0.96, 1.0, alpha], dtype=np.float32),
            )

    # 2. 150 fine glowing atomized mist droplets flowing rapidly nozzle -> wall
    for i in range(_N_MIST_PARTICLES):
        u = (_P_PHASE0[i] + time_s * _P_SPEED[i]) % 1.0
        pos = (
            tcp_pos
            + (u * reach) * ax
            + (_P_FAN_Z[i] * fan_half_h * (u ** 0.92)) * az
            + (_P_SPREAD_Y[i] * 0.042 * u) * ay
        )
        rad = 0.0018 + 0.0040 * u
        fade_in = min(1.0, u * 6.0)
        fade_out = (1.0 - 0.70 * u)
        alpha = spray_alpha * 0.42 * fade_in * fade_out
        _add_scene_geom(
            scene,
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.array([rad, rad, rad], dtype=np.float64),
            pos,
            id_mat,
            np.array([0.94, 0.97, 1.0, alpha], dtype=np.float32),
        )


def _plan_seamless_spray(model: mujoco.MjModel, edge_slow: bool = False) -> dict:
    """Seamless multi-bay full-height (0.00-3.15 m) spray trajectory.
    When edge_slow=True:
      - Drives in to exact architectural corner Y=2.48 m (start_y=2.98 m)
      - Covers 3 continuous bays (Y=2.48 -> 5.28 m, 8.82 m^2) with 10 cm overlap
      - True 2.5x slower heavy-industrial cadence (sweep_speed=0.12 m/s)
    """
    from run_p320_spray_poc import WHEEL_RADIUS, _lerp, _lerp_vec, _smoothstep, _solve_ik

    wall_x = 4.58
    standoff_from_wall = 1.15
    tcp_wall_offset = 0.25
    bay_width = 1.00
    bay_step = 0.90
    if edge_slow:
        start_y = 2.98
        num_bays = 3
        sweep_speed = 0.12
        step_time = 1.50
        t_approach_roll = 5.5
        t_unfold = 6.0
        t_bay_unfold = 5.0
        t_retract = 2.6
        t_lift_up = 10.5
        t_approach_upper = 2.6
        t_repo_ret = 2.2
        t_repo_down = 8.5
        t_steer = 3.5
        t_crab = 10.0
        t_finish_ret = 2.2
        t_finish_down = 6.5
    else:
        start_y = 6.20
        num_bays = 2
        sweep_speed = 0.26
        step_time = 0.75
        t_approach_roll = 0.0
        t_unfold = 2.8
        t_bay_unfold = 2.4
        t_retract = 1.2
        t_lift_up = 5.0
        t_approach_upper = 1.2
        t_repo_ret = 1.0
        t_repo_down = 4.0
        t_steer = 1.8
        t_crab = 5.4
        t_finish_ret = 1.0
        t_finish_down = 3.2
    lower_lift, upper_lift = 0.00, 0.90
    lower_specs = [
        (0.20, -22.0),
        (0.34, -10.0),
        (0.50, 0.0),
        (0.71, 0.0),
        (0.92, 0.0),
        (1.13, 0.0),
        (1.34, 0.0),
        (1.55, 0.0),
    ]
    upper_specs = [
        (1.75, 0.0),
        (1.95, 0.0),
        (2.15, 0.0),
        (2.35, 0.0),
        (2.55, 0.0),
        (2.75, 16.0),
        (2.90, 30.0),
    ]

    # Natural upright wrist frame (verified zero arm_j6 clamp across full pitch/width)
    R0 = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float64)

    def _R_pitch(deg: float) -> np.ndarray:
        a = math.radians(-deg)
        c, s = math.cos(a), math.sin(a)
        Ry = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
        return Ry @ R0

    def _raster(work_x: float, cy: float, wy: float, pass_specs: list[tuple[float, float]]) -> list[tuple[np.ndarray, float, bool]]:
        frames: list[tuple[np.ndarray, float, bool]] = []
        yl, yr = cy - 0.5 * wy, cy + 0.5 * wy
        prev_pos = None
        prev_deg = 0.0
        for idx, (z, pdeg) in enumerate(pass_specs):
            ya, yb = (yl, yr) if (idx % 2 == 0) else (yr, yl)
            p0 = np.array([work_x, ya, float(z)], dtype=np.float64)
            p1 = np.array([work_x, yb, float(z)], dtype=np.float64)
            if prev_pos is not None:
                ns = max(6, int(round(step_time * FPS)))
                for k in range(1, ns + 1):
                    s = _smoothstep(k / ns)
                    frames.append((_lerp_vec(prev_pos, p0, s), _lerp(prev_deg, pdeg, s), False))
            dist = float(np.linalg.norm(p1 - p0))
            nw = max(12, int(round((dist / sweep_speed) * FPS)))
            for k in range(1, nw + 1):
                frames.append((_lerp_vec(p0, p1, k / nw), float(pdeg), True))
            prev_pos = p1
            prev_deg = float(pdeg)
        return frames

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

    base_x = wall_x - standoff_from_wall
    work_x = wall_x - tcp_wall_offset
    safe_x = work_x - 0.16
    stow_x = 4.10
    stow_y_off = -0.50
    stow_z = 0.90

    q_seed = np.array([0.0, 0.15, -0.25, 0.10, 0.0, 0.0], dtype=np.float64)

    qpos_list, state_list, tcp_list, dir_list, phase_list, active_list = [], [], [], [], [], []
    ik_errs, rot_errs = [], []

    def _ik_at(by: float, lv: float, tgt: np.ndarray, pitch_deg: float, seed: np.ndarray):
        mujoco.mj_resetData(model, data)
        data.qpos[fb_qadr : fb_qadr + 3] = [base_x, by, 0.0]
        data.qpos[fb_qadr + 3 : fb_qadr + 7] = [0.0, 0.0, 0.0, 1.0]
        data.qpos[lift_qadr] = lv
        return _solve_ik(model, data, site_id, arm_qadr, arm_dadr, arm_ranges_np, tgt, _R_pitch(pitch_deg), seed, max_iters=55)

    def _rec(by: float, steer: float, drive: float, lv: float, arm_q: np.ndarray, active: bool, ph: str, pe: float = 0.0, re: float = 0.0):
        mujoco.mj_resetData(model, data)
        data.qpos[fb_qadr : fb_qadr + 3] = [base_x, by, 0.0]
        data.qpos[fb_qadr + 3 : fb_qadr + 7] = [0.0, 0.0, 0.0, 1.0]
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
        st = np.array([base_x, by, math.pi, steer, steer, steer, steer, lv, *arm_q.tolist(), float(active), float(active)], dtype=np.float32)
        qpos_list.append(data.qpos.copy())
        state_list.append(st)
        tcp_list.append(np.concatenate([tp, tq]).astype(np.float32))
        dir_list.append(ndir.astype(np.float32))
        phase_list.append(ph)
        active_list.append(active)
        if active:
            ik_errs.append(pe)
            rot_errs.append(re)

    def _solve_cartesian_path(
        by: float,
        lv0: float,
        lv1: float,
        p_from: np.ndarray,
        p_to: np.ndarray,
        deg0: float,
        deg1: float,
        n_steps: int,
        seed_arm: np.ndarray,
    ) -> list[tuple[float, np.ndarray, float, float]]:
        out: list[tuple[float, np.ndarray, float, float]] = []
        qc = seed_arm.copy()
        for k in range(1, n_steps + 1):
            s = _smoothstep(k / n_steps)
            lv = _lerp(lv0, lv1, s)
            tgt = _lerp_vec(p_from, p_to, s)
            deg = _lerp(deg0, deg1, s)
            qc, pe, re = _ik_at(by, lv, tgt, deg, qc)
            out.append((lv, qc.copy(), pe, re))
        return out

    def _move_cartesian(
        by: float,
        steer: float,
        drive: float,
        lv0: float,
        lv1: float,
        p_from: np.ndarray,
        p_to: np.ndarray,
        deg0: float,
        deg1: float,
        n_steps: int,
        ph: str,
        seed_arm: np.ndarray,
    ) -> np.ndarray:
        path = _solve_cartesian_path(by, lv0, lv1, p_from, p_to, deg0, deg1, n_steps, seed_arm)
        for lv, qc, pe, re in path:
            _rec(by, steer, drive, lv, qc, False, ph, pe, re)
        return path[-1][1].copy()

    def _plan_unfold_from_q0(by: float, steer: float, drive: float, n_steps: int, ph: str) -> tuple[np.ndarray, np.ndarray]:
        """Solve exact same-branch Cartesian retraction p0 -> p_stow, then reverse it so
        unfold starts tucked (47 cm from wall) and arrives at exact spraying branch q0."""
        p0 = np.array([work_x, by - 0.5 * bay_width, lower_specs[0][0]], dtype=np.float64)
        p_stow = np.array([stow_x, by + stow_y_off, stow_z], dtype=np.float64)
        q0, _, _ = _ik_at(by, lower_lift, p0, lower_specs[0][1], q_seed)
        retract_path = _solve_cartesian_path(by, lower_lift, lower_lift, p0, p_stow, lower_specs[0][1], 0.0, n_steps, q0)
        unfold_path = list(reversed(retract_path))
        q_stow_local = unfold_path[0][1].copy()
        for lv, qc, pe, re in unfold_path:
            _rec(by, steer, drive, lv, qc, False, ph, pe, re)
        _rec(by, steer, drive, lower_lift, q0, False, ph)
        return q_stow_local, q0

    # Precompute exact Bay 1 unfold path so approach_station can start from the exact tucked q_stow
    cur_by, cur_steer, cur_drive, cur_lift = start_y, 0.0, 0.0, lower_lift
    p0_b1 = np.array([work_x, cur_by - 0.5 * bay_width, lower_specs[0][0]], dtype=np.float64)
    p_stow_b1 = np.array([stow_x, cur_by + stow_y_off, stow_z], dtype=np.float64)
    q0_b1, _, _ = _ik_at(cur_by, lower_lift, p0_b1, lower_specs[0][1], q_seed)
    b1_retract = _solve_cartesian_path(
        cur_by, lower_lift, lower_lift, p0_b1, p_stow_b1, lower_specs[0][1], 0.0, int(round(t_unfold * FPS)), q0_b1
    )
    b1_unfold = list(reversed(b1_retract))
    q_stow = b1_unfold[0][1].copy()

    if edge_slow and t_approach_roll > 0.0:
        # Drive into wall corner station (Y: start_y - 0.90 -> start_y) with tucked arm, then steer 90 -> 0 deg
        y_start_in = start_y - 0.90
        n_roll = int(round(t_approach_roll * FPS))
        for k in range(n_roll + 1):
            yk = _lerp(y_start_in, start_y, _smoothstep(k / n_roll))
            dk = (yk - y_start_in) / WHEEL_RADIUS
            _rec(yk, math.pi / 2.0, dk, lower_lift, q_stow, False, "approach_station")
        cur_drive = (start_y - y_start_in) / WHEEL_RADIUS
        n_st_in = int(round(t_steer * FPS))
        for k in range(1, n_st_in + 1):
            _rec(start_y, _lerp(math.pi / 2.0, 0.0, _smoothstep(k / n_st_in)), cur_drive, lower_lift, q_stow, False, "approach_station")
        cur_steer = 0.0

    for lv, qc, pe, re in b1_unfold:
        _rec(cur_by, cur_steer, cur_drive, lv, qc, False, "unfold", pe, re)
    _rec(cur_by, cur_steer, cur_drive, lower_lift, q0_b1, False, "unfold")
    cur_arm = q0_b1.copy()

    for b_idx in range(num_bays):
        bl = f"bay{b_idx + 1}"
        lo_pts = _raster(work_x, cur_by, bay_width, lower_specs)
        for tgt, pdeg, act in lo_pts:
            cur_arm, pe, re = _ik_at(cur_by, cur_lift, tgt, pdeg, cur_arm)
            _rec(cur_by, cur_steer, cur_drive, cur_lift, cur_arm, act, f"{bl}_lower", pe, re)

        # Retract to safe_x -> Cartesian lift UP -> approach upper start
        p_lo_end = lo_pts[-1][0].copy()
        p_ret = p_lo_end.copy()
        p_ret[0] = safe_x
        cur_arm = _move_cartesian(
            cur_by, cur_steer, cur_drive, cur_lift, cur_lift,
            p_lo_end, p_ret, lower_specs[-1][1], lower_specs[-1][1],
            int(round(t_retract * FPS)), f"{bl}_retract", cur_arm,
        )

        p_up = np.array([work_x, cur_by - 0.5 * bay_width, upper_specs[0][0]], dtype=np.float64)
        p_up_safe = p_up.copy()
        p_up_safe[0] = safe_x
        cur_arm = _move_cartesian(
            cur_by, cur_steer, cur_drive, cur_lift, upper_lift,
            p_ret, p_up_safe, lower_specs[-1][1], upper_specs[0][1],
            int(round(t_lift_up * FPS)), f"{bl}_lift_up", cur_arm,
        )
        cur_lift = upper_lift

        cur_arm = _move_cartesian(
            cur_by, cur_steer, cur_drive, cur_lift, cur_lift,
            p_up_safe, p_up, upper_specs[0][1], upper_specs[0][1],
            int(round(t_approach_upper * FPS)), f"{bl}_approach_upper", cur_arm,
        )

        up_pts = _raster(work_x, cur_by, bay_width, upper_specs)
        for tgt, pdeg, act in up_pts:
            cur_arm, pe, re = _ik_at(cur_by, cur_lift, tgt, pdeg, cur_arm)
            _rec(cur_by, cur_steer, cur_drive, cur_lift, cur_arm, act, f"{bl}_upper", pe, re)

        p_up_end = up_pts[-1][0].copy()
        p_up_ret = p_up_end.copy()
        p_up_ret[0] = safe_x
        p_stow_here = np.array([stow_x, cur_by + stow_y_off, stow_z], dtype=np.float64)

        if b_idx < num_bays - 1:
            # Retract from wall while leveling pitch, then Cartesian lower to tucked stow
            cur_arm = _move_cartesian(
                cur_by, 0.0, cur_drive, cur_lift, cur_lift,
                p_up_end, p_up_ret, upper_specs[-1][1], 0.0,
                int(round(t_repo_ret * FPS)), "reposition_lower", cur_arm,
            )
            cur_arm = _move_cartesian(
                cur_by, 0.0, cur_drive, cur_lift, lower_lift,
                p_up_ret, p_stow_here, 0.0, 0.0,
                int(round(t_repo_down * FPS)), "reposition_lower", cur_arm,
            )
            # Smoothly settle onto exact q_stow while remaining well clear (~47 cm) of the wall
            n_settle = int(round(0.6 * FPS))
            a_set = cur_arm.copy()
            for k in range(1, n_settle + 1):
                _rec(cur_by, 0.0, cur_drive, lower_lift, _lerp_vec(a_set, q_stow, _smoothstep(k / n_settle)), False, "reposition_lower")
            cur_lift, cur_arm = lower_lift, q_stow.copy()

            n_steer = int(round(t_steer * FPS))
            for k in range(1, n_steer + 1):
                _rec(cur_by, _lerp(0.0, math.pi / 2.0, _smoothstep(k / n_steer)), cur_drive, cur_lift, cur_arm, False, "reposition_steer_90")
            cur_steer = math.pi / 2.0

            n_move = int(round(t_crab * FPS))
            y0, y1, d0 = cur_by, cur_by + bay_step, cur_drive
            for k in range(1, n_move + 1):
                yk = _lerp(y0, y1, _smoothstep(k / n_move))
                dk = d0 + (yk - y0) / WHEEL_RADIUS
                _rec(yk, cur_steer, dk, cur_lift, cur_arm, False, "reposition_crab_move")
            cur_by = y1
            cur_drive = d0 + bay_step / WHEEL_RADIUS

            for k in range(1, n_steer + 1):
                _rec(cur_by, _lerp(math.pi / 2.0, 0.0, _smoothstep(k / n_steer)), cur_drive, cur_lift, cur_arm, False, "reposition_steer_0")
            cur_steer = 0.0

            _, cur_arm = _plan_unfold_from_q0(cur_by, 0.0, cur_drive, int(round(t_bay_unfold * FPS)), f"bay{b_idx+2}_unfold")

    # Final retract + Cartesian lower to tucked stow
    p_fin_end = up_pts[-1][0].copy()
    p_fin_ret = p_fin_end.copy()
    p_fin_ret[0] = safe_x
    p_fin_stow = np.array([stow_x, cur_by + stow_y_off, stow_z], dtype=np.float64)
    cur_arm = _move_cartesian(
        cur_by, 0.0, cur_drive, cur_lift, cur_lift,
        p_fin_end, p_fin_ret, upper_specs[-1][1], 0.0,
        int(round(t_finish_ret * FPS)), "finish_stow", cur_arm,
    )
    cur_arm = _move_cartesian(
        cur_by, 0.0, cur_drive, cur_lift, 0.0,
        p_fin_ret, p_fin_stow, 0.0, 0.0,
        int(round(t_finish_down * FPS)), "finish_stow", cur_arm,
    )

    return {
        "qpos": np.stack(qpos_list, axis=0),
        "state": np.stack(state_list, axis=0),
        "tcp_pose": np.stack(tcp_list, axis=0),
        "nozzle_dir": np.stack(dir_list, axis=0),
        "phases": phase_list,
        "active": active_list,
        "num_frames": len(qpos_list),
        "duration_sec": round(len(qpos_list) / FPS, 3),
        "ik_pos_err_mean_mm": round(float(np.mean(ik_errs) * 1000.0), 3) if ik_errs else 0.0,
        "ik_pos_err_max_mm": round(float(np.max(ik_errs) * 1000.0), 3) if ik_errs else 0.0,
        "ik_rot_err_mean_deg": round(float(math.degrees(np.mean(rot_errs))), 3) if rot_errs else 0.0,
        "base_x": base_x,
        "wall_x": wall_x,
        "sweep_speed": sweep_speed,
    }


def audit_trajectory_collisions(
    model: mujoco.MjModel,
    plan: dict,
    wall_x: float = CANVAS_X,
    min_wall_clearance: float = 0.15,
    step: int = 2,
) -> dict[str, tuple[float, float]]:
    """Audit full robot mesh vertices against wall X and floor Z=0 across all phases."""
    data = mujoco.MjData(model)
    robot_geoms = []
    for g in range(model.ngeom):
        bid = int(model.geom_bodyid[g])
        if bid > 0 and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and model.geom_dataid[g] >= 0:
            mid = int(model.geom_dataid[g])
            va, vn = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
            verts = model.mesh_vert[va : va + vn]
            robot_geoms.append((g, verts[:: max(1, vn // 32)]))

    by_phase: dict[str, list[float]] = {}
    worst_x, worst_ph, worst_fi = -99.0, "", -1
    worst_z = 99.0
    for fi in range(0, plan["num_frames"], step):
        data.qpos[:] = plan["qpos"][fi]
        mujoco.mj_forward(model, data)
        max_x, min_z = -99.0, 99.0
        for g, lv in robot_geoms:
            R = data.geom_xmat[g].reshape(3, 3)
            p = data.geom_xpos[g]
            wv = lv @ R.T + p
            gx = float(wv[:, 0].max())
            gz = float(wv[:, 2].min())
            if gx > max_x:
                max_x = gx
            if gz < min_z:
                min_z = gz
        ph = plan["phases"][fi]
        rec = by_phase.setdefault(ph, [-99.0, 99.0])
        rec[0] = max(rec[0], max_x)
        rec[1] = min(rec[1], min_z)
        if max_x > worst_x:
            worst_x, worst_ph, worst_fi = max_x, ph, fi
        worst_z = min(worst_z, min_z)

    print(f"  Collision audit (wall_x={wall_x:.3f}m, req clearance>={min_wall_clearance:.2f}m, step={step}):")
    for ph, (mx, mz) in by_phase.items():
        print(f"    {ph:22s}: maxX={mx:6.3f}m (clear={wall_x - mx:5.3f}m)  minZ={mz:6.3f}m")
    if worst_x > wall_x - min_wall_clearance:
        raise RuntimeError(
            f"WALL CLEARANCE VIOLATION at frame {worst_fi} ({worst_ph}): "
            f"maxX={worst_x:.3f}m > {wall_x - min_wall_clearance:.3f}m"
        )
    if worst_z < -0.005:
        raise RuntimeError(f"FLOOR CLIP VIOLATION: minZ={worst_z:.3f}m < -0.005m")
    print(f"  Collision audit PASS! Worst wall clearance = {wall_x - worst_x:.3f}m ({worst_ph} f={worst_fi}), minZ = {worst_z:.3f}m")
    return {ph: (v[0], v[1]) for ph, v in by_phase.items()}


def make_fx_6cam(
    base_x: float,
    base_y: float,
    lift_val: float,
    tcp_pos: np.ndarray,
    wall_x: float,
    scene_3m2: bool = False,
    edge_slow: bool = False,
) -> list[tuple[str, mujoco.MjvCamera]]:
    """Golden 6 cameras framed for full floor-to-top (0.00-3.15 m) spraying."""
    tz = float(tcp_pos[2])
    cam1 = _lookat_cam(
        [base_x + 0.14, base_y - 1.28, float(np.clip(0.75 * tz + 0.50, 0.65, 2.75))],
        [wall_x - 0.08, base_y + 0.02, float(np.clip(tz, 0.30, 2.85))],
    )
    cam2 = _lookat_cam(
        [base_x + 0.38, base_y - 0.92, float(np.clip(0.70 * tz + 0.45, 0.55, 2.65))],
        [wall_x - 0.08, base_y + 0.04, float(np.clip(tz, 0.28, 2.88))],
    )
    if edge_slow:
        return [
            ("wrist_shoulder", cam1),
            ("front", cam2),
            ("follow", _lookat_cam([base_x - 1.55, base_y - 2.55, 1.85 + 0.25 * lift_val], [base_x + 0.65, base_y + 0.20, 1.50])),
            ("left", _lookat_cam([base_x - 1.95, 8.30, 1.95], [wall_x - 0.65, 3.95, 1.50])),
            ("right", _lookat_cam([base_x - 1.85, 0.25, 1.95], [wall_x - 0.65, 3.90, 1.50])),
            ("top", _lookat_cam([-1.60, 4.10, 6.20], [3.55, 4.10, 1.35])),
        ]
    top_cam = (
        _lookat_cam([-1.60, 6.65, 6.20], [3.55, 6.65, 1.35])
        if scene_3m2
        else _lookat_cam([-1.80, 6.65, 6.80], [3.55, 6.65, 1.40])
    )
    return [
        ("wrist_shoulder", cam1),
        ("front", cam2),
        ("follow", _lookat_cam([base_x - 1.45, base_y - 2.85, 1.85 + 0.25 * lift_val], [base_x + 0.65, base_y + 0.15, 1.50])),
        ("left", _lookat_cam([base_x - 1.80, 10.75, 1.95], [wall_x - 0.70, 6.65, 1.55])),
        ("right", _lookat_cam([base_x - 1.70, 2.85, 1.95], [wall_x - 0.70, 6.65, 1.55])),
        ("top", top_cam),
    ]


def _draw_label(tile: np.ndarray, label: str, sub: str = "") -> np.ndarray:
    out = tile.copy()
    cv2.rectangle(out, (8, 8), (8 + max(len(label) * 11 + 18, 120), 40), (15, 18, 22), -1)
    cv2.putText(out, label, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (245, 248, 252), 2, cv2.LINE_AA)
    if sub:
        tw = len(sub) * 9 + 18
        cv2.rectangle(out, (8, tile.shape[0] - 36), (8 + tw, tile.shape[0] - 8), (15, 18, 22), -1)
        cv2.putText(out, sub, (16, tile.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 220, 120), 1, cv2.LINE_AA)
    return out


def _compose_2x2(tiles: list[tuple[str, np.ndarray]], out_path: Path) -> None:
    tw, th, hh = 960, 540, 36
    canvas = Image.new("RGB", (tw * 2 + 12, (th + hh) * 2 + 12), (22, 24, 28))
    draw = ImageDraw.Draw(canvas)
    font = platform_hw.find_system_font(20)
    for idx, (label, img) in enumerate(tiles):
        r, c = divmod(idx, 2)
        x0 = 4 + c * (tw + 4)
        y0 = 4 + r * (th + hh + 4)
        draw.text((x0 + 10, y0 + 7), label, fill=(242, 245, 248), font=font)
        canvas.paste(Image.fromarray(img).resize((tw, th), Image.Resampling.LANCZOS), (x0, y0 + hh))
    canvas.save(out_path)


def main() -> None:
    global CANVAS_Y0, CANVAS_Y1, CANVAS_Z0, CANVAS_Z1, TEX_W, TEX_H, PROG_PNG, SHEET_6CAM_PNG, OUT_6CAM_MP4, OUT_CLOSEUP_MP4
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-mist", action="store_true", help="Disable realistic spray mist effect")
    parser.add_argument("--no-paint", action="store_true", help="Disable textured wall & live painting")
    parser.add_argument("--check-only", action="store_true", help="Render progression & 6-cam check PNGs only")
    parser.add_argument("--scene-3m2", action="store_true", help="Use 3.15 m standard-ceiling baked scene variant")
    parser.add_argument("--edge-slow", action="store_true", help="Complete corner-start 3-bay 2.5x slow workflow on 3.15 m wall")
    parser.add_argument("--encoder", default="auto", help="Video encoder (auto, h264_nvenc, h264_vaapi, h264_qsv, h264_amf, h264_mf, libx264)")
    args = parser.parse_args()

    enable_mist = not args.no_mist
    enable_paint = not args.no_paint
    use_3m2 = bool(args.scene_3m2 or args.edge_slow)
    scene_xml = SCENE_3M2_XML if use_3m2 else SCENE_XML
    canvas_obj = CANVAS_FULL_OBJ if args.edge_slow else CANVAS_OBJ
    if args.edge_slow:
        CANVAS_Y0, CANVAS_Y1 = 2.48, 13.13
        CANVAS_Z0, CANVAS_Z1 = 0.00, 3.148
        TEX_W, TEX_H = 1024, 512
        PROG_PNG = FX_DIR / "p320_spray_3m2_slow_progression.png"
        SHEET_6CAM_PNG = FX_DIR / "p320_spray_3m2_slow_6cam_check.png"
        OUT_6CAM_MP4 = FX_DIR / "p320_spray_3m2_slow_6cam.mp4"
        OUT_CLOSEUP_MP4 = FX_DIR / "p320_spray_3m2_slow_closeup_720p.mp4"
    elif args.scene_3m2:
        CANVAS_Z1 = 3.148
        PROG_PNG = FX_DIR / "p320_spray_3m2_progression.png"
        SHEET_6CAM_PNG = FX_DIR / "p320_spray_3m2_6cam_check.png"
        OUT_6CAM_MP4 = FX_DIR / "p320_spray_3m2_6cam.mp4"
        OUT_CLOSEUP_MP4 = FX_DIR / "p320_spray_3m2_closeup_720p.mp4"
    FX_DIR.mkdir(parents=True, exist_ok=True)

    tag = "3.15m edge-start 2.5x slow" if args.edge_slow else ("3.15m scene" if args.scene_3m2 else "v3")
    print(f"[1/4] Building P320_Max + baked hall ({tag}, mist={enable_mist}, live_paint={enable_paint}) ...")
    model = build_fx_model(enable_paint=enable_paint, scene_xml=scene_xml, canvas_obj=canvas_obj)
    data = mujoco.MjData(model)
    plan = _plan_seamless_spray(model, edge_slow=args.edge_slow)
    n_frames = plan["num_frames"]
    wall_x = plan["wall_x"]
    sweep_speed = float(plan["sweep_speed"])
    print(f"  Planned {n_frames} frames ({plan['duration_sec']:.2f}s @ {FPS}fps, v={sweep_speed:.2f}m/s) | IK mean={plan['ik_pos_err_mean_mm']}mm max={plan['ik_pos_err_max_mm']}mm rot={plan['ik_rot_err_mean_deg']}deg")
    audit_trajectory_collisions(model, plan, wall_x=CANVAS_X, min_wall_clearance=0.15, step=2)

    # Hide legacy flat rectangle spray fan
    fan_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "vis_spray_fan")
    if fan_gid >= 0:
        model.geom_rgba[fan_gid, 3] = 0.0

    paint_wall = DynamicPaintWall(model, sweep_speed=sweep_speed) if enable_paint else None
    r_grid = mujoco.Renderer(model, height=TILE_H, width=TILE_W, max_geom=12000)
    r_close = mujoco.Renderer(model, height=CLOSEUP_H, width=CLOSEUP_W, max_geom=12000)

    opt = mujoco.MjvOption()
    opt.geomgroup[0] = 1
    opt.geomgroup[1] = 1
    opt.geomgroup[2] = 1
    opt.geomgroup[3] = 0

    qpos_arr = plan["qpos"]
    state_arr = plan["state"]
    tcp_arr = plan["tcp_pose"]
    dir_arr = plan["nozzle_dir"]
    active_arr = plan["active"]
    phases = plan["phases"]

    # Pick 4 informative progression checkpoints
    def _mid(ph: str) -> int:
        idxs = [i for i, p in enumerate(phases) if p == ph]
        return idxs[len(idxs) // 2] if idxs else 0

    # Midpoint of first pass (lowest floor pass) and last pass (highest top pass)
    b1_lo_idxs = [i for i, p in enumerate(phases) if p == "bay1_lower" and active_arr[i]]
    b1_hi_idxs = [i for i, p in enumerate(phases) if p == "bay1_upper" and active_arr[i]]
    last_bay_hi = "bay3_upper" if args.edge_slow else "bay2_upper"
    blast_hi_idxs = [i for i, p in enumerate(phases) if p == last_bay_hi and active_arr[i]]
    pass_len = max(1, int(round((1.00 / sweep_speed) * FPS)))
    fi_b1_floor = b1_lo_idxs[min(len(b1_lo_idxs) - 1, pass_len // 2)] if b1_lo_idxs else 0
    fi_b1_lo = _mid("bay1_lower")
    fi_b1_top = b1_hi_idxs[max(0, len(b1_hi_idxs) - pass_len // 2)] if b1_hi_idxs else 0
    if args.edge_slow:
        fi_start = _mid("approach_station")
        fi_done = n_frames - 1
        fi_6cam = blast_hi_idxs[max(0, len(blast_hi_idxs) - pass_len // 2)] if blast_hi_idxs else fi_done
        wide_check_set = {fi_start, fi_done}
        prog_targets = {
            fi_start: "1. Drive In -> Exact Wall Corner (Y=2.48m)",
            fi_b1_floor: "2. Corner Bay 1 Floor Pass (Z=0.00m, -22 deg)",
            fi_b1_top: "3. Corner Bay 1 Top Pass (Z=3.15m, +30 deg)",
            fi_done: "4. Finished 3 Bays (Y=2.48-5.28m, 0.00-3.15m)",
        }
    else:
        fi_done = _mid("finish_stow")
        fi_6cam = blast_hi_idxs[max(0, len(blast_hi_idxs) - pass_len // 2)] if blast_hi_idxs else fi_done
        wide_check_set = {fi_done}
        prog_targets = {
            fi_b1_floor: "1. Floor Pass (Z=0.00m, Pitch -22 deg)",
            fi_b1_lo: "2. Bay 1 Lower Zone (Seamless Overlap)",
            fi_b1_top: "3. Top Pass (Z=3.15m, Pitch +30 deg)",
            fi_done: "4. Finished 2 Bays (0.00-3.15m Full Height)",
        }

    def _render_with_fx(
        renderer: mujoco.Renderer,
        cam: mujoco.MjvCamera,
        tcp_pos: np.ndarray,
        nozzle_dir: np.ndarray,
        reach: float,
        spray_alpha: float,
        t_s: float,
    ) -> np.ndarray:
        if paint_wall is not None:
            gl_backend.make_context_current(renderer)
            paint_wall.upload_if_dirty(renderer._mjr_context)
        renderer.update_scene(data, camera=cam, scene_option=opt)
        if enable_mist:
            inject_spray_mist(renderer._scene, tcp_pos, nozzle_dir, reach - 0.008, spray_alpha, t_s)
        return renderer.render()

    # Upload initial raw texture to BOTH renderer contexts
    if paint_wall is not None:
        gl_backend.make_context_current(r_grid)
        paint_wall.dirty = True
        paint_wall.upload_if_dirty(r_grid._mjr_context)
        gl_backend.make_context_current(r_close)
        paint_wall.dirty = True
        paint_wall.upload_if_dirty(r_close._mjr_context)

    w_6cam = None if args.check_only else FFmpegPipeWriter(OUT_6CAM_MP4, GRID_W, GRID_H, fps=FPS, is_depth=False, encoder=args.encoder, crf_or_cq=22)
    w_close = None if args.check_only else FFmpegPipeWriter(OUT_CLOSEUP_MP4, CLOSEUP_W, CLOSEUP_H, fps=FPS, is_depth=False, encoder=args.encoder, crf_or_cq=21)

    prog_tiles: list[tuple[str, np.ndarray]] = []
    spray_alpha = 0.0
    t0 = time.perf_counter()

    dur_s = plan["duration_sec"]
    print(f"[2/4] {'Checking keyframes' if args.check_only else f'Rendering full {dur_s:.1f}s videos'} ...")
    for fi in tqdm(range(n_frames), desc="Spray FX", unit="step"):
        active = bool(active_arr[fi])
        # Instant full-strength trigger open on spray pass; clean quick fade-out for mist only
        if active:
            spray_alpha = 1.0
        else:
            spray_alpha = max(0.0, spray_alpha - 0.50)

        tcp_pos = tcp_arr[fi, :3]
        nozzle_dir = dir_arr[fi]
        reach = max(0.08, float(wall_x - tcp_pos[0]) / max(float(nozzle_dir[0]), 0.25))
        hit_pt = tcp_pos + reach * nozzle_dir
        if paint_wall is not None:
            if active:
                paint_wall.apply_spray(float(hit_pt[1]), float(hit_pt[2]), intensity=1.0)
            else:
                paint_wall.reset_stroke()

        need_check = fi in prog_targets
        if args.check_only and not need_check and fi != fi_6cam:
            continue

        data.qpos[:] = qpos_arr[fi]
        mujoco.mj_forward(model, data)
        bx, by, lv = float(state_arr[fi, 0]), float(state_arr[fi, 1]), float(state_arr[fi, 7])
        cams = make_fx_6cam(bx, by, lv, tcp_pos, wall_x, scene_3m2=use_3m2, edge_slow=args.edge_slow)
        t_s = fi / FPS

        # Make sure BOTH contexts refresh when paint changed
        if paint_wall is not None and paint_wall.dirty:
            gl_backend.make_context_current(r_close)
            paint_wall.upload_if_dirty(r_close._mjr_context)
            paint_wall.dirty = True
            gl_backend.make_context_current(r_grid)
            paint_wall.upload_if_dirty(r_grid._mjr_context)

        # Render 720p closeup (cam 0 = wrist_shoulder; wide_check_set uses follow view)
        close_rgb = _render_with_fx(r_close, cams[0][1], tcp_pos, nozzle_dir, reach, spray_alpha, t_s)
        if need_check:
            if fi in wide_check_set:
                wide_rgb = _render_with_fx(r_close, cams[2][1], tcp_pos, nozzle_dir, reach, spray_alpha, t_s)
                prog_tiles.append((prog_targets[fi], wide_rgb.copy()))
            else:
                prog_tiles.append((prog_targets[fi], close_rgb.copy()))
        if w_close is not None:
            w_close.write(_draw_label(close_rgb, "wrist_shoulder (720p close-up)", _phase_label(phases[fi])))

        # Render 6-cam grid
        if (not args.check_only) or fi == fi_6cam:
            sub = _phase_label(phases[fi])
            tiles = []
            for idx, (cname, cam) in enumerate(cams):
                tile = _render_with_fx(r_grid, cam, tcp_pos, nozzle_dir, reach, spray_alpha, t_s)
                tiles.append(_draw_label(tile, cname, sub if idx == 0 else ""))
            grid = np.concatenate([np.concatenate(tiles[:3], axis=1), np.concatenate(tiles[3:6], axis=1)], axis=0)
            if fi == fi_6cam:
                Image.fromarray(grid).save(SHEET_6CAM_PNG)
            if w_6cam is not None:
                w_6cam.write(grid)

    dt = time.perf_counter() - t0
    _compose_2x2(prog_tiles, PROG_PNG)

    if w_6cam is not None:
        w_6cam.close()
    if w_close is not None:
        w_close.close()
    r_grid.close()
    r_close.close()

    print(f"[3/4] Saved progression sheet: {PROG_PNG}")
    print(f"[3/4] Saved 6-cam sheet:       {SHEET_6CAM_PNG}")
    if not args.check_only:
        print(f"[4/4] DONE in {dt:.1f}s ({n_frames/dt:.1f} steps/s):")
        print(f"  6-cam MP4:   {OUT_6CAM_MP4} ({OUT_6CAM_MP4.stat().st_size/1024/1024:.2f} MB)")
        print(f"  Closeup MP4: {OUT_CLOSEUP_MP4} ({OUT_CLOSEUP_MP4.stat().st_size/1024/1024:.2f} MB)")


if __name__ == "__main__":
    main()
