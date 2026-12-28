#!/usr/bin/env python3
"""Standalone visual FX preview for the 6m dual-stage telescoping spray robot
(`assets/robots/fengtan_p320_mjcf/fengtan_p320_spray.xml`) painting the ENTIRE
4.72 m hall wall from floor (Z=0.00 m) to ceiling (Z=4.72 m) across 2 bays.

All outputs are isolated under outputs/poc/fx_eval/fengtan6m_spray_* — zero
modifications to render_spray_fx_preview.py, v2/v3 previews, or baseline XMLs.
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

gl_backend.configure_mujoco_gl_env()

import mujoco
import numpy as np
from PIL import Image
from tqdm import tqdm

from fast_rgbd_renderer import FFmpegPipeWriter
from render_spray_fx_preview import (
    _compose_2x2,
    _draw_label,
    _generate_painted_texture,
    _generate_raw_wall_texture,
    inject_spray_mist,
)
from run_p320_spray_poc import (
    FPS,
    POC_DIR,
    SCENE_XML,
    _lerp,
    _lerp_vec,
    _lookat_cam,
    _smoothstep,
    _solve_ik,
)

ROOT = Path(__file__).resolve().parents[1]
ROBOT_6M_XML = ROOT / "assets" / "robots" / "fengtan_p320_mjcf" / "fengtan_p320_spray.xml"
FX_DIR = POC_DIR / "fx_eval"
CANVAS_OBJ = FX_DIR / "_paint_canvas_6m.obj"

PROG_PNG = FX_DIR / "fengtan6m_spray_progression.png"
SHEET_6CAM_PNG = FX_DIR / "fengtan6m_spray_6cam_check.png"
OUT_6CAM_MP4 = FX_DIR / "fengtan6m_spray_6cam.mp4"
OUT_CLOSEUP_MP4 = FX_DIR / "fengtan6m_spray_closeup_720p.mp4"

TILE_W, TILE_H = 640, 360
GRID_W, GRID_H = TILE_W * 3, TILE_H * 2
CLOSEUP_W, CLOSEUP_H = 1280, 720

# Full floor-to-ceiling canvas on hognbei001 west wall (X=4.581, Z=[0.00, 4.72])
CANVAS_X = 4.574
CANVAS_Y0, CANVAS_Y1 = 5.10, 8.10
CANVAS_Z0, CANVAS_Z1 = 0.00, 4.72
TEX_W, TEX_H = 512, 768
WHEEL_RADIUS_6M = 0.125

PHASE_LABELS = {
    "unfold": "Unfold / Approach",
    "reposition_lower": "Stow & Mast Down",
    "reposition_steer_90": "4-Wheel Steer -> 90 deg",
    "reposition_crab_move": "Crab Move +0.80 m",
    "reposition_steer_0": "4-Wheel Steer -> 0 deg",
    "finish_stow": "Finish & Stow",
}


def _phase_label(ph: str) -> str:
    if ph in PHASE_LABELS:
        return PHASE_LABELS[ph]
    if ph.endswith("_unfold"):
        return f"{ph.split('_')[0].upper()} Unfold"
    if "_lift_to_" in ph:
        return f"{ph.split('_')[0].upper()} Telescoping Lift UP"
    if "_retract_" in ph:
        return f"{ph.split('_')[0].upper()} Retract"
    if "_approach_" in ph:
        return f"{ph.split('_')[0].upper()} Approach Zone"
    if "_zone" in ph:
        parts = ph.split("_")
        return f"{parts[0].upper()} {parts[1].upper()} (Spraying)"
    return ph


def _write_canvas_obj_6m(path: Path) -> None:
    """Write a 2-triangle vertical quad at X=CANVAS_X facing -X (normal=[-1, 0, 0])."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = f"""# Full-height 4.72m dynamic paint canvas facing -X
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


class DynamicPaintWall6M:
    """GPU-synced Beer-Lambert additive live paint texture for the 3.00 x 4.72 m wall."""

    def __init__(self, model: mujoco.MjModel, tex_name: str = "tex_paint_canvas_6m", sweep_speed: float = 0.34) -> None:
        self.model = model
        self.tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, tex_name)
        if self.tid < 0:
            raise RuntimeError(f"Texture {tex_name} not found")
        self.adr = int(model.tex_adr[self.tid])
        self.w = int(model.tex_width[self.tid])
        self.h = int(model.tex_height[self.tid])

        self.raw = _generate_raw_wall_texture(self.w, self.h)
        self.painted = _generate_painted_texture(self.raw)
        self.thickness = np.zeros((self.h, self.w), dtype=np.float32)
        self.coverage = np.zeros((self.h, self.w), dtype=np.float32)
        self.current = self.raw.copy()
        self.prev_yz: tuple[float, float] | None = None

        px_per_m_y = self.w / (CANVAS_Y1 - CANVAS_Y0)
        px_per_m_z = self.h / (CANVAS_Z1 - CANVAS_Z0)
        self.ry = max(8, int(round(0.21 * px_per_m_z)))
        self.rx = max(6, int(round(0.085 * px_per_m_y)))
        yy, xx = np.mgrid[-self.ry : self.ry + 1, -self.rx : self.rx + 1].astype(np.float32)
        dist = ((yy / max(self.ry * 0.72, 1.0)) ** 4) + ((xx / max(self.rx * 0.60, 1.0)) ** 2)
        amp = 0.38 * (sweep_speed / 0.52)
        self.stamp = np.exp(-1.5 * dist).astype(np.float32) * amp
        self.dirty = True

    def reset_stroke(self) -> None:
        self.prev_yz = None

    def _deposit_stamp(self, hit_y: float, hit_z: float, scale: float) -> None:
        u = (hit_y - CANVAS_Y0) / (CANVAS_Y1 - CANVAS_Y0)
        v = (hit_z - CANVAS_Z0) / (CANVAS_Z1 - CANVAS_Z0)
        if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
            return
        cx = int(round(u * (self.w - 1)))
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
        nbytes = self.w * self.h * 3
        self.model.tex_data[self.adr : self.adr + nbytes] = self.current.ravel()
        mujoco.mjr_uploadTexture(self.model, mjr_context, self.tid)
        self.dirty = False


def build_6m_fx_model(enable_paint: bool = True) -> mujoco.MjModel:
    """Build combined 6m fengtan_p320_spray + baked hall model with 4.72 m paint canvas."""
    spec = mujoco.MjSpec.from_file(str(ROBOT_6M_XML))
    spec.visual.global_.offwidth = CLOSEUP_W
    spec.visual.global_.offheight = CLOSEUP_H
    spec.visual.global_.fovy = 54.0
    spec.visual.headlight.ambient[:] = [0.36, 0.36, 0.38]
    spec.visual.headlight.diffuse[:] = [0.48, 0.47, 0.44]
    spec.visual.headlight.specular[:] = [0.22, 0.22, 0.22]
    spec.visual.quality.shadowsize = 2048
    spec.visual.map.znear = 0.002
    spec.visual.map.zfar = 3.5
    spec.stat.center[:] = [10.0, 8.0, 2.5]
    spec.stat.extent = 42.0

    spec.add_texture(
        name="sky_daylight",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.84, 0.87, 0.91],
        rgb2=[0.58, 0.63, 0.70],
        width=512,
        height=512,
    )

    scene_dir = SCENE_XML.parent
    sroot = ET.parse(SCENE_XML).getroot()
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
        _write_canvas_obj_6m(CANVAS_OBJ)
        cm = spec.add_mesh(name="paint_canvas_6m_mesh", file=str(CANVAS_OBJ.resolve()))
        cm.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        spec.add_texture(
            name="tex_paint_canvas_6m",
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
            rgb1=[0.7, 0.7, 0.7],
            width=TEX_W,
            height=TEX_H,
        )
        pmat = spec.add_material(name="mat_paint_canvas_6m")
        pmat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "tex_paint_canvas_6m"
        pmat.emission = 0.24
        pmat.specular = 0.03
        pmat.shininess = 0.08
        wb.add_geom(
            name="vis_paint_canvas_6m",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname="paint_canvas_6m_mesh",
            material="mat_paint_canvas_6m",
            group=2,
            contype=0,
            conaffinity=0,
        )

    wb.add_light(
        name="hall_key_light",
        pos=[0.6, 2.2, 6.2],
        dir=[0.44, 0.36, -0.82],
        diffuse=[0.80, 0.77, 0.72],
        specular=[0.30, 0.30, 0.30],
        castshadow=True,
    )
    wb.add_light(
        name="hall_fill_light",
        pos=[1.5, 12.2, 5.8],
        dir=[0.28, -0.45, -0.85],
        diffuse=[0.46, 0.48, 0.51],
        specular=[0.14, 0.14, 0.14],
        castshadow=False,
    )
    return spec.compile()


def _plan_6m_full_wall(model: mujoco.MjModel) -> dict:
    """5-zone telescoping trajectory covering 0.00 m floor to 4.72 m ceiling across 2 bays."""
    wall_x = 4.58
    standoff_from_wall = 1.40
    tcp_wall_offset = 0.28
    start_y = 6.20
    bay_width = 0.90
    bay_step = 0.80
    num_bays = 2
    sweep_speed = 0.34
    step_time = 0.60

    zones = [
        (0.00, 0.00, [(0.42, -50.0), (0.48, -28.0), (0.58, -10.0), (0.76, 0.0), (0.98, 0.0), (1.20, 0.0)]),
        (0.80, 0.00, [(1.42, 0.0), (1.64, 0.0), (1.86, 0.0), (2.08, 0.0)]),
        (1.60, 0.08, [(2.30, 0.0), (2.52, 0.0), (2.74, 0.0), (2.96, 0.0)]),
        (1.60, 0.96, [(3.18, 0.0), (3.40, 0.0), (3.62, 0.0), (3.84, 0.0)]),
        (1.60, 1.55, [(4.06, 0.0), (4.28, 0.0), (4.48, 8.0), (4.59, 18.0)]),
    ]

    R0 = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)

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
    s1_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "lift_stage1_joint")])
    s2_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "lift_stage2_joint")])
    bel1_qadrs = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"bellows_s1_p{i}_joint")]) for i in range(1, 5)]
    bel2_qadrs = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"bellows_s2_p{i}_joint")]) for i in range(1, 5)]
    steer_qadrs = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"steer_{w}_joint")]) for w in ("fl", "fr", "rl", "rr")]
    drive_qadrs = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"drive_{w}_joint")]) for w in ("fl", "fr", "rl", "rr")]
    servo_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "spray_servo_joint")])
    trig_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "spray_trigger_joint")])

    arm_qadr, arm_dadr, arm_ranges = [], [], []
    for i in range(1, 7):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"arm_joint{i}")
        arm_qadr.append(int(model.jnt_qposadr[jid]))
        arm_dadr.append(int(model.jnt_dofadr[jid]))
        arm_ranges.append(model.jnt_range[jid])
    arm_ranges_np = np.array(arm_ranges, dtype=np.float64)

    base_x = wall_x - standoff_from_wall
    work_x = wall_x - tcp_wall_offset
    safe_x = work_x - 0.16

    q_stow = np.array([0.0, 0.10, -0.15, 0.05, 0.0, 0.0], dtype=np.float64)
    q_seed = np.array([0.0, 0.55, -0.75, 0.20, 0.0, 0.0], dtype=np.float64)

    qpos_list, state_list, tcp_list, dir_list, phase_list, active_list = [], [], [], [], [], []
    ik_errs, rot_errs = [], []
    cur_by, cur_steer, cur_drive = start_y, 0.0, 0.0
    cur_s1, cur_s2, cur_arm = 0.0, 0.0, q_stow.copy()

    def _set_lift(s1: float, s2: float) -> None:
        data.qpos[s1_qadr] = s1
        data.qpos[s2_qadr] = s2
        for i, qa in enumerate(bel1_qadrs):
            data.qpos[qa] = 0.25 * (i + 1) * s1
        for i, qa in enumerate(bel2_qadrs):
            data.qpos[qa] = 0.25 * (i + 1) * s2

    def _ik_at(by: float, s1: float, s2: float, tgt: np.ndarray, pitch_deg: float, seed: np.ndarray):
        mujoco.mj_resetData(model, data)
        data.qpos[fb_qadr : fb_qadr + 3] = [base_x, by, 0.0]
        data.qpos[fb_qadr + 3 : fb_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        _set_lift(s1, s2)
        return _solve_ik(model, data, site_id, arm_qadr, arm_dadr, arm_ranges_np, tgt, _R_pitch(pitch_deg), seed, max_iters=60)

    def _rec(by: float, steer: float, drive: float, s1: float, s2: float, arm_q: np.ndarray, active: bool, ph: str, pe: float = 0.0, re: float = 0.0):
        mujoco.mj_resetData(model, data)
        data.qpos[fb_qadr : fb_qadr + 3] = [base_x, by, 0.0]
        data.qpos[fb_qadr + 3 : fb_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        for qa in steer_qadrs:
            data.qpos[qa] = steer
        for qa in drive_qadrs:
            data.qpos[qa] = drive
        _set_lift(s1, s2)
        for i, qa in enumerate(arm_qadr):
            data.qpos[qa] = arm_q[i]
        data.qpos[servo_qadr] = 0.70 if active else 0.0
        data.qpos[trig_qadr] = 0.42 if active else 0.0
        mujoco.mj_forward(model, data)
        tp = data.site_xpos[site_id].copy()
        tq = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(tq, data.site_xmat[site_id])
        # For fengtan_p320_spray, nozzle points along local +X axis!
        ndir = data.site_xmat[site_id].reshape(3, 3)[:, 0].copy()
        st = np.array([base_x, by, 0.0, steer, s1, s2, *arm_q.tolist(), float(active)], dtype=np.float32)
        qpos_list.append(data.qpos.copy())
        state_list.append(st)
        tcp_list.append(np.concatenate([tp, tq]).astype(np.float32))
        dir_list.append(ndir.astype(np.float32))
        phase_list.append(ph)
        active_list.append(active)
        if active:
            ik_errs.append(pe)
            rot_errs.append(re)

    # Unfold to Bay 1 Zone 1 lowest pass
    z0_s1, z0_s2, z0_specs = zones[0]
    p0 = np.array([work_x, cur_by - 0.5 * bay_width, z0_specs[0][0]], dtype=np.float64)
    q0, _, _ = _ik_at(cur_by, z0_s1, z0_s2, p0, z0_specs[0][1], q_seed)
    n_u = int(round(2.2 * FPS))
    for k in range(n_u):
        s = _smoothstep(k / max(n_u - 1, 1))
        _rec(cur_by, 0.0, 0.0, z0_s1, z0_s2, _lerp_vec(q_stow, q0, s), False, "unfold")
    cur_arm = q0.copy()

    for b_idx in range(num_bays):
        bl = f"bay{b_idx + 1}"
        for z_idx, (zs1, zs2, zspecs) in enumerate(zones):
            zname = f"{bl}_zone{z_idx + 1}"
            pts = _raster(work_x, cur_by, bay_width, zspecs)
            for tgt, pdeg, act in pts:
                cur_arm, pe, re = _ik_at(cur_by, cur_s1, cur_s2, tgt, pdeg, cur_arm)
                _rec(cur_by, cur_steer, cur_drive, cur_s1, cur_s2, cur_arm, act, zname, pe, re)

            if z_idx < len(zones) - 1:
                ns1, ns2, nspecs = zones[z_idx + 1]
                # Retract away from wall
                p_ret = pts[-1][0].copy()
                p_ret[0] = safe_x
                q_ret, _, _ = _ik_at(cur_by, cur_s1, cur_s2, p_ret, zspecs[-1][1], cur_arm)
                n_ret = int(round(0.9 * FPS))
                for k in range(1, n_ret + 1):
                    _rec(cur_by, cur_steer, cur_drive, cur_s1, cur_s2, _lerp_vec(cur_arm, q_ret, _smoothstep(k / n_ret)), False, f"{bl}_retract_{z_idx+1}")
                cur_arm = q_ret.copy()

                # Telescoping lift step up to next zone
                p_next = np.array([work_x, cur_by - 0.5 * bay_width, nspecs[0][0]], dtype=np.float64)
                p_next_safe = p_next.copy()
                p_next_safe[0] = safe_x
                q_next_safe, _, _ = _ik_at(cur_by, ns1, ns2, p_next_safe, nspecs[0][1], q_seed)
                n_lift = int(round(2.6 * FPS))
                s1_0, s2_0, a0 = cur_s1, cur_s2, cur_arm.copy()
                for k in range(1, n_lift + 1):
                    s = _smoothstep(k / n_lift)
                    _rec(cur_by, cur_steer, cur_drive, _lerp(s1_0, ns1, s), _lerp(s2_0, ns2, s), _lerp_vec(a0, q_next_safe, s), False, f"{bl}_lift_to_{z_idx+2}")
                cur_s1, cur_s2, cur_arm = ns1, ns2, q_next_safe.copy()

                # Approach next zone start point
                q_in, _, _ = _ik_at(cur_by, cur_s1, cur_s2, p_next, nspecs[0][1], cur_arm)
                n_in = int(round(0.9 * FPS))
                for k in range(1, n_in + 1):
                    _rec(cur_by, cur_steer, cur_drive, cur_s1, cur_s2, _lerp_vec(cur_arm, q_in, _smoothstep(k / n_in)), False, f"{bl}_approach_{z_idx+2}")
                cur_arm = q_in.copy()

        if b_idx < num_bays - 1:
            n_down = int(round(4.5 * FPS))
            s1_0, s2_0, a0 = cur_s1, cur_s2, cur_arm.copy()
            for k in range(1, n_down + 1):
                s = _smoothstep(k / n_down)
                _rec(cur_by, 0.0, cur_drive, _lerp(s1_0, 0.0, s), _lerp(s2_0, 0.0, s), _lerp_vec(a0, q_stow, s), False, "reposition_lower")
            cur_s1, cur_s2, cur_arm = 0.0, 0.0, q_stow.copy()

            n_steer = int(round(1.5 * FPS))
            for k in range(1, n_steer + 1):
                _rec(cur_by, _lerp(0.0, math.pi / 2.0, _smoothstep(k / n_steer)), cur_drive, cur_s1, cur_s2, cur_arm, False, "reposition_steer_90")
            cur_steer = math.pi / 2.0

            n_move = int(round(4.2 * FPS))
            y0, y1, d0 = cur_by, cur_by + bay_step, cur_drive
            for k in range(1, n_move + 1):
                yk = _lerp(y0, y1, _smoothstep(k / n_move))
                dk = d0 + (yk - y0) / WHEEL_RADIUS_6M
                _rec(yk, cur_steer, dk, cur_s1, cur_s2, cur_arm, False, "reposition_crab_move")
            cur_by = y1
            cur_drive = d0 + bay_step / WHEEL_RADIUS_6M

            for k in range(1, n_steer + 1):
                _rec(cur_by, _lerp(math.pi / 2.0, 0.0, _smoothstep(k / n_steer)), cur_drive, cur_s1, cur_s2, cur_arm, False, "reposition_steer_0")
            cur_steer = 0.0

            p_next = np.array([work_x, cur_by - 0.5 * bay_width, z0_specs[0][0]], dtype=np.float64)
            q_next, _, _ = _ik_at(cur_by, z0_s1, z0_s2, p_next, z0_specs[0][1], q_seed)
            n_unf2 = int(round(2.0 * FPS))
            for k in range(1, n_unf2 + 1):
                _rec(cur_by, 0.0, cur_drive, z0_s1, z0_s2, _lerp_vec(cur_arm, q_next, _smoothstep(k / n_unf2)), False, f"bay{b_idx+2}_unfold")
            cur_arm = q_next.copy()

    n_end = int(round(4.5 * FPS))
    s1_0, s2_0, a0 = cur_s1, cur_s2, cur_arm.copy()
    for k in range(1, n_end + 1):
        s = _smoothstep(k / n_end)
        _rec(cur_by, 0.0, cur_drive, _lerp(s1_0, 0.0, s), _lerp(s2_0, 0.0, s), _lerp_vec(a0, q_stow, s), False, "finish_stow")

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
        "ik_rot_err_max_deg": round(float(math.degrees(np.max(rot_errs))), 3) if rot_errs else 0.0,
        "base_x": base_x,
        "wall_x": wall_x,
        "sweep_speed": sweep_speed,
        "bay_width": bay_width,
    }


def make_6m_6cam(
    base_x: float,
    base_y: float,
    total_lift: float,
    tcp_pos: np.ndarray,
    wall_x: float,
) -> list[tuple[str, mujoco.MjvCamera]]:
    """6 cameras framed cleanly for the full 4.72 m floor-to-ceiling telescoping robot."""
    tz = float(tcp_pos[2])
    cam1 = _lookat_cam(
        [base_x + 0.30, base_y - 1.38, float(np.clip(0.85 * tz + 0.45, 0.65, 4.45))],
        [wall_x - 0.08, base_y + 0.02, float(np.clip(tz, 0.35, 4.45))],
    )
    cam2 = _lookat_cam(
        [base_x + 0.58, base_y - 0.98, float(np.clip(0.82 * tz + 0.40, 0.55, 4.35))],
        [wall_x - 0.08, base_y + 0.04, float(np.clip(tz, 0.30, 4.45))],
    )
    return [
        ("wrist_shoulder", cam1),
        ("front", cam2),
        ("follow", _lookat_cam([base_x - 3.10, base_y - 4.45, 2.55 + 0.18 * total_lift], [base_x + 0.70, base_y + 0.20, 2.40])),
        ("left", _lookat_cam([base_x - 2.90, 11.40, 2.45], [wall_x - 0.60, 6.60, 2.30])),
        ("right", _lookat_cam([base_x - 2.80, 2.00, 2.45], [wall_x - 0.60, 6.60, 2.30])),
        ("top", _lookat_cam([-3.20, 6.60, 7.60], [3.50, 6.60, 2.15])),
    ]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-mist", action="store_true")
    parser.add_argument("--no-paint", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--encoder", default="auto", help="Video encoder (auto, h264_nvenc, h264_vaapi, h264_qsv, h264_amf, h264_mf, libx264)")
    args = parser.parse_args()

    enable_mist = not args.no_mist
    enable_paint = not args.no_paint
    FX_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[1/4] Building 6m fengtan_p320_spray + baked hall (mist={enable_mist}, live_paint={enable_paint}) ...")
    model = build_6m_fx_model(enable_paint=enable_paint)
    data = mujoco.MjData(model)
    plan = _plan_6m_full_wall(model)
    n_frames = plan["num_frames"]
    wall_x = plan["wall_x"]
    sweep_speed = float(plan["sweep_speed"])
    pass_len = max(1, int(round((float(plan["bay_width"]) / sweep_speed) * FPS)))
    print(
        f"  Planned {n_frames} frames ({plan['duration_sec']:.2f}s @ {FPS}fps, v={sweep_speed:.2f}m/s) "
        f"| IK mean={plan['ik_pos_err_mean_mm']}mm max={plan['ik_pos_err_max_mm']}mm "
        f"rot={plan['ik_rot_err_mean_deg']}deg (max {plan['ik_rot_err_max_deg']}deg)"
    )

    paint_wall = DynamicPaintWall6M(model, sweep_speed=sweep_speed) if enable_paint else None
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

    def _mid(ph: str) -> int:
        idxs = [i for i, p in enumerate(phases) if p == ph]
        return idxs[len(idxs) // 2] if idxs else 0

    b1_z1_idxs = [i for i, p in enumerate(phases) if p == "bay1_zone1" and active_arr[i]]
    b1_z5_idxs = [i for i, p in enumerate(phases) if p == "bay1_zone5" and active_arr[i]]
    b2_z5_idxs = [i for i, p in enumerate(phases) if p == "bay2_zone5" and active_arr[i]]

    fi_b1_floor = b1_z1_idxs[min(len(b1_z1_idxs) - 1, pass_len // 2)] if b1_z1_idxs else 0
    fi_b1_mid = _mid("bay1_zone3")
    fi_b1_top = b1_z5_idxs[max(0, len(b1_z5_idxs) - pass_len // 2)] if b1_z5_idxs else 0
    fi_done = n_frames - 1
    fi_6cam = b2_z5_idxs[max(0, len(b2_z5_idxs) - pass_len // 2)] if b2_z5_idxs else fi_done

    prog_targets = {
        fi_b1_floor: "1. Floor Pass (Z=0.00m, Pitch -50 deg)",
        fi_b1_mid: "2. Mid Height (Stage 1 Full Lift, Z=2.3-3.0m)",
        fi_b1_top: "3. Ceiling Pass (Z=4.72m, 2-Stage Lift, Pitch +18 deg)",
        fi_done: "4. Finished 2 Bays (0.00-4.72m Full Hall Height)",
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
    for fi in tqdm(range(n_frames), desc="6m Spray FX", unit="step"):
        active = bool(active_arr[fi])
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
        bx, by = float(state_arr[fi, 0]), float(state_arr[fi, 1])
        total_lift = float(state_arr[fi, 4] + state_arr[fi, 5])
        cams = make_6m_6cam(bx, by, total_lift, tcp_pos, wall_x)
        t_s = fi / FPS

        if paint_wall is not None and paint_wall.dirty:
            gl_backend.make_context_current(r_close)
            paint_wall.upload_if_dirty(r_close._mjr_context)
            paint_wall.dirty = True
            gl_backend.make_context_current(r_grid)
            paint_wall.upload_if_dirty(r_grid._mjr_context)

        close_rgb = _render_with_fx(r_close, cams[0][1], tcp_pos, nozzle_dir, reach, spray_alpha, t_s)
        if need_check:
            if fi in (fi_b1_mid, fi_done):
                wide_rgb = _render_with_fx(r_close, cams[2][1], tcp_pos, nozzle_dir, reach, spray_alpha, t_s)
                prog_tiles.append((prog_targets[fi], wide_rgb.copy()))
            else:
                prog_tiles.append((prog_targets[fi], close_rgb.copy()))
        if w_close is not None:
            w_close.write(_draw_label(close_rgb, "wrist_shoulder (720p close-up)", _phase_label(phases[fi])))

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
