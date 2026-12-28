#!/usr/bin/env python3
"""End-to-end 6-camera 720p@30fps full-wall SPRAYING POC using the user's original
P320_Max.usd robot (converted to assets/robots/P320_Max_mjcf/p320_max.xml) inside
interior_baked_scene.xml.

Outputs (independent of the sander POC):
  - outputs/poc/lerobot_v3_p320_spray/
  - outputs/poc/p320_spray_preview_6cam.mp4
  - outputs/poc/p320_spray_filmstrip_check.png
  - outputs/poc/p320_spray_depth_sample_720p.png
  - outputs/poc/p320_spray_metrics.json
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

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
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from fast_rgbd_renderer import FastRGBDRenderer, FFmpegPipeWriter, depth_to_gray8

ROOT = Path(__file__).resolve().parent.parent
ROBOT_XML = ROOT / "assets" / "robots" / "P320_Max_mjcf" / "p320_max.xml"
SCENE_XML = ROOT / "assets" / "scenes" / "interior_baked_mjcf" / "interior_baked_scene.xml"

POC_DIR = ROOT / "outputs" / "poc"
DATASET_DIR = POC_DIR / "lerobot_v3_p320_spray"
PREVIEW_MP4 = POC_DIR / "p320_spray_preview_6cam.mp4"
FILMSTRIP_PNG = POC_DIR / "p320_spray_filmstrip_check.png"
DEPTH_SAMPLE_PNG = POC_DIR / "p320_spray_depth_sample_720p.png"
METRICS_JSON = POC_DIR / "p320_spray_metrics.json"

WIDTH = 1280
HEIGHT = 720
FPS = 30
DEPTH_RANGE_M = (0.0, 10.0)
WHEEL_RADIUS = 0.089

CAM_NAMES = [
    "exo_wide",
    "exo_track",
    "exo_high",
    "chassis_front",
    "mast_side",
    "wrist",
]

STATE_NAMES = [
    "base_x", "base_y", "base_yaw",
    "steer_1", "steer_2", "steer_3", "steer_4",
    "lift_joint",
    "arm_j1", "arm_j2", "arm_j3", "arm_j4", "arm_j5", "arm_j6",
    "spray_cmd", "tool_active",
]


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _lerp(a: float, b: float, s: float) -> float:
    return a + (b - a) * s


def _lerp_vec(a: np.ndarray, b: np.ndarray, s: float) -> np.ndarray:
    return a + (b - a) * s


def _rot_err_vec(R_cur: np.ndarray, R_tgt: np.ndarray) -> np.ndarray:
    R_err = R_tgt @ R_cur.T
    return 0.5 * np.array([
        R_err[2, 1] - R_err[1, 2],
        R_err[0, 2] - R_err[2, 0],
        R_err[1, 0] - R_err[0, 1],
    ], dtype=np.float64)


def build_combined_model() -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(ROBOT_XML))
    spec.visual.global_.offwidth = WIDTH
    spec.visual.global_.offheight = HEIGHT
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
    max_iters: int = 36,
    pos_weight: float = 1.0,
    rot_weight: float = 0.28,
    damping: float = 0.055,
    max_dq_step: float = 0.15,
) -> tuple[np.ndarray, float, float]:
    q = q_init.copy()
    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)

    for _ in range(max_iters):
        for i, qa in enumerate(arm_qadr):
            data.qpos[qa] = q[i]
        mujoco.mj_forward(model, data)

        e_pos = target_pos - data.site_xpos[site_id]
        e_rot = _rot_err_vec(data.site_xmat[site_id].reshape(3, 3), target_R)
        pe = float(np.linalg.norm(e_pos))
        re = float(np.linalg.norm(e_rot))
        if pe < 0.0015 and re < 0.015:
            return q, pe, re

        mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
        J = np.vstack([jacp[:, arm_dadr] * pos_weight, jacr[:, arm_dadr] * rot_weight])
        err = np.concatenate([e_pos * pos_weight, e_rot * rot_weight])
        dq = J.T @ np.linalg.solve(J @ J.T + (damping ** 2) * np.eye(6), err)
        m_abs = float(np.abs(dq).max())
        if m_abs > max_dq_step:
            dq *= max_dq_step / m_abs
        q = np.clip(q + dq, arm_ranges[:, 0], arm_ranges[:, 1])

    for i, qa in enumerate(arm_qadr):
        data.qpos[qa] = q[i]
    mujoco.mj_forward(model, data)
    pe = float(np.linalg.norm(target_pos - data.site_xpos[site_id]))
    re = float(np.linalg.norm(_rot_err_vec(data.site_xmat[site_id].reshape(3, 3), target_R)))
    return q, pe, re


def _raster_waypoints(
    work_x: float,
    center_y: float,
    width_y: float,
    z_lo: float,
    z_hi: float,
    num_passes: int,
    fps: int,
    sweep_speed: float = 0.34,
    step_time: float = 0.65,
) -> list[tuple[np.ndarray, bool]]:
    frames: list[tuple[np.ndarray, bool]] = []
    yl = center_y - 0.5 * width_y
    yr = center_y + 0.5 * width_y
    z_vals = np.linspace(z_lo, z_hi, num_passes)
    prev: np.ndarray | None = None
    for idx, z in enumerate(z_vals):
        ya, yb = (yl, yr) if (idx % 2 == 0) else (yr, yl)
        p0 = np.array([work_x, ya, float(z)], dtype=np.float64)
        p1 = np.array([work_x, yb, float(z)], dtype=np.float64)
        if prev is not None:
            ns = max(8, int(round(step_time * fps)))
            for k in range(1, ns + 1):
                frames.append((_lerp_vec(prev, p0, _smoothstep(k / ns)), False))
        dist = float(np.linalg.norm(p1 - p0))
        nw = max(15, int(round((dist / sweep_speed) * fps)))
        for k in range(1, nw + 1):
            s = _smoothstep(k / nw) if (k < 6 or k > nw - 6) else (k / nw)
            frames.append((_lerp_vec(p0, p1, s), True))
        prev = p1
    return frames


def plan_p320_spray(
    model: mujoco.MjModel,
    wall_x: float = 4.58,
    standoff_from_wall: float = 1.32,
    tcp_wall_offset: float = 0.25,
    start_y: float = 6.20,
    bay_width: float = 0.88,
    bay_step: float = 1.25,
    num_bays: int = 2,
    lower_lift: float = 0.08,
    upper_lift: float = 0.72,
    lower_z: tuple[float, float] = (0.95, 1.35),
    upper_z: tuple[float, float] = (1.58, 2.02),
    passes_per_zone: int = 3,
) -> dict[str, Any]:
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

    # Target orientation: nozzle (-local X) points straight along world +X into wall,
    # nozzle local +Z points along world -Y (matching yaw=pi upright pose)
    target_R = np.array([
        [-1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, -1.0, 0.0],
    ], dtype=np.float64)

    base_x = wall_x - standoff_from_wall
    work_x = wall_x - tcp_wall_offset
    safe_x = work_x - 0.16

    q_stow = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    q_seed = np.array([0.0, 0.15, -0.25, 0.10, 0.0, 0.0], dtype=np.float64)

    qpos_list: list[np.ndarray] = []
    state_list: list[np.ndarray] = []
    tcp_list: list[np.ndarray] = []
    phase_list: list[str] = []
    active_list: list[bool] = []
    ik_errs: list[float] = []
    rot_errs: list[float] = []

    cur_by = start_y
    cur_steer = 0.0
    cur_drive = 0.0
    cur_lift = lower_lift
    cur_arm = q_stow.copy()

    def _set_base_lift(by: float, lv: float) -> None:
        mujoco.mj_resetData(model, data)
        data.qpos[fb_qadr : fb_qadr + 3] = [base_x, by, 0.0]
        data.qpos[fb_qadr + 3 : fb_qadr + 7] = [0.0, 0.0, 0.0, 1.0]  # yaw = pi
        data.qpos[lift_qadr] = lv

    def _ik_at(by: float, lv: float, tgt: np.ndarray, seed: np.ndarray) -> tuple[np.ndarray, float, float]:
        _set_base_lift(by, lv)
        return _solve_ik(model, data, site_id, arm_qadr, arm_dadr, arm_ranges_np, tgt, target_R, seed)

    def _record(by: float, steer: float, drive: float, lv: float, arm_q: np.ndarray, active: bool, phase: str, pe: float = 0.0, re: float = 0.0) -> None:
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

        st = np.array([
            base_x, by, math.pi,
            steer, steer, steer, steer,
            lv,
            *arm_q.tolist(),
            1.0 if active else 0.0,
            1.0 if active else 0.0,
        ], dtype=np.float32)
        qpos_list.append(data.qpos.copy())
        state_list.append(st)
        tcp_list.append(np.concatenate([tp, tq]).astype(np.float32))
        phase_list.append(phase)
        active_list.append(active)
        if active:
            ik_errs.append(pe)
            rot_errs.append(re)

    # Phase 0: unfold into bay 1 lower start (2.0s)
    p0 = np.array([work_x, cur_by - 0.5 * bay_width, lower_z[0]], dtype=np.float64)
    q0, _, _ = _ik_at(cur_by, lower_lift, p0, q_seed)
    n_unf = int(round(2.0 * FPS))
    for k in range(n_unf):
        s = _smoothstep(k / max(n_unf - 1, 1))
        _record(cur_by, 0.0, 0.0, _lerp(0.0, lower_lift, s), _lerp_vec(q_stow, q0, s), False, "unfold")
    cur_arm = q0.copy()
    cur_lift = lower_lift

    for b_idx in range(num_bays):
        bl = f"bay{b_idx + 1}"
        # Lower zone spray passes
        lo_pts = _raster_waypoints(work_x, cur_by, bay_width, lower_z[0], lower_z[1], passes_per_zone, FPS)
        for tgt, act in lo_pts:
            cur_arm, pe, re = _ik_at(cur_by, cur_lift, tgt, cur_arm)
            _record(cur_by, cur_steer, cur_drive, cur_lift, cur_arm, act, f"{bl}_lower", pe, re)

        # Retract -> lift UP -> approach upper zone
        p_ret = lo_pts[-1][0].copy(); p_ret[0] = safe_x
        q_ret, _, _ = _ik_at(cur_by, cur_lift, p_ret, cur_arm)
        for k in range(1, int(round(0.9 * FPS)) + 1):
            _record(cur_by, cur_steer, cur_drive, cur_lift, _lerp_vec(cur_arm, q_ret, _smoothstep(k / (0.9 * FPS))), False, f"{bl}_retract")
        cur_arm = q_ret.copy()

        p_up = np.array([work_x, cur_by - 0.5 * bay_width, upper_z[0]], dtype=np.float64)
        p_up_safe = p_up.copy(); p_up_safe[0] = safe_x
        q_up_safe, _, _ = _ik_at(cur_by, upper_lift, p_up_safe, q_seed)
        n_lift = int(round(2.4 * FPS))
        for k in range(1, n_lift + 1):
            s = _smoothstep(k / n_lift)
            _record(cur_by, cur_steer, cur_drive, _lerp(cur_lift, upper_lift, s), _lerp_vec(cur_arm, q_up_safe, s), False, f"{bl}_lift_up")
        cur_lift = upper_lift
        cur_arm = q_up_safe.copy()

        q_up, _, _ = _ik_at(cur_by, cur_lift, p_up, cur_arm)
        n_in = int(round(0.8 * FPS))
        for k in range(1, n_in + 1):
            _record(cur_by, cur_steer, cur_drive, cur_lift, _lerp_vec(cur_arm, q_up, _smoothstep(k / n_in)), False, f"{bl}_approach_upper")
        cur_arm = q_up.copy()

        # Upper zone spray passes
        up_pts = _raster_waypoints(work_x, cur_by, bay_width, upper_z[0], upper_z[1], passes_per_zone, FPS)
        for tgt, act in up_pts:
            cur_arm, pe, re = _ik_at(cur_by, cur_lift, tgt, cur_arm)
            _record(cur_by, cur_steer, cur_drive, cur_lift, cur_arm, act, f"{bl}_upper", pe, re)

        # Crab reposition to next bay
        if b_idx < num_bays - 1:
            n_down = int(round(2.5 * FPS))
            l0, a0 = cur_lift, cur_arm.copy()
            for k in range(1, n_down + 1):
                s = _smoothstep(k / n_down)
                _record(cur_by, 0.0, cur_drive, _lerp(l0, lower_lift, s), _lerp_vec(a0, q_stow, s), False, "reposition_lower")
            cur_lift, cur_arm = lower_lift, q_stow.copy()

            n_steer = int(round(1.1 * FPS))
            for k in range(1, n_steer + 1):
                _record(cur_by, _lerp(0.0, math.pi / 2.0, _smoothstep(k / n_steer)), cur_drive, cur_lift, cur_arm, False, "reposition_steer_90")
            cur_steer = math.pi / 2.0

            n_move = int(round(3.6 * FPS))
            y0, y1, d0 = cur_by, cur_by + bay_step, cur_drive
            for k in range(1, n_move + 1):
                yk = _lerp(y0, y1, _smoothstep(k / n_move))
                dk = d0 + (yk - y0) / WHEEL_RADIUS
                _record(yk, cur_steer, dk, cur_lift, cur_arm, False, "reposition_crab_move")
            cur_by = y1
            cur_drive = d0 + bay_step / WHEEL_RADIUS

            for k in range(1, n_steer + 1):
                _record(cur_by, _lerp(math.pi / 2.0, 0.0, _smoothstep(k / n_steer)), cur_drive, cur_lift, cur_arm, False, "reposition_steer_0")
            cur_steer = 0.0

            p_next = np.array([work_x, cur_by - 0.5 * bay_width, lower_z[0]], dtype=np.float64)
            q_next, _, _ = _ik_at(cur_by, cur_lift, p_next, q_seed)
            n_unf2 = int(round(1.6 * FPS))
            for k in range(1, n_unf2 + 1):
                _record(cur_by, 0.0, cur_drive, cur_lift, _lerp_vec(cur_arm, q_next, _smoothstep(k / n_unf2)), False, f"bay{b_idx+2}_unfold")
            cur_arm = q_next.copy()

    # Final stow
    n_end = int(round(2.0 * FPS))
    l0, a0 = cur_lift, cur_arm.copy()
    for k in range(1, n_end + 1):
        s = _smoothstep(k / n_end)
        _record(cur_by, 0.0, cur_drive, _lerp(l0, 0.0, s), _lerp_vec(a0, q_stow, s), False, "finish_stow")

    return {
        "qpos": np.stack(qpos_list, axis=0),
        "state": np.stack(state_list, axis=0),
        "tcp_pose": np.stack(tcp_list, axis=0),
        "phases": phase_list,
        "active": active_list,
        "num_frames": len(qpos_list),
        "duration_sec": round(len(qpos_list) / FPS, 3),
        "ik_pos_err_mean_mm": round(float(np.mean(ik_errs) * 1000.0), 3) if ik_errs else 0.0,
        "ik_pos_err_max_mm": round(float(np.max(ik_errs) * 1000.0), 3) if ik_errs else 0.0,
        "ik_rot_err_mean_deg": round(float(math.degrees(np.mean(rot_errs))), 3) if rot_errs else 0.0,
        "base_x": base_x,
        "wall_x": wall_x,
    }


def _lookat_cam(eye: np.ndarray | list[float], target: np.ndarray | list[float]) -> mujoco.MjvCamera:
    e = np.asarray(eye, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    fwd = t - e
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = t
    cam.distance = max(float(np.linalg.norm(fwd)), 0.05)
    cam.azimuth = math.degrees(math.atan2(fwd[1], fwd[0]))
    cam.elevation = math.degrees(math.atan2(fwd[2], math.hypot(fwd[0], fwd[1])))
    return cam


def _make_cameras(
    data: mujoco.MjData,
    base_x: float,
    base_y: float,
    lift_val: float,
    tcp_pos: np.ndarray,
    wall_x: float,
) -> dict[str, mujoco.MjvCamera]:
    """6 clean, unobstructed cameras (tuned after sander POC review)."""
    cams: dict[str, mujoco.MjvCamera] = {}
    # 1. Fixed hall-wide overview
    cams["exo_wide"] = _lookat_cam([-1.35, 3.30, 2.25], [3.55, 6.90, 1.40])
    # 2. Smooth side tracking camera following lateral crab move
    cams["exo_track"] = _lookat_cam([base_x - 0.55, base_y - 2.35, 1.75 + 0.35 * lift_val], [base_x + 0.75, base_y + 0.05, 1.25 + 0.55 * lift_val])
    # 3. High oblique overview
    cams["exo_high"] = _lookat_cam([-1.85, 10.70, 3.75], [3.55, 6.85, 1.30])
    # 4. Chassis-front side-outboard view (frames arm + nozzle + wall cleanly even when stowed!)
    cams["chassis_front"] = _lookat_cam([base_x + 0.42, base_y - 0.78, 1.25 + 0.35 * lift_val], [wall_x - 0.08, base_y + 0.10, 1.15 + 0.75 * lift_val])
    # 5. Mast side-elevated view
    cams["mast_side"] = _lookat_cam([base_x + 0.25, base_y - 1.45, 1.55 + 0.65 * lift_val], [wall_x - 0.20, base_y, 1.20 + 0.80 * lift_val])
    # 6. Hand-eye wrist view shifted clear of mast & nozzle body
    eye_w = tcp_pos + np.array([-0.55, -0.45, 0.24], dtype=np.float64)
    eye_w[0] = min(eye_w[0], wall_x - 0.50)
    tgt_w = np.array([wall_x, tcp_pos[1], tcp_pos[2]], dtype=np.float64)
    cams["wrist"] = _lookat_cam(eye_w, tgt_w)
    return cams


def _stats_for_array(arr: np.ndarray) -> dict[str, list[float]]:
    a = arr.astype(np.float64)
    return {
        "min": [round(float(x), 6) for x in a.min(axis=0)],
        "max": [round(float(x), 6) for x in a.max(axis=0)],
        "mean": [round(float(x), 6) for x in a.mean(axis=0)],
        "std": [round(float(x), 6) for x in a.std(axis=0)],
        "count": [int(a.shape[0])],
    }


def _build_lerobot_meta(
    dataset_dir: Path,
    state_arr: np.ndarray,
    action_arr: np.ndarray,
    tcp_arr: np.ndarray,
    num_frames: int,
    duration_sec: float,
    task_text: str,
) -> None:
    meta_dir = dataset_dir / "meta"
    ep_dir = meta_dir / "episodes" / "chunk-000"
    ep_dir.mkdir(parents=True, exist_ok=True)

    pq.write_table(pa.table({
        "task_index": pa.array([0], type=pa.int64()),
        "task": pa.array([task_text], type=pa.string()),
    }), meta_dir / "tasks.parquet")

    ep_row: dict[str, Any] = {
        "episode_index": pa.array([0], type=pa.int64()),
        "tasks": pa.array([[task_text]], type=pa.list_(pa.string())),
        "length": pa.array([num_frames], type=pa.int64()),
        "data/chunk_index": pa.array([0], type=pa.int64()),
        "data/file_index": pa.array([0], type=pa.int64()),
        "dataset_from_index": pa.array([0], type=pa.int64()),
        "dataset_to_index": pa.array([num_frames], type=pa.int64()),
    }
    for cname in CAM_NAMES:
        for suffix in ("", "_depth"):
            key = f"observation.images.{cname}{suffix}"
            ep_row[f"videos/{key}/chunk_index"] = pa.array([0], type=pa.int64())
            ep_row[f"videos/{key}/file_index"] = pa.array([0], type=pa.int64())
            ep_row[f"videos/{key}/from_timestamp"] = pa.array([0.0], type=pa.float64())
            ep_row[f"videos/{key}/to_timestamp"] = pa.array([float(duration_sec)], type=pa.float64())
    pq.write_table(pa.table(ep_row), ep_dir / "file-000.parquet")

    features: dict[str, Any] = {
        "observation.state": {"dtype": "float32", "shape": [len(STATE_NAMES)], "names": STATE_NAMES},
        "action": {"dtype": "float32", "shape": [len(STATE_NAMES)], "names": STATE_NAMES},
        "observation.tcp_pose": {"dtype": "float32", "shape": [7], "names": ["x", "y", "z", "qw", "qx", "qy", "qz"]},
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }
    for cname in CAM_NAMES:
        features[f"observation.images.{cname}"] = {
            "dtype": "video",
            "shape": [HEIGHT, WIDTH, 3],
            "names": ["height", "width", "channels"],
            "info": {"video.fps": FPS, "video.height": HEIGHT, "video.width": WIDTH, "video.channels": 3, "video.codec": "h264", "video.pix_fmt": "yuv420p", "has_audio": False},
        }
        features[f"observation.images.{cname}_depth"] = {
            "dtype": "video",
            "shape": [HEIGHT, WIDTH, 1],
            "names": ["height", "width", "channels"],
            "info": {"video.fps": FPS, "video.height": HEIGHT, "video.width": WIDTH, "video.channels": 1, "video.codec": "h264", "video.pix_fmt": "yuv420p", "has_audio": False, "depth_range_m": list(DEPTH_RANGE_M), "depth_encoding": "linear_uint8_0_10m"},
        }

    info = {
        "codebase_version": "v3.0",
        "robot_type": "p320_max_usd_spray",
        "fps": FPS,
        "total_episodes": 1,
        "total_frames": num_frames,
        "total_tasks": 1,
        "chunks_size": 1000,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 200,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": features,
    }
    (meta_dir / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    stats = {
        "observation.state": _stats_for_array(state_arr),
        "action": _stats_for_array(action_arr),
        "observation.tcp_pose": _stats_for_array(tcp_arr),
        "timestamp": _stats_for_array((np.arange(num_frames, dtype=np.float32) / FPS).reshape(-1, 1)),
    }
    (meta_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")


def _build_6cam_preview_mp4(dataset_dir: Path, out_mp4: Path) -> None:
    inputs = []
    for cname in CAM_NAMES:
        p = dataset_dir / "videos" / f"observation.images.{cname}" / "chunk-000" / "file-000.mp4"
        inputs.extend(["-i", str(p)])
    fp = [
        f"[{i}:v]scale=640:360,drawtext=text='{c}':x=12:y=10:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=4[v{i}]"
        for i, c in enumerate(CAM_NAMES)
    ]
    fp.append("[v0][v1][v2][v3][v4][v5]xstack=inputs=6:layout=0_0|640_0|1280_0|0_360|640_360|1280_360[vout]")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", ";".join(fp), "-map", "[vout]", "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p", "-r", str(FPS), "-fps_mode", "cfr", "-movflags", "+faststart", str(out_mp4)]
    res = subprocess.run(cmd, capture_output=True, text=True, creationflags=platform_hw.subprocess_creationflags())
    if res.returncode != 0:
        fp2 = [f"[{i}:v]scale=640:360[v{i}]" for i in range(6)]
        fp2.append("[v0][v1][v2][v3][v4][v5]xstack=inputs=6:layout=0_0|640_0|1280_0|0_360|640_360|1280_360[vout]")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", ";".join(fp2), "-map", "[vout]", "-c:v", "libx264", "-preset", "fast", "-crf", "23", "-pix_fmt", "yuv420p", "-r", str(FPS), "-fps_mode", "cfr", "-movflags", "+faststart", str(out_mp4)], check=True, creationflags=platform_hw.subprocess_creationflags())


def _save_filmstrip(snapshots: list[tuple[str, dict[str, np.ndarray]]], out_png: Path) -> None:
    tw, th = 384, 216
    hdr_h, row_lbl_w = 30, 150
    canvas = Image.new("RGB", (row_lbl_w + len(CAM_NAMES) * (tw + 4) + 4, hdr_h + len(snapshots) * (th + 4) + 4), (20, 22, 26))
    draw = ImageDraw.Draw(canvas)
    font = platform_hw.find_system_font(16)
    for ci, cname in enumerate(CAM_NAMES):
        draw.text((row_lbl_w + 4 + ci * (tw + 4) + 8, 6), cname, fill=(235, 240, 245), font=font)
    for ri, (label, fdict) in enumerate(snapshots):
        y0 = hdr_h + 4 + ri * (th + 4)
        draw.text((8, y0 + th // 2 - 10), label, fill=(255, 220, 140), font=font)
        for ci, cname in enumerate(CAM_NAMES):
            x0 = row_lbl_w + 4 + ci * (tw + 4)
            canvas.paste(Image.fromarray(fdict[cname]).resize((tw, th), Image.Resampling.LANCZOS), (x0, y0))
    canvas.save(out_png)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-only", action="store_true", help="Only verify IK accuracy and exit")
    parser.add_argument("--encoder", default="auto", help="Video encoder (auto, h264_nvenc, h264_vaapi, h264_qsv, h264_amf, h264_mf, libx264)")
    args = parser.parse_args()

    t_all = time.perf_counter()
    print("[1/5] Building P320_Max.usd + baked interior scene ...")
    model = build_combined_model()
    data = mujoco.MjData(model)

    print("[2/5] Planning 2-bay full-wall spraying trajectory ...")
    t_p0 = time.perf_counter()
    plan = plan_p320_spray(model)
    t_plan = time.perf_counter() - t_p0
    n_frames = plan["num_frames"]
    print(
        f"  Planned {n_frames} frames ({plan['duration_sec']:.2f}s @ {FPS}fps) in {t_plan:.2f}s | "
        f"IK pos mean={plan['ik_pos_err_mean_mm']}mm max={plan['ik_pos_err_max_mm']}mm "
        f"rot mean={plan['ik_rot_err_mean_deg']}deg"
    )
    if args.plan_only:
        return

    POC_DIR.mkdir(parents=True, exist_ok=True)
    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)
    (DATASET_DIR / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)

    phases = plan["phases"]
    def _mid(ph: str) -> int:
        idxs = [i for i, p in enumerate(phases) if p == ph]
        return idxs[len(idxs) // 2] if idxs else 0

    snap_indices = {
        _mid("bay1_lower"): "Bay1 Lower\n(spraying)",
        _mid("bay1_upper"): "Bay1 Upper\n(mast lifted)",
        _mid("reposition_crab_move"): "Crab Move\n(steer 90°)",
        _mid("bay2_upper"): "Bay2 Upper\n(shifted +1.25m)",
    }

    fan_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "vis_spray_fan")
    renderer = FastRGBDRenderer(model, height=HEIGHT, width=WIDTH)
    opt = mujoco.MjvOption()
    opt.geomgroup[0] = 1
    opt.geomgroup[1] = 1
    opt.geomgroup[2] = 1
    opt.geomgroup[3] = 0

    rgb_writers = {
        c: FFmpegPipeWriter(DATASET_DIR / "videos" / f"observation.images.{c}" / "chunk-000" / "file-000.mp4", WIDTH, HEIGHT, fps=FPS, is_depth=False, encoder=args.encoder, crf_or_cq=23)
        for c in CAM_NAMES
    }
    dep_writers = {
        c: FFmpegPipeWriter(DATASET_DIR / "videos" / f"observation.images.{c}_depth" / "chunk-000" / "file-000.mp4", WIDTH, HEIGHT, fps=FPS, is_depth=True, encoder="libx264", crf_or_cq=18)
        for c in CAM_NAMES
    }

    print(f"[3/5] Rendering & encoding {n_frames} steps x 6 cams (RGB+D = {n_frames*6} pairs) ...")
    print(f"  RGB: {rgb_writers[CAM_NAMES[0]].encoder_name} | Depth: {dep_writers[CAM_NAMES[0]].encoder_name}")

    qpos_arr = plan["qpos"]
    state_arr = plan["state"]
    tcp_arr = plan["tcp_pose"]
    active_arr = plan["active"]
    snapshots: list[tuple[str, dict[str, np.ndarray]]] = []
    saved_depth = False

    t_r0 = time.perf_counter()
    for fi in tqdm(range(n_frames), desc="Rendering P320_Max", unit="step"):
        data.qpos[:] = qpos_arr[fi]
        if fan_gid >= 0:
            model.geom_rgba[fan_gid, 3] = 0.24 if active_arr[fi] else 0.0
        mujoco.mj_forward(model, data)

        cams = _make_cameras(data, float(state_arr[fi, 0]), float(state_arr[fi, 1]), float(state_arr[fi, 7]), tcp_arr[fi, :3], plan["wall_x"])
        sframes = {} if fi in snap_indices else None
        for cname in CAM_NAMES:
            rgb, depth_m = renderer.render_rgbd(data, camera=cams[cname], scene_option=opt)
            rgb_writers[cname].write(rgb)
            dep_writers[cname].write(depth_to_gray8(depth_m, DEPTH_RANGE_M[0], DEPTH_RANGE_M[1]))
            if sframes is not None:
                sframes[cname] = rgb
            if not saved_depth and fi == list(snap_indices.keys())[0] and cname == "exo_wide":
                d_norm = np.clip(depth_m / 10.0, 0.0, 1.0)
                d_col = cv2.cvtColor(cv2.applyColorMap(((1.0 - d_norm) * 255).astype(np.uint8), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
                Image.fromarray(d_col).save(DEPTH_SAMPLE_PNG)
                saved_depth = True
        if sframes is not None:
            snapshots.append((snap_indices[fi], sframes))

    for cname in CAM_NAMES:
        rgb_writers[cname].close()
        dep_writers[cname].close()
    renderer.close()
    t_render = time.perf_counter() - t_r0

    print("[4/5] Writing LeRobot v3.0 parquet, metadata, filmstrip & 2x3 preview MP4 ...")
    action_arr = np.vstack([state_arr[1:], state_arr[-1:]])
    timestamps = np.arange(n_frames, dtype=np.float32) / FPS
    indices = np.arange(n_frames, dtype=np.int64)
    pq.write_table(pa.table({
        "observation.state": pa.FixedSizeListArray.from_arrays(pa.array(state_arr.ravel(), type=pa.float32()), len(STATE_NAMES)),
        "action": pa.FixedSizeListArray.from_arrays(pa.array(action_arr.ravel(), type=pa.float32()), len(STATE_NAMES)),
        "observation.tcp_pose": pa.FixedSizeListArray.from_arrays(pa.array(tcp_arr.ravel(), type=pa.float32()), 7),
        "timestamp": pa.array(timestamps, type=pa.float32()),
        "frame_index": pa.array(indices, type=pa.int64()),
        "episode_index": pa.array(np.zeros(n_frames, dtype=np.int64), type=pa.int64()),
        "index": pa.array(indices, type=pa.int64()),
        "task_index": pa.array(np.zeros(n_frames, dtype=np.int64), type=pa.int64()),
    }), DATASET_DIR / "data" / "chunk-000" / "file-000.parquet")

    task_text = "Spray two adjacent wall bays continuously using P320_Max robot (lower zone, lift up, upper zone, 4-wheel swerve crab reposition)"
    _build_lerobot_meta(DATASET_DIR, state_arr, action_arr, tcp_arr, n_frames, plan["duration_sec"], task_text)
    _save_filmstrip(snapshots, FILMSTRIP_PNG)
    _build_6cam_preview_mp4(DATASET_DIR, PREVIEW_MP4)

    total_bytes = sum(p.stat().st_size for p in DATASET_DIR.rglob("*") if p.is_file())
    total_video_sec = plan["duration_sec"] * len(CAM_NAMES)
    pairs_per_sec = (n_frames * len(CAM_NAMES)) / t_render
    realtime_x = total_video_sec / t_render

    metrics = {
        "robot": "P320_Max.usd (converted MJCF)",
        "episode_frames": n_frames,
        "episode_sim_sec": plan["duration_sec"],
        "total_rgb_video_sec_6cam": round(total_video_sec, 2),
        "resolution": f"{WIDTH}x{HEIGHT}",
        "fps": FPS,
        "ik_plan_sec": round(t_plan, 2),
        "ik_pos_err_mean_mm": plan["ik_pos_err_mean_mm"],
        "ik_pos_err_max_mm": plan["ik_pos_err_max_mm"],
        "ik_rot_err_mean_deg": plan["ik_rot_err_mean_deg"],
        "render_and_encode_sec": round(t_render, 2),
        "rgbd_cam_pairs_per_sec": round(pairs_per_sec, 2),
        "end_to_end_realtime_x_rgb_video": round(realtime_x, 2),
        "dataset_size_mb": round(total_bytes / (1024 ** 2), 2),
        "preview_6cam_mb": round(PREVIEW_MP4.stat().st_size / (1024 ** 2), 2),
        "projected_2000h_total_gb_with_depth": round((total_bytes / (1024 ** 3)) * (2000.0 * 3600.0 / total_video_sec), 1),
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
    }
    METRICS_JSON.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[5/5] DONE:")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
