#!/usr/bin/env python3
"""Dedicated process planners & layered zero-collision safety gate for the two new
Data Dept robots (NO modifications to frozen `vertical_spray_planner.py`!):

  1. `triple_disc_sanding`    (Robot_01_TripleDisc1, 46 cm 3-disc parallel sander)
     - Flush-parallel contact (~2.2 cm wall gap; NO ±30° spray tilt!)
     - Wrist/motor housing stays upright (`arm_j6 = 0°`); front `SandingDiscRotor` spins continuously (`disc_spin_joint`)
     - Horizontal serpentine passes climbing smoothly from bottom to top, retracting cleanly between bays
     - Real-time 46 cm circular smoothing wall texture update

  2. `dual_blade_putty_spray` (Robot_03_DualBlade1, 74 cm dual-blade + putty sprayer)
     - Per-column authentic 2-stage workflow matching Data Dept animation:
       (a) Spray putty pass at d_n = 18 cm (tool_roll = 0°, mist from putty_nozzle_tcp)
       (b) Retract to d_n = 22 cm and smoothly flip tool_roll 0° -> 180°
       (c) Scrape return pass at d_n = 2.2 cm with subtle trowel pitch (74 cm wide blade)
       (d) Retract to d_n = 22 cm and smoothly flip tool_roll 180° -> 0°
     - Real-time 3-state wall surface (raw gray mortar -> rough sprayed putty -> smooth leveled putty)

Both planners emit exact 11D state/action arrays matching the frozen LeRobot v3.0 schema.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.spatial import ConvexHull, cKDTree

from vertical_spray_planner import (
    FPS,
    WallFrame,
    _build_cam_jitter,
    _lerp,
    _lerp_vec,
    _quat_from_yaw,
    _R_local_pitch_yaw,
    _smoothstep,
    _solve_ik,
    build_production_model,
    make_6_cameras_and_poses,
    probe_side_wall_bounds,
    select_wall_palette,
)


def _Rx_deg(roll_deg: float) -> np.ndarray:
    a = math.radians(roll_deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _R_tool(pitch_deg: float, yaw_deg: float, roll_deg: float = 0.0) -> np.ndarray:
    """Target orientation for Joint_07 spray_tcp site (-X into wall, +Z horizontal, +Y up at roll=0)."""
    return _R_local_pitch_yaw(pitch_deg, yaw_deg) @ _Rx_deg(roll_deg)


def _lift_for_z(z: float, lo: float, hi: float) -> float:
    """Continuous lift tracking matching Data Dept's USD animation so elbow stays forward off mast."""
    return float(np.clip(z - 1.00, lo, hi))


def _generate_sanding_textures(w: int, h: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Dry-puttied off-white wall with trowel ridges & dust blotches -> velvety smooth sanded finish.
    (Deliberately subtle brightness lift +7..+9 so sanding NEVER looks like painting white over gray!)
    """
    rng = np.random.default_rng(seed)
    pal = select_wall_palette(seed)
    base_lum = 186.0 + float(rng.uniform(-2.0, 2.5))
    ro, go, bo = pal["rgb_off"]

    n_lo = cv2.GaussianBlur(rng.normal(0.0, 1.0, (max(4, h // 8), max(4, w // 8))).astype(np.float32), (0, 0), 2.2)
    n_lo = cv2.resize(n_lo, (w, h), interpolation=cv2.INTER_CUBIC)
    n_mid = cv2.GaussianBlur(rng.normal(0.0, 1.0, (max(8, h // 2), max(8, w // 2))).astype(np.float32), (0, 0), 1.4)
    n_mid = cv2.resize(n_mid, (w, h), interpolation=cv2.INTER_LINEAR)
    n_hi = rng.normal(0.0, 1.0, (h, w)).astype(np.float32)

    # Realistic directional trowel lap marks / ridges before sanding
    streak_v = cv2.GaussianBlur(rng.normal(0.0, 1.0, (h, w)).astype(np.float32), (3, 31), 0.8)
    streak_h = cv2.GaussianBlur(rng.normal(0.0, 1.0, (h, w)).astype(np.float32), (27, 3), 0.8)
    lap_marks = 10.5 * streak_v + 6.5 * streak_h

    # Subtle gritty dust speckles & pores on un-sanded dry putty
    rough_lum = base_lum + 8.5 * n_lo + 6.5 * n_mid + 5.0 * n_hi + lap_marks
    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    ao_bot = 1.0 - 0.10 * np.clip((y_norm - 0.80) / 0.20, 0.0, 1.0) ** 1.6
    ao_top = 1.0 - 0.04 * np.clip((0.12 - y_norm) / 0.12, 0.0, 1.0) ** 1.4
    rough_lum = rough_lum * ao_bot * ao_top
    raw = np.clip(
        np.stack([rough_lum + ro * 0.6 + 2.5, rough_lum + go * 0.6 + 1.0, rough_lum + bo * 0.6 - 4.0], axis=-1),
        0, 255,
    ).astype(np.uint8)

    # Sanded finish: nearly the same warm-ivory color (+8 lum lift only), ridges & grit smoothed flat!
    smooth_lum = (base_lum + 8.0 + 1.2 * n_lo + 0.6 * n_hi) * (0.95 + 0.05 * ao_bot)
    sanded = np.clip(
        np.stack([smooth_lum + ro * 0.3 + 0.8, smooth_lum + go * 0.3 + 0.4, smooth_lum + bo * 0.3 - 0.8], axis=-1),
        0, 255,
    ).astype(np.uint8)
    return raw, sanded


def _generate_putty_textures(w: int, h: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Raw gray mortar -> thick rough sprayed putty -> smooth troweled bright putty."""
    rng = np.random.default_rng(seed)
    n_lo = cv2.GaussianBlur(rng.normal(0.0, 1.0, (max(4, h // 8), max(4, w // 8))).astype(np.float32), (0, 0), 2.4)
    n_lo = cv2.resize(n_lo, (w, h), interpolation=cv2.INTER_CUBIC)
    n_mid = cv2.GaussianBlur(rng.normal(0.0, 1.0, (max(8, h // 2), max(8, w // 2))).astype(np.float32), (0, 0), 1.4)
    n_mid = cv2.resize(n_mid, (w, h), interpolation=cv2.INTER_LINEAR)
    n_hi = rng.normal(0.0, 1.0, (h, w)).astype(np.float32)

    y_norm = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    ao_bot = 1.0 - 0.18 * np.clip((y_norm - 0.78) / 0.22, 0.0, 1.0) ** 1.6
    ao_top = 1.0 - 0.07 * np.clip((0.12 - y_norm) / 0.12, 0.0, 1.0) ** 1.4
    base_lum = (118.0 + float(rng.uniform(-4.0, 4.0)) + 9.0 * n_lo + 6.5 * n_mid + 5.2 * n_hi) * ao_bot * ao_top
    raw = np.clip(np.stack([base_lum - 1.0, base_lum, base_lum + 2.5], axis=-1), 0, 255).astype(np.uint8)

    # Sprayed putty: ALREADY bright white with distinct wet orange-peel stipple texture
    spray_lum = (218.0 + 5.0 * n_mid + 5.5 * n_hi) * (0.94 + 0.06 * ao_bot)
    sprayed = np.clip(np.stack([spray_lum + 0.8, spray_lum + 0.6, spray_lum - 0.4], axis=-1), 0, 255).astype(np.uint8)

    # Troweled putty: velvety smooth flat bright white finish (levels stipple without beige->white jump)
    smooth_lum = (225.0 + 1.0 * n_lo + 0.6 * n_hi) * (0.96 + 0.04 * ao_bot)
    scraped = np.clip(np.stack([smooth_lum + 0.5, smooth_lum + 0.4, smooth_lum - 0.2], axis=-1), 0, 255).astype(np.uint8)
    return raw, sprayed, scraped


class DynamicSurfaceWall3D:
    """Real-time dynamic wall surface texture for sanding & putty-spray+scrape processes."""

    def __init__(
        self,
        model: mujoco.MjModel,
        canvas_w: float,
        canvas_h: float,
        sweep_speed: float,
        seed: int,
        process_mode: str,
        tex_name: str = "tex_paint_canvas",
    ) -> None:
        self.model = model
        self.canvas_w = canvas_w
        self.canvas_h = canvas_h
        self.process_mode = process_mode
        self.tid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TEXTURE, tex_name)
        if self.tid < 0:
            raise RuntimeError(f"Texture {tex_name} not found")
        self.adr = int(model.tex_adr[self.tid])
        self.w = int(model.tex_width[self.tid])
        self.h = int(model.tex_height[self.tid])
        self.palette_id = select_wall_palette(seed)["id"]

        px_u = self.w / max(canvas_w, 0.5)
        px_z = self.h / max(canvas_h, 0.5)

        if process_mode == "triple_disc_sanding":
            self.raw, self.finished = _generate_sanding_textures(self.w, self.h, seed)
            self.sprayed = self.finished
            self.current = self.raw.copy()
            # 46 cm circular sanding disc stamp with soft feathered edge for seamless overlap
            self.ru_disc = max(10, int(round(0.23 * px_u)))
            self.rz_disc = max(8, int(round(0.23 * px_z)))
            zz, uu = np.mgrid[-self.rz_disc : self.rz_disc + 1, -self.ru_disc : self.ru_disc + 1].astype(np.float32)
            r2 = (uu / max(self.ru_disc, 1.0)) ** 2 + (zz / max(self.rz_disc, 1.0)) ** 2
            self.stamp_disc = np.clip(1.0 - np.clip((r2 - 0.60) / 0.40, 0.0, 1.0), 0.0, 1.0) ** 1.1
        else:
            self.raw, self.sprayed, self.finished = _generate_putty_textures(self.w, self.h, seed)
            self.current = self.raw.copy()
            # Putty spray fan (74 cm wide matching dual blade; tight 10 cm half-height around true nozzle ray hit)
            self.ru_spray = max(12, int(round(0.37 * px_u)))
            self.rz_spray = max(6, int(round(0.10 * px_z)))
            zz, uu = np.mgrid[-self.rz_spray : self.rz_spray + 1, -self.ru_spray : self.ru_spray + 1].astype(np.float32)
            dist = ((uu / max(self.ru_spray * 0.82, 1.0)) ** 4) + ((zz / max(self.rz_spray * 0.72, 1.0)) ** 2)
            amp = 0.72 * max(0.35, sweep_speed / 0.35)
            self.stamp_spray = np.exp(-1.35 * dist).astype(np.float32) * amp
            # Dual-blade rectangular trowel stamp (74 cm wide with soft vertical feather for floor/ceiling coverage)
            self.ru_blade = max(12, int(round(0.37 * px_u)))
            self.rz_blade = max(6, int(round(0.14 * px_z)))
            zz, uu = np.mgrid[-self.rz_blade : self.rz_blade + 1, -self.ru_blade : self.ru_blade + 1].astype(np.float32)
            eu = np.clip(1.0 - np.clip((np.abs(uu) / max(self.ru_blade, 1.0) - 0.88) / 0.12, 0.0, 1.0), 0.0, 1.0)
            ez = np.clip(1.0 - np.clip((np.abs(zz) / max(self.rz_blade, 1.0) - 0.65) / 0.35, 0.0, 1.0), 0.0, 1.0)
            self.stamp_blade = (eu * ez).astype(np.float32)

        self.spray_thick = np.zeros((self.h, self.w), dtype=np.float32)
        self.scrape_mask = np.zeros((self.h, self.w), dtype=np.float32)
        self.coverage = np.zeros((self.h, self.w), dtype=np.float32)
        self.prev_uz: tuple[float, float] | None = None
        self.dirty = True

    def reset_stroke(self) -> None:
        self.prev_uz = None

    def _blend_region(self, x0: int, x1: int, y0: int, y1: int) -> None:
        raw_r = self.raw[y0:y1, x0:x1].astype(np.float32)
        if self.process_mode == "triple_disc_sanding":
            a = self.coverage[y0:y1, x0:x1][..., None]
            self.current[y0:y1, x0:x1] = np.clip(raw_r * (1.0 - a) + self.finished[y0:y1, x0:x1].astype(np.float32) * a, 0, 255).astype(np.uint8)
        else:
            sp_cov = (1.0 - np.exp(-2.8 * self.spray_thick[y0:y1, x0:x1]))[..., None]
            sc_cov = self.scrape_mask[y0:y1, x0:x1][..., None]
            mid = raw_r * (1.0 - sp_cov) + self.sprayed[y0:y1, x0:x1].astype(np.float32) * sp_cov
            out = mid * (1.0 - sc_cov) + self.finished[y0:y1, x0:x1].astype(np.float32) * sc_cov
            self.current[y0:y1, x0:x1] = np.clip(out, 0, 255).astype(np.uint8)
            self.coverage[y0:y1, x0:x1] = np.maximum(sp_cov[..., 0], sc_cov[..., 0])
        self.dirty = True

    def _apply_one(self, u_m: float, z_m: float, mode: int) -> None:
        u = u_m / self.canvas_w
        v = z_m / self.canvas_h
        if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
            return
        cx = int(round(u * (self.w - 1)))
        cy = int(round((1.0 - v) * (self.h - 1)))

        if self.process_mode == "triple_disc_sanding":
            ru, rz, st = self.ru_disc, self.rz_disc, self.stamp_disc
        elif mode == 1:
            ru, rz, st = self.ru_spray, self.rz_spray, self.stamp_spray
        else:
            ru, rz, st = self.ru_blade, self.rz_blade, self.stamp_blade

        x0, x1 = max(0, cx - ru), min(self.w, cx + ru + 1)
        y0, y1 = max(0, cy - rz), min(self.h, cy + rz + 1)
        if x1 <= x0 or y1 <= y0:
            return
        sx0 = x0 - (cx - ru)
        sx1 = sx0 + (x1 - x0)
        sy0 = y0 - (cy - rz)
        sy1 = sy0 + (y1 - y0)
        patch = st[sy0:sy1, sx0:sx1]

        if self.process_mode == "triple_disc_sanding":
            self.coverage[y0:y1, x0:x1] = np.maximum(self.coverage[y0:y1, x0:x1], patch)
        elif mode == 1:
            self.spray_thick[y0:y1, x0:x1] += patch
        else:
            self.scrape_mask[y0:y1, x0:x1] = np.maximum(self.scrape_mask[y0:y1, x0:x1], patch)
        self._blend_region(x0, x1, y0, y1)

    def apply_action(self, u_m: float, z_m: float, mode: int, intensity: float = 1.0) -> None:
        if mode <= 0:
            self.reset_stroke()
            return
        if self.prev_uz is not None:
            pu, pz = self.prev_uz
            if math.hypot(u_m - pu, z_m - pz) < 0.14:
                n_sub = 3
                for k in range(1, n_sub + 1):
                    f = k / n_sub
                    self._apply_one(pu + (u_m - pu) * f, pz + (z_m - pz) * f, mode)
            else:
                self._apply_one(u_m, z_m, mode)
        else:
            self._apply_one(u_m, z_m, mode)
        self.prev_uz = (u_m, z_m)

    def apply_spray(self, u_m: float, z_m: float, intensity: float = 1.0) -> None:
        self.apply_action(u_m, z_m, mode=1, intensity=intensity)

    def upload_if_dirty(self, mjr_context: mujoco.MjrContext) -> None:
        if not self.dirty:
            return
        self.model.tex_data[self.adr : self.adr + self.w * self.h * 3] = self.current.ravel()
        mujoco.mjr_uploadTexture(self.model, mjr_context, self.tid)
        self.dirty = False


def _plan_sander_attempt(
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
    low_ret_dn = float(profile.get("low_retract_offset", 0.06))
    safe_dn = float(profile.get("safe_retract_offset", 0.14))
    stow_dn = float(profile.get("stow_offset", 0.22))

    def _ret_dn(z: float) -> float:
        return low_ret_dn if z < 0.82 else safe_dn
    lo_s, hi_s = profile["standoff_range"]
    standoff = float(np.clip(rng.uniform(lo_s, hi_s) + standoff_bump, lo_s, hi_s + 0.08))
    yaw_perturb = math.radians(float(rng.uniform(-1.2, 1.2)))
    base_yaw = math.atan2(wall.normal[1], wall.normal[0]) + yaw_perturb
    base_quat = _quat_from_yaw(base_yaw)

    ci = profile.get("corner_insets", {})
    tcp_in_l = float(ci.get("tcp_left", 0.30))
    tcp_in_r = float(ci.get("tcp_right", 0.32))
    base_in_l = float(ci.get("base_left", 0.56))
    base_in_r = float(ci.get("base_right", 0.60))

    bay_width = float(profile["bay_width"])
    lo_step, hi_step = profile["bay_step_range"]
    left_to_right = bool(rng.random() < 0.5)
    lo_c, hi_c = (2, 2) if smoke_mode else profile["cols_per_bay"]
    n_cols = int(rng.integers(lo_c, hi_c + 1))

    side_bounds = probe_side_wall_bounds(model, wall)
    u_tcp_lo = max(0.0, side_bounds["u_wall_left"] + tcp_in_l) if side_bounds["clear_L_m"] < tcp_in_l + 0.10 else 0.0
    u_tcp_hi = min(wall.width_m, side_bounds["u_wall_right"] - tcp_in_r) if side_bounds["clear_R_m"] < tcp_in_r + 0.10 else wall.width_m
    u_base_lo = max(0.30, side_bounds["u_wall_left"] + base_in_l) if side_bounds["clear_L_m"] < base_in_l else 0.30
    u_base_hi = min(wall.width_m - 0.30, side_bounds["u_wall_right"] - base_in_r) if side_bounds["clear_R_m"] < base_in_r else wall.width_m - 0.30
    if u_base_hi < u_base_lo:
        mid = 0.5 * (u_base_lo + u_base_hi)
        u_base_lo = u_base_hi = mid

    if (not smoke_mode) and full_wall:
        target_step = float(rng.uniform(lo_step, hi_step))
        base_span = max(0.01, u_base_hi - u_base_lo)
        n_bays = max(2, int(math.ceil(base_span / target_step)) + 1) if base_span > 0.25 else 1
        bay_step = base_span / max(1, n_bays - 1) if n_bays > 1 else 0.0
        u_cur = u_base_lo if left_to_right else u_base_hi
        step_dir = 1.0 if left_to_right else -1.0
        work_u_center = 0.5 * (u_base_lo + u_base_hi)
    else:
        n_bays = 1 if smoke_mode else int(rng.integers(profile["bays_per_episode"][0], profile["bays_per_episode"][1] + 1))
        bay_step = float(rng.uniform(lo_step, hi_step))
        max_fit = max(1, int(max(0.0, u_base_hi - u_base_lo) // bay_step) + 1)
        n_bays = min(n_bays, max_fit)
        u_cur = u_base_lo if left_to_right else u_base_hi
        step_dir = 1.0 if left_to_right else -1.0
        work_u_center = u_cur + 0.5 * step_dir * (n_bays - 1) * bay_step

    lo_v, hi_v = profile["sweep_speed_range"]
    sweep_speed = 0.34 if smoke_mode else float(rng.uniform(lo_v, hi_v))
    step_time = 0.60 if smoke_mode else float(rng.uniform(*profile["step_time_range"]))
    t_scale = 0.85 if smoke_mode else float(np.clip(rng.uniform(0.92, 1.15), 0.85, 1.35))

    ph1, ph2 = rng.uniform(0.0, 2.0 * math.pi, size=2)
    amp_u = 0.009
    lower_lift, upper_lift = float(profile["lift_bounds"][0]), float(profile["lift_bounds"][1])
    z_lo = float(profile.get("z_lower_range", [0.30, 1.62])[0])
    z_hi = float(profile.get("z_upper_range", [1.56, 2.90])[1])
    stow_z = 1.06

    def _sander_lift(z: float) -> float:
        return float(np.clip((z - 1.00) * 0.635, lower_lift, upper_lift))

    R_w2w = wall.R_wall_to_world
    data = mujoco.MjData(model)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "spray_tcp")
    fb_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint")])
    lift_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "lift_joint")])
    disc_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "disc_spin_joint")
    disc_qadr = int(model.jnt_qposadr[disc_jid]) if disc_jid >= 0 else -1
    disc_angle = 0.0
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

    q_seed = np.zeros(6, dtype=np.float64)
    qpos_list, clean_state_list, tcp_list, dir_list, npos_list, hit_list, phase_list, active_list, mode_list = [], [], [], [], [], [], [], [], []
    ik_errs, rot_errs = [], []
    t_acc = 0.0

    def _ik_at(u_base: float, lv: float, d_n: float, u_tcp: float, z_tcp: float, roll_deg: float, seed_q: np.ndarray):
        mujoco.mj_resetData(model, data)
        bp = wall.to_world(standoff, u_base, 0.0)
        data.qpos[fb_qadr : fb_qadr + 3] = bp
        data.qpos[fb_qadr + 3 : fb_qadr + 7] = base_quat
        data.qpos[lift_qadr] = lv
        tgt = wall.to_world(d_n, u_tcp, z_tcp)
        tgt_R = R_w2w @ _R_tool(0.0, 0.0, roll_deg)
        return _solve_ik(model, data, site_id, arm_qadr, arm_dadr, arm_ranges_np, tgt, tgt_R, seed_q, max_iters=60)

    def _rec(u_base: float, steer: float, drive: float, lv: float, arm_q: np.ndarray, mode: int, ph: str, pe: float = 0.0, re: float = 0.0):
        nonlocal disc_angle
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
        act = mode > 0
        if act and disc_qadr >= 0:
            disc_angle += 24.0 / FPS
        if disc_qadr >= 0:
            data.qpos[disc_qadr] = disc_angle
        mujoco.mj_forward(model, data)
        tp = data.site_xpos[site_id].copy()
        tq = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(tq, data.site_xmat[site_id])
        ndir = -data.site_xmat[site_id].reshape(3, 3)[:, 0].copy()
        hu = float(np.dot(tp - wall.origin, wall.tangent))
        hz = float(tp[2])
        st = np.array([bp[0], bp[1], bp[2], lv, arm_q[0], arm_q[1], arm_q[2], arm_q[3], arm_q[4], arm_q[5], float(act)], dtype=np.float32)
        qpos_list.append(data.qpos.copy())
        clean_state_list.append(st)
        tcp_list.append(np.concatenate([tp, tq]).astype(np.float32))
        npos_list.append(tp.astype(np.float32))
        dir_list.append(ndir.astype(np.float32))
        hit_list.append([hu, hz, tcp_off])
        phase_list.append(ph)
        active_list.append(act)
        mode_list.append(mode)
        if act:
            ik_errs.append(pe)
            rot_errs.append(re)

    def _move_cart(u_base: float, steer: float, drive: float, a: tuple, b: tuple, n_steps: int, ph: str, seed_q: np.ndarray) -> np.ndarray:
        qc = seed_q.copy()
        n_steps = max(4, n_steps)
        for k in range(1, n_steps + 1):
            s = _smoothstep(k / n_steps)
            dn = _lerp(a[0], b[0], s)
            uu = _lerp(a[1], b[1], s)
            zz = _lerp(a[2], b[2], s)
            rl = _lerp(a[3], b[3], s)
            lv = _sander_lift(zz)
            qc, pe, re = _ik_at(u_base, lv, dn, uu, zz, rl, qc)
            _rec(u_base, steer, drive, lv, qc, 0, ph, pe, re)
        return qc.copy()

    def _run_sanding_bay(u_base: float, steer: float, drive: float, start_left: bool, cur_arm: np.ndarray, bl: str) -> tuple[np.ndarray, tuple]:
        """Horizontal serpentine passes climbing smoothly from z_lo to z_hi (wrist upright, rotor spinning)."""
        nonlocal t_acc
        u_lo = max(u_tcp_lo, u_base - 0.5 * bay_width)
        u_hi = min(u_tcp_hi, u_base + 0.5 * bay_width)
        if u_hi < u_lo:
            u_lo = u_hi = 0.5 * (u_lo + u_hi)
        n_rows = 4 if smoke_mode else 10
        zs = np.linspace(z_lo, z_hi, n_rows)
        u_start0 = float(u_lo if start_left else u_hi)
        cur_arm = _move_cart(
            u_base, steer, drive,
            (low_ret_dn, u_start0, 0.45, 0.0),
            (tcp_off, u_start0, z_lo, 0.0),
            int(round(1.0 * t_scale * FPS)),
            f"{bl}_approach",
            cur_arm,
        )
        prev_z = float(zs[0])
        u_end = u_start0
        for ri, z_row in enumerate(zs):
            zz = float(z_row)
            go_right = (ri % 2 == 0) if start_left else (ri % 2 == 1)
            u_a, u_b = (float(u_lo), float(u_hi)) if go_right else (float(u_hi), float(u_lo))
            ph_tag = f"{bl}_{'lower' if zz < 1.58 else 'upper'}"
            if ri > 0:
                dz = abs(zz - prev_z)
                n_up = max(16, int(round((dz / max(sweep_speed * 0.9, 0.06)) * FPS)))
                for k in range(1, n_up + 1):
                    t_acc += 1.0 / FPS
                    zk = _lerp(prev_z, zz, _smoothstep(k / n_up))
                    lv = _sander_lift(zk)
                    cur_arm, pe, re = _ik_at(u_base, lv, tcp_off, u_a, zk, 0.0, cur_arm)
                    _rec(u_base, steer, drive, lv, cur_arm, 1, f"{bl}_step_up", pe, re)
            dist = abs(u_b - u_a)
            nw = max(24, int(round((max(dist, 0.20) / sweep_speed) * FPS)))
            vs = 1.0 + 0.05 * np.sin(np.linspace(0.0, math.pi, nw) * 2.0 + ph1 + ri)
            s_arr = np.cumsum(vs)
            s_arr /= s_arr[-1]
            lv = _sander_lift(zz)
            for s in s_arr:
                t_acc += 1.0 / FPS
                uf = float(np.clip(_lerp(u_a, u_b, float(s)), u_tcp_lo, u_tcp_hi))
                cur_arm, pe, re = _ik_at(u_base, lv, tcp_off, uf, zz, 0.0, cur_arm)
                _rec(u_base, steer, drive, lv, cur_arm, 1, ph_tag, pe, re)
            prev_z = zz
            u_end = u_b
        p_end = (tcp_off, u_end, z_hi, 0.0)
        p_ret = (_ret_dn(z_hi), u_end, z_hi, 0.0)
        cur_arm = _move_cart(u_base, steer, drive, p_end, p_ret, int(round(0.8 * t_scale * FPS)), f"{bl}_retract", cur_arm)
        return cur_arm, p_ret

    def _unfold_to_bay(u_base: float, steer: float, drive: float, u_target: float, cur_arm: np.ndarray, ph: str) -> np.ndarray:
        """Go forward over the z=0.729m front deck first, then drop straight down to z=0.45m in front of deck."""
        p_st = (stow_dn, u_base, stow_z, 0.0)
        p_over = (low_ret_dn, u_target, 0.88, 0.0)
        p_dn = (low_ret_dn, u_target, 0.45, 0.0)
        cur_arm = _move_cart(u_base, steer, drive, p_st, p_over, int(round(1.8 * t_scale * FPS)), ph, cur_arm)
        cur_arm = _move_cart(u_base, steer, drive, p_over, p_dn, int(round(1.4 * t_scale * FPS)), ph, cur_arm)
        return cur_arm

    def _stow_from_bay(u_base: float, steer: float, drive: float, p_bay_ret: tuple, cur_arm: np.ndarray, ph: str) -> np.ndarray:
        """If low, rise straight up in front of deck first before pulling back to stow_dn."""
        p_st = (stow_dn, u_base, stow_z, 0.0)
        if p_bay_ret[2] < 0.88:
            p_up = (low_ret_dn, p_bay_ret[1], 0.90, 0.0)
            cur_arm = _move_cart(u_base, steer, drive, p_bay_ret, p_up, int(round(1.6 * t_scale * FPS)), ph, cur_arm)
            cur_arm = _move_cart(u_base, steer, drive, p_up, p_st, int(round(2.8 * t_scale * FPS)), ph, cur_arm)
        else:
            cur_arm = _move_cart(u_base, steer, drive, p_bay_ret, p_st, int(round(4.4 * t_scale * FPS)), ph, cur_arm)
        return cur_arm

    cur_steer, cur_drive = 0.0, 0.0
    stow_lift = _sander_lift(stow_z)
    u0 = max(u_tcp_lo, u_cur - 0.5 * bay_width) if left_to_right else min(u_tcp_hi, u_cur + 0.5 * bay_width)
    p_stow0 = (stow_dn, u_cur, stow_z, 0.0)
    q_stow, _, _ = _ik_at(u_cur, stow_lift, p_stow0[0], p_stow0[1], p_stow0[2], 0.0, q_seed)
    cur_arm = q_stow.copy()
    cur_arm = _unfold_to_bay(u_cur, 0.0, 0.0, u0, cur_arm, "unfold")

    for bi in range(n_bays):
        bl = f"bay{bi + 1}"
        bay_left = left_to_right if (bi % 2 == 0) else (not left_to_right)
        cur_arm, p_bay_ret = _run_sanding_bay(u_cur, cur_steer, cur_drive, bay_left, cur_arm, bl)

        if bi < n_bays - 1:
            cur_arm = _stow_from_bay(u_cur, 0.0, cur_drive, p_bay_ret, cur_arm, "reposition_lower")
            cur_lift = stow_lift

            n_st = int(round(1.6 * t_scale * FPS))
            for k in range(1, n_st + 1):
                _rec(u_cur, _lerp(0.0, math.pi / 2.0, _smoothstep(k / n_st)), cur_drive, cur_lift, cur_arm, 0, "reposition_steer_90")
            cur_steer = math.pi / 2.0

            n_mv = int(round(4.4 * t_scale * FPS))
            u0_m, u1_m, d0 = u_cur, u_cur + step_dir * bay_step, cur_drive
            for k in range(1, n_mv + 1):
                uk = _lerp(u0_m, u1_m, _smoothstep(k / n_mv))
                dk = d0 + abs(uk - u0_m) / wheel_r
                _rec(uk, cur_steer, dk, cur_lift, cur_arm, 0, "reposition_crab_move")
            u_cur, cur_drive = u1_m, d0 + bay_step / wheel_r

            for k in range(1, n_st + 1):
                _rec(u_cur, _lerp(math.pi / 2.0, 0.0, _smoothstep(k / n_st)), cur_drive, cur_lift, cur_arm, 0, "reposition_steer_0")
            cur_steer = 0.0

            next_left = left_to_right if ((bi + 1) % 2 == 0) else (not left_to_right)
            u_nx = max(u_tcp_lo, u_cur - 0.5 * bay_width) if next_left else min(u_tcp_hi, u_cur + 0.5 * bay_width)
            cur_arm = _unfold_to_bay(u_cur, 0.0, cur_drive, u_nx, cur_arm, f"bay{bi + 2}_unfold")
        else:
            cur_arm = _stow_from_bay(u_cur, 0.0, cur_drive, p_bay_ret, cur_arm, "finish_stow")

    clean_states = np.stack(clean_state_list, axis=0)
    actions = np.vstack([clean_states[1:], clean_states[-1:]])
    obs_states = clean_states.copy()
    obs_states[:, 4:10] += rng.normal(0.0, 0.0005, size=(len(obs_states), 6)).astype(np.float32)
    return {
        "qpos": np.stack(qpos_list, axis=0),
        "obs_state": obs_states,
        "action": actions,
        "tcp_pose": np.stack(tcp_list, axis=0),
        "nozzle_pos": np.stack(npos_list, axis=0),
        "nozzle_dir": np.stack(dir_list, axis=0),
        "hit_uzr": np.asarray(hit_list, dtype=np.float32),
        "phases": phase_list,
        "active": active_list,
        "active_mode": mode_list,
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
        "state_sha256": hashlib.sha256(obs_states.tobytes()).hexdigest(),
        "seed": seed,
        "palette_id": select_wall_palette(seed)["id"],
        "station_id": wall.station_id,
    }


def _plan_putty_attempt(
    model: mujoco.MjModel,
    profile: dict,
    wall: WallFrame,
    seed: int,
    smoke_mode: bool = False,
    standoff_bump: float = 0.0,
    full_wall: bool = True,
) -> dict:
    rng = np.random.default_rng(seed)
    blade_dn = float(profile["tcp_wall_offset"])
    spray_dn = float(profile.get("spray_wall_offset", 0.18))
    safe_dn = float(profile.get("safe_retract_offset", 0.22))
    stow_dn = float(profile.get("stow_offset", 0.26))
    lo_s, hi_s = profile["standoff_range"]
    standoff = float(np.clip(rng.uniform(lo_s, hi_s) + standoff_bump, lo_s, hi_s + 0.08))
    yaw_perturb = math.radians(float(rng.uniform(-1.0, 1.0)))
    base_yaw = math.atan2(wall.normal[1], wall.normal[0]) + yaw_perturb
    base_quat = _quat_from_yaw(base_yaw)

    ci = profile.get("corner_insets", {})
    tcp_in_l = float(ci.get("tcp_left", 0.43))
    tcp_in_r = float(ci.get("tcp_right", 0.43))
    base_in_l = float(ci.get("base_left", 0.60))
    base_in_r = float(ci.get("base_right", 0.62))

    bay_width = float(profile["bay_width"])
    lo_step, hi_step = profile["bay_step_range"]
    left_to_right = bool(rng.random() < 0.5)
    lo_c, hi_c = (1, 1) if smoke_mode else profile["cols_per_bay"]
    n_cols = int(rng.integers(lo_c, hi_c + 1))

    side_bounds = probe_side_wall_bounds(model, wall)
    u_tcp_lo = max(0.0, side_bounds["u_wall_left"] + tcp_in_l) if side_bounds["clear_L_m"] < tcp_in_l + 0.10 else 0.0
    u_tcp_hi = min(wall.width_m, side_bounds["u_wall_right"] - tcp_in_r) if side_bounds["clear_R_m"] < tcp_in_r + 0.10 else wall.width_m
    u_base_lo = max(0.32, side_bounds["u_wall_left"] + base_in_l) if side_bounds["clear_L_m"] < base_in_l else 0.32
    u_base_hi = min(wall.width_m - 0.32, side_bounds["u_wall_right"] - base_in_r) if side_bounds["clear_R_m"] < base_in_r else wall.width_m - 0.32
    if u_base_hi < u_base_lo:
        mid = 0.5 * (u_base_lo + u_base_hi)
        u_base_lo = u_base_hi = mid

    if (not smoke_mode) and full_wall:
        target_step = float(rng.uniform(lo_step, hi_step))
        base_span = max(0.01, u_base_hi - u_base_lo)
        n_bays = max(2, int(math.ceil(base_span / target_step)) + 1) if base_span > 0.25 else 1
        bay_step = base_span / max(1, n_bays - 1) if n_bays > 1 else 0.0
        u_cur = u_base_lo if left_to_right else u_base_hi
        step_dir = 1.0 if left_to_right else -1.0
        work_u_center = 0.5 * (u_base_lo + u_base_hi)
    else:
        n_bays = 1 if smoke_mode else int(rng.integers(profile["bays_per_episode"][0], profile["bays_per_episode"][1] + 1))
        bay_step = float(rng.uniform(lo_step, hi_step))
        max_fit = max(1, int(max(0.0, u_base_hi - u_base_lo) // bay_step) + 1)
        n_bays = min(n_bays, max_fit)
        u_cur = u_base_lo if left_to_right else u_base_hi
        step_dir = 1.0 if left_to_right else -1.0
        work_u_center = u_cur + 0.5 * step_dir * (n_bays - 1) * bay_step

    lo_v, hi_v = profile["sweep_speed_range"]
    sweep_speed = 0.34 if smoke_mode else float(rng.uniform(lo_v, hi_v))
    step_time = 0.60 if smoke_mode else float(rng.uniform(*profile["step_time_range"]))
    t_scale = 0.85 if smoke_mode else float(np.clip(rng.uniform(0.92, 1.15), 0.85, 1.35))

    lower_lift, upper_lift = float(profile["lift_bounds"][0]), float(profile["lift_bounds"][1])
    z_lo = float(profile.get("z_lower_range", [0.30, 1.62])[0])
    z_down_hi = float(profile.get("z_upper_range", [1.56, 2.96])[1])
    z_up_hi = min(z_down_hi, 2.92)
    z_flip_hi = 2.65
    stow_z = 1.06
    z_flip_lo = stow_z
    low_ret_dn = 0.08

    def _putty_lift(z: float) -> float:
        return float(np.clip((z - 1.00) * 0.625, lower_lift, upper_lift))

    R_w2w = wall.R_wall_to_world
    data = mujoco.MjData(model)
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "spray_tcp")
    noz_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "putty_nozzle_tcp")
    fb_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint")])
    lift_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "lift_joint")])
    disc_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "disc_spin_joint")
    disc_qadr = int(model.jnt_qposadr[disc_jid]) if disc_jid >= 0 else -1
    disc_angle = 0.0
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

    q_seed = np.zeros(6, dtype=np.float64)
    qpos_list, clean_state_list, tcp_list, dir_list, npos_list, hit_list, phase_list, active_list, mode_list = [], [], [], [], [], [], [], [], []
    ik_errs, rot_errs = [], []

    def _ik_at(u_base: float, lv: float, d_n: float, u_tcp: float, z_tcp: float, pitch_deg: float, roll_deg: float, seed_q: np.ndarray):
        mujoco.mj_resetData(model, data)
        bp = wall.to_world(standoff, u_base, 0.0)
        data.qpos[fb_qadr : fb_qadr + 3] = bp
        data.qpos[fb_qadr + 3 : fb_qadr + 7] = base_quat
        data.qpos[lift_qadr] = lv
        tgt = wall.to_world(d_n, u_tcp, z_tcp)
        tgt_R = R_w2w @ _R_tool(pitch_deg, 0.0, roll_deg)
        return _solve_ik(model, data, site_id, arm_qadr, arm_dadr, arm_ranges_np, tgt, tgt_R, seed_q, max_iters=60)

    def _rec(u_base: float, steer: float, drive: float, lv: float, arm_q: np.ndarray, mode: int, ph: str, pe: float = 0.0, re: float = 0.0):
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
        np_pos = data.site_xpos[noz_id].copy() if noz_id >= 0 else tp.copy()
        if mode == 1 and noz_id >= 0:
            denom = max(float(-np.dot(ndir, wall.normal)), 0.25)
            dn_noz = float(np.dot(np_pos - wall.origin, wall.normal))
            reach = max(0.08, dn_noz / denom)
            hp = np_pos + reach * ndir
            hu = float(np.dot(hp - wall.origin, wall.tangent))
            hz = float(hp[2])
        else:
            reach = blade_dn
            hu = float(np.dot(tp - wall.origin, wall.tangent))
            hz = float(tp[2])
        act = mode > 0
        st = np.array([bp[0], bp[1], bp[2], lv, arm_q[0], arm_q[1], arm_q[2], arm_q[3], arm_q[4], arm_q[5], float(act)], dtype=np.float32)
        qpos_list.append(data.qpos.copy())
        clean_state_list.append(st)
        tcp_list.append(np.concatenate([tp, tq]).astype(np.float32))
        npos_list.append(np_pos.astype(np.float32))
        dir_list.append(ndir.astype(np.float32))
        hit_list.append([hu, hz, reach])
        phase_list.append(ph)
        active_list.append(act)
        mode_list.append(mode)
        if act:
            ik_errs.append(pe)
            rot_errs.append(re)

    def _move_cart(u_base: float, steer: float, drive: float, a: tuple, b: tuple, n_steps: int, ph: str, seed_q: np.ndarray) -> np.ndarray:
        qc = seed_q.copy()
        n_steps = max(4, n_steps)
        for k in range(1, n_steps + 1):
            s = _smoothstep(k / n_steps)
            dn = _lerp(a[0], b[0], s)
            uu = _lerp(a[1], b[1], s)
            zz = _lerp(a[2], b[2], s)
            pd = _lerp(a[3], b[3], s)
            rl = _lerp(a[4], b[4], s)
            lv = _putty_lift(zz)
            qc, pe, re = _ik_at(u_base, lv, dn, uu, zz, pd, rl, qc)
            _rec(u_base, steer, drive, lv, qc, 0, ph, pe, re)
        return qc.copy()

    def _run_putty_bay(u_base: float, steer: float, drive: float, start_left: bool, cur_arm: np.ndarray, bl: str) -> tuple[np.ndarray, tuple]:
        u_lo = max(u_tcp_lo, u_base - 0.5 * bay_width)
        u_hi = min(u_tcp_hi, u_base + 0.5 * bay_width)
        if u_hi < u_lo:
            u_lo = u_hi = 0.5 * (u_lo + u_hi)
        us = np.linspace(u_lo, u_hi, n_cols) if start_left else np.linspace(u_hi, u_lo, n_cols)
        lv_flip_hi = _putty_lift(z_flip_hi)
        lv_flip_lo = _putty_lift(z_flip_lo)
        n_flip = max(24, int(round(1.5 * t_scale * FPS)))
        last_pose = (safe_dn, float(us[0]), z_flip_lo, 0.0, 0.0)
        for ci, u_col in enumerate(us):
            uu = float(u_col)
            if ci > 0:
                cur_arm = _move_cart(u_base, steer, drive, last_pose, (safe_dn, uu, z_flip_lo, 0.0, 0.0), int(round(step_time * FPS)), f"{bl}_shift", cur_arm)

            # 1. Flip 0° -> -180° HIGH above the front deck at z_flip_lo=1.06m so cyan nozzle is ABOVE and dual blade is BELOW.
            #    CRITICAL: always use roll=-180° (NOT +180°) because Joint_06's y=-0.051m offset shifts required arm_j6 by +4.7°
            #    at steep -62° pitch; +180° clips the +180° limit (rot=4.68°), while -180° moves inward to -175.3° (rot=0.012°).
            roll_flip_deg = -180.0
            q_f0 = cur_arm.copy()
            q_f_seed = q_f0.copy()
            q_f_seed[5] = -math.pi
            q_f1, _, _ = _ik_at(u_base, lv_flip_lo, safe_dn, uu, z_flip_lo, 0.0, roll_flip_deg, q_f_seed)
            for k in range(1, n_flip + 1):
                s = _smoothstep(k / n_flip)
                cur_arm = _lerp_vec(q_f0, q_f1, s)
                _rec(u_base, steer, drive, lv_flip_lo, cur_arm, 0, f"{bl}_flip_180")

            # 2. Forward over the z=0.729m deck at low_ret_dn=0.08, pitch down into real-machine baseboard start pose
            #    (d_n=0.26, z_tcp=0.14, pitch=-62°, roll=-180°): nozzle aims down into wall-floor corner (hit_z≈0.042m)
            z_flush_lo = 0.38
            p_flip_lo = (safe_dn, uu, z_flip_lo, 0.0, roll_flip_deg)
            p_over_deck = (low_ret_dn, uu, 0.92, 0.0, roll_flip_deg)
            p_low_pre = (0.14, uu, 0.46, -25.0, roll_flip_deg)
            p_bot_start = (0.26, uu, 0.14, -62.0, roll_flip_deg)
            cur_arm = _move_cart(u_base, steer, drive, p_flip_lo, p_over_deck, int(round(1.2 * t_scale * FPS)), f"{bl}_over_deck", cur_arm)
            cur_arm = _move_cart(u_base, steer, drive, p_over_deck, p_low_pre, int(round(1.2 * t_scale * FPS)), f"{bl}_spray_down", cur_arm)
            cur_arm = _move_cart(u_base, steer, drive, p_low_pre, p_bot_start, int(round(1.0 * t_scale * FPS)), f"{bl}_spray_in", cur_arm)

            # 3a. Bottom-corner downward spray & smooth pitch-up into flush wall contact (mode=1, roll=-180°)
            nw_bot = max(48, int(round((0.52 / sweep_speed) * FPS)))
            for k in range(nw_bot):
                f = k / max(1, nw_bot - 1)
                dn_k = _lerp(0.26, blade_dn, f)
                zz = _lerp(0.14, z_flush_lo, f)
                pd = _lerp(-62.0, 0.0, f)
                lv = _putty_lift(zz)
                cur_arm, pe, re = _ik_at(u_base, lv, dn_k, uu, zz, pd, roll_flip_deg, cur_arm)
                _rec(u_base, steer, drive, lv, cur_arm, 1, f"{bl}_lower_spray", pe, re)

            # 3b. Upward flush spray + pre-scrape pass (blade flush at d_n=0.022m, nozzle ABOVE, roll=-180°)
            nw = max(24, int(round((abs(z_up_hi - z_flush_lo) / sweep_speed) * FPS)))
            for k in range(1, nw):
                s = k / max(1, nw - 1)
                zz = _lerp(z_flush_lo, z_up_hi, s)
                lv = _putty_lift(zz)
                ph_tag = f"{bl}_{'lower' if zz < 1.58 else 'upper'}_spray"
                cur_arm, pe, re = _ik_at(u_base, lv, blade_dn, uu, zz, 0.0, roll_flip_deg, cur_arm)
                _rec(u_base, steer, drive, lv, cur_arm, 1, ph_tag, pe, re)

            # 4. Retract to safe ceiling-clear height (z_flip_hi=2.65 -> blade tip max 3.02m < 3.16m) and flip -180° -> 0°
            p_up1 = (blade_dn, uu, z_up_hi, 0.0, roll_flip_deg)
            p_ret_hi = (safe_dn, uu, z_flip_hi, 0.0, roll_flip_deg)
            cur_arm = _move_cart(u_base, steer, drive, p_up1, p_ret_hi, int(round(1.1 * t_scale * FPS)), f"{bl}_retract", cur_arm)
            q_b0 = cur_arm.copy()
            q_b_seed = q_b0.copy()
            q_b_seed[5] = 0.0
            q_b1, _, _ = _ik_at(u_base, lv_flip_hi, safe_dn, uu, z_flip_hi, 0.0, 0.0, q_b_seed)
            for k in range(1, n_flip + 1):
                s = _smoothstep(k / n_flip)
                cur_arm = _lerp_vec(q_b0, q_b1, s)
                _rec(u_base, steer, drive, lv_flip_hi, cur_arm, 0, f"{bl}_flip_0")

            # 5. Rise to z_down_hi=2.96 & press flush (dual blade ABOVE, cyan nozzle BELOW, roll=0°)
            p_flip_hi = (safe_dn, uu, z_flip_hi, 0.0, 0.0)
            p_safe_sc_hi = (safe_dn, uu, z_down_hi, 0.0, 0.0)
            p_bl_hi = (blade_dn, uu, z_down_hi, 0.0, 0.0)
            cur_arm = _move_cart(u_base, steer, drive, p_flip_hi, p_safe_sc_hi, int(round(0.8 * t_scale * FPS)), f"{bl}_scrape_up", cur_arm)
            cur_arm = _move_cart(u_base, steer, drive, p_safe_sc_hi, p_bl_hi, int(round(0.8 * t_scale * FPS)), f"{bl}_scrape_in", cur_arm)

            # 6. Downward finish-scrape pass (z_down_hi=2.96 -> z_lo=0.30, blade flush, roll=0°)
            nw_sc = max(24, int(round((abs(z_down_hi - z_lo) / sweep_speed) * FPS)))
            for k in range(nw_sc):
                s = k / max(1, nw_sc - 1)
                zz = _lerp(z_down_hi, z_lo, s)
                lv = _putty_lift(zz)
                ph_tag = f"{bl}_{'upper' if zz >= 1.58 else 'lower'}_scrape"
                cur_arm, pe, re = _ik_at(u_base, lv, blade_dn, uu, zz, 0.0, 0.0, cur_arm)
                _rec(u_base, steer, drive, lv, cur_arm, 2, ph_tag, pe, re)

            # 7. Retract at bottom to low_ret_dn=0.08 in front of deck (already roll=0° for clean stow/crab-move)
            p_bl_lo = (blade_dn, uu, z_lo, 0.0, 0.0)
            p_ret_lo = (low_ret_dn, uu, 0.46, 0.0, 0.0)
            cur_arm = _move_cart(u_base, steer, drive, p_bl_lo, p_ret_lo, int(round(0.9 * t_scale * FPS)), f"{bl}_retract", cur_arm)
            last_pose = p_ret_lo
        return cur_arm, last_pose

    def _unfold_to_bay(u_base: float, steer: float, drive: float, u_target: float, cur_arm: np.ndarray, ph: str) -> np.ndarray:
        p_st = (stow_dn, u_base, stow_z, 0.0, 0.0)
        p_hi = (safe_dn, u_target, z_flip_lo, 0.0, 0.0)
        cur_arm = _move_cart(u_base, steer, drive, p_st, p_hi, int(round(1.6 * t_scale * FPS)), ph, cur_arm)
        return cur_arm

    def _stow_from_bay(u_base: float, steer: float, drive: float, p_bay_ret: tuple, cur_arm: np.ndarray, ph: str) -> np.ndarray:
        p_st = (stow_dn, u_base, stow_z, 0.0, 0.0)
        if p_bay_ret[2] < 0.88:
            p_up = (low_ret_dn, p_bay_ret[1], 0.92, 0.0, 0.0)
            cur_arm = _move_cart(u_base, steer, drive, p_bay_ret, p_up, int(round(1.6 * t_scale * FPS)), ph, cur_arm)
            cur_arm = _move_cart(u_base, steer, drive, p_up, p_st, int(round(2.4 * t_scale * FPS)), ph, cur_arm)
        else:
            cur_arm = _move_cart(u_base, steer, drive, p_bay_ret, p_st, int(round(4.4 * t_scale * FPS)), ph, cur_arm)
        return cur_arm

    cur_steer, cur_drive = 0.0, 0.0
    stow_lift = _putty_lift(stow_z)
    u0 = max(u_tcp_lo, u_cur - 0.5 * bay_width) if left_to_right else min(u_tcp_hi, u_cur + 0.5 * bay_width)
    p_stow0 = (stow_dn, u_cur, stow_z, 0.0, 0.0)
    q_stow, _, _ = _ik_at(u_cur, stow_lift, p_stow0[0], p_stow0[1], p_stow0[2], 0.0, 0.0, q_seed)
    cur_arm = q_stow.copy()
    cur_arm = _unfold_to_bay(u_cur, 0.0, 0.0, u0, cur_arm, "unfold")

    for bi in range(n_bays):
        bl = f"bay{bi + 1}"
        bay_left = left_to_right if (bi % 2 == 0) else (not left_to_right)
        cur_arm, p_bay_ret = _run_putty_bay(u_cur, cur_steer, cur_drive, bay_left, cur_arm, bl)

        if bi < n_bays - 1:
            cur_arm = _stow_from_bay(u_cur, 0.0, cur_drive, p_bay_ret, cur_arm, "reposition_lower")
            cur_lift = stow_lift

            n_st = int(round(1.6 * t_scale * FPS))
            for k in range(1, n_st + 1):
                _rec(u_cur, _lerp(0.0, math.pi / 2.0, _smoothstep(k / n_st)), cur_drive, cur_lift, cur_arm, 0, "reposition_steer_90")
            cur_steer = math.pi / 2.0

            n_mv = int(round(4.4 * t_scale * FPS))
            u0_m, u1_m, d0 = u_cur, u_cur + step_dir * bay_step, cur_drive
            for k in range(1, n_mv + 1):
                uk = _lerp(u0_m, u1_m, _smoothstep(k / n_mv))
                dk = d0 + abs(uk - u0_m) / wheel_r
                _rec(uk, cur_steer, dk, cur_lift, cur_arm, 0, "reposition_crab_move")
            u_cur, cur_drive = u1_m, d0 + bay_step / wheel_r

            for k in range(1, n_st + 1):
                _rec(u_cur, _lerp(math.pi / 2.0, 0.0, _smoothstep(k / n_st)), cur_drive, cur_lift, cur_arm, 0, "reposition_steer_0")
            cur_steer = 0.0

            next_left = left_to_right if ((bi + 1) % 2 == 0) else (not left_to_right)
            u_nx = max(u_tcp_lo, u_cur - 0.5 * bay_width) if next_left else min(u_tcp_hi, u_cur + 0.5 * bay_width)
            cur_arm = _unfold_to_bay(u_cur, 0.0, cur_drive, u_nx, cur_arm, f"bay{bi + 2}_unfold")
        else:
            cur_arm = _stow_from_bay(u_cur, 0.0, cur_drive, p_bay_ret, cur_arm, "finish_stow")

    clean_states = np.stack(clean_state_list, axis=0)
    actions = np.vstack([clean_states[1:], clean_states[-1:]])
    obs_states = clean_states.copy()
    obs_states[:, 4:10] += rng.normal(0.0, 0.0005, size=(len(obs_states), 6)).astype(np.float32)
    return {
        "qpos": np.stack(qpos_list, axis=0),
        "obs_state": obs_states,
        "action": actions,
        "tcp_pose": np.stack(tcp_list, axis=0),
        "nozzle_pos": np.stack(npos_list, axis=0),
        "nozzle_dir": np.stack(dir_list, axis=0),
        "hit_uzr": np.asarray(hit_list, dtype=np.float32),
        "phases": phase_list,
        "active": active_list,
        "active_mode": mode_list,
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
        "state_sha256": hashlib.sha256(obs_states.tobytes()).hexdigest(),
        "seed": seed,
        "palette_id": select_wall_palette(seed)["id"],
        "station_id": wall.station_id,
    }


def audit_process_safety(
    model: mujoco.MjModel,
    plan: dict,
    wall: WallFrame,
    profile: dict,
    step: int = 6,
) -> dict:
    """Layered exact ConvexHull safety gate tailored for contact wall-working tools."""
    saf = profile["safety"]
    data = mujoco.MjData(model)
    wheel_bodies = {"Joint_09", "Joint_11", "Joint_13", "Joint_15"}
    self_arm_bodies = {"Joint_04", "Joint_05", "Joint_06", "Joint_07", "SandingDiscRotor"}

    all_robot_geoms = []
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
        if bn == "Joint_00":
            wv = verts @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
            chassis_pts_list.append(np.column_stack([-wv[:, 0], -wv[:, 1], wv[:, 2]]))

    chassis_pts = np.vstack(chassis_pts_list)
    chassis_tree = cKDTree(chassis_pts)
    ch_lo = chassis_pts.min(axis=0)
    ch_hi = chassis_pts.max(axis=0)

    side_bounds = plan.get("side_bounds") or probe_side_wall_bounds(model, wall)
    u_wall_left = float(side_bounds["u_wall_left"])
    u_wall_right = float(side_bounds["u_wall_right"])
    w_orig, w_norm, w_tang = wall.origin, wall.normal, wall.tangent
    fb_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint")])
    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    min_self_d = 99.0
    min_arm_wall_d = 99.0
    min_tool_wall_d = 99.0
    min_side_d = 99.0
    min_arm_z = 99.0
    min_wheel_z = 99.0
    max_z = -99.0
    worst_self_ph = worst_arm_wall_ph = worst_tool_wall_ph = worst_side_ph = worst_side_body = ""
    worst_side_fi = 0

    for fi in range(0, plan["num_frames"], step):
        data.qpos[:] = plan["qpos"][fi]
        mujoco.mj_forward(model, data)
        ph = plan["phases"][fi]
        bp = data.qpos[fb_qadr : fb_qadr + 3]
        bq = data.qpos[fb_qadr + 3 : fb_qadr + 7]
        R_base = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(R_base, bq)
        R_base = R_base.reshape(3, 3)

        for g, bn, lv in all_robot_geoms:
            xmat = data.geom_xmat[g].reshape(3, 3)
            xpos = data.geom_xpos[g]
            rel_p = xpos - w_orig

            wd = float((lv @ (xmat.T @ w_norm)).min()) + float(np.dot(rel_p, w_norm))
            if bn in ("Joint_07", "SandingDiscRotor"):
                if wd < min_tool_wall_d:
                    min_tool_wall_d = wd
                    worst_tool_wall_ph = ph
            else:
                if wd < min_arm_wall_d:
                    min_arm_wall_d = wd
                    worst_arm_wall_ph = ph

            t_loc = xmat.T @ w_tang
            proj_t = lv @ t_loc
            u_base_p = float(np.dot(rel_p, w_tang))
            d_side = min(float(proj_t.min()) + u_base_p - u_wall_left, u_wall_right - (float(proj_t.max()) + u_base_p))
            if d_side < min_side_d:
                min_side_d = d_side
                worst_side_ph = ph
                worst_side_body = bn
                worst_side_fi = fi

            proj_z = lv @ (xmat.T @ z_axis)
            zmin = float(proj_z.min()) + float(xpos[2])
            zmax = float(proj_z.max()) + float(xpos[2])
            max_z = max(max_z, zmax)
            if bn in wheel_bodies:
                min_wheel_z = min(min_wheel_z, zmin)
            elif bn != "Joint_00":
                min_arm_z = min(min_arm_z, zmin)

            if bn in self_arm_bodies:
                b_loc = (lv @ xmat.T + (xpos - bp)) @ R_base
                rl = np.column_stack([-b_loc[:, 0], -b_loc[:, 1], b_loc[:, 2]])
                # Quick AABB reject before KDTree
                if float(rl[:, 0].min()) > ch_hi[0] + 0.20 or float(rl[:, 1].min()) > ch_hi[1] + 0.20 or float(rl[:, 1].max()) < ch_lo[1] - 0.20:
                    continue
                sub_rl = rl[:: max(1, len(rl) // 48)]
                dists, _ = chassis_tree.query(sub_rl, k=1)
                dmin = float(dists.min())
                # Detect true chassis penetration against exact measured 2-tier Joint_00 profile
                in_core = (
                    ((rl[:, 2] >= 0.04) & (rl[:, 2] < 0.729) & (rl[:, 0] > -0.61) & (rl[:, 0] < 0.600) & (np.abs(rl[:, 1]) < 0.375))
                    | ((rl[:, 2] >= 0.729) & (rl[:, 2] < 1.78) & (rl[:, 0] > -0.60) & (rl[:, 0] < 0.18) & (np.abs(rl[:, 1]) < 0.365))
                )
                if in_core.any():
                    dmin = -abs(float(chassis_tree.query(rl[in_core], k=1)[0].min()))
                if dmin < min_self_d:
                    min_self_d = dmin
                    worst_self_ph = ph

    joint_q = plan["obs_state"][:, 4:10]
    if len(joint_q) > 1:
        dq_deg = np.degrees(np.abs(np.diff(joint_q, axis=0)))
        j_fi, j_ji = np.unravel_index(np.argmax(dq_deg), dq_deg.shape)
        max_jstep_deg = float(dq_deg[j_fi, j_ji])
        worst_jstep_ph = str(plan["phases"][int(j_fi)])
        worst_jstep_joint = int(j_ji) + 1
    else:
        max_jstep_deg, worst_jstep_ph, worst_jstep_joint = 0.0, "", 0

    # Camera occlusion check on configured cameras only
    cfg_cams = set(profile.get("cameras") or ["LeftCamera", "RightCamera", "TopCamera"])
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
        c_u = float(np.dot(c_bp - w_orig, w_tang))
        c_tcp = plan["tcp_pose"][c_fi, :3]
        _, poses = make_6_cameras_and_poses(
            wall, c_u, float(plan["obs_state"][c_fi, 3]), c_tcp,
            plan["cam_jitter"], plan["standoff"], plan["work_u_center"],
        )
        for cname, p7 in poses.items():
            if cname not in cfg_cams:
                continue
            eye = p7[:3].astype(np.float64)
            tgt = c_tcp if cname == "WristCamera" else (c_bp + np.array([0.0, 0.0, 1.30]))
            ray = tgt - eye
            dist_tgt = float(np.linalg.norm(ray))
            if dist_tgt < 0.2:
                occluded_set.add(cname)
                continue
            hit = float(mujoco.mj_ray(model, data, eye, ray / dist_tgt, geomgroup, 1, -1, geomid))
            if 0.0 <= hit < dist_tgt - 0.55:
                if int(geomid[0]) >= 0 and int(model.geom_bodyid[int(geomid[0])]) == 0:
                    occluded_set.add(cname)
    occluded = sorted(occluded_set)

    min_arm_wall_lim = float(saf.get("min_arm_wall_clearance_m", 0.100))
    min_tool_wall_lim = float(saf.get("min_tool_wall_clearance_m", 0.005))
    reasons = []
    if min_self_d < float(saf["min_self_clearance_m"]):
        reasons.append(f"self_collision({min_self_d*1000:.1f}mm @ {worst_self_ph})")
    if min_arm_wall_d < min_arm_wall_lim:
        reasons.append(f"arm_wall_collision({min_arm_wall_d*1000:.1f}mm @ {worst_arm_wall_ph})")
    if min_tool_wall_d < min_tool_wall_lim:
        reasons.append(f"tool_wall_collision({min_tool_wall_d*1000:.1f}mm @ {worst_tool_wall_ph})")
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

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "audit_step": int(step),
        "min_self_clearance_mm": round(min_self_d * 1000.0, 2),
        "min_arm_wall_clearance_mm": round(min_arm_wall_d * 1000.0, 2),
        "min_tool_wall_clearance_mm": round(min_tool_wall_d * 1000.0, 2),
        "min_wall_clearance_mm": round(min(min_arm_wall_d, min_tool_wall_d) * 1000.0, 2),
        "min_side_wall_mm": round(min_side_d * 1000.0, 2),
        "worst_side_body": worst_side_body,
        "worst_side_ph": worst_side_ph,
        "worst_side_fi": int(worst_side_fi),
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


def plan_safe_process_episode(
    profile: dict,
    wall: WallFrame,
    base_seed: int,
    work_dir: Path,
    smoke_mode: bool = False,
    full_wall: bool = True,
) -> tuple[mujoco.MjModel, dict, dict]:
    """Dispatch & retry wrapper for `triple_disc_sanding` and `dual_blade_putty_spray`."""
    pmode = str(profile.get("process_mode") or "")
    if pmode == "triple_disc_sanding":
        planner_fn = _plan_sander_attempt
    elif pmode == "dual_blade_putty_spray":
        planner_fn = _plan_putty_attempt
    else:
        raise ValueError(f"Unsupported process_mode: {pmode}")

    max_retries = int(profile["safety"]["max_retries"])
    canvas_obj = work_dir / f"_canvas_{wall.station_id}_{base_seed}.obj"
    bumps = [0.0, 0.02, -0.02, 0.04, -0.04]
    last_report: dict = {}
    for attempt in range(max_retries):
        seed = base_seed + attempt * 97
        bump = bumps[attempt % len(bumps)]
        fov = float(np.random.default_rng(seed + 13).uniform(50.0, 54.0))
        model = build_production_model(profile, wall, canvas_obj, seed=seed, fov_deg=fov)
        plan = planner_fn(model, profile, wall, seed=seed, smoke_mode=smoke_mode, standoff_bump=bump, full_wall=full_wall)
        report = audit_process_safety(model, plan, wall, profile, step=6)
        report["attempt"] = attempt + 1
        last_report = report
        if report["passed"]:
            return model, plan, report
    raise RuntimeError(f"Safety gate rejected all {max_retries} attempts for {pmode}/{wall.station_id} seed={base_seed}: {last_report}")
