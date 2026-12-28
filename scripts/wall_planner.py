#!/usr/bin/env python3
"""Full-wall multi-bay trajectory planner + 6-DOF damped-least-squares IK
for Fengtan P320 wall sanding & spraying robots.

Demonstrates authentic full-wall workflow:
  1. Approach & unfold (lift slightly, arm smoothly moves to bay 1 lower start)
  2. Bay 1 lower zone (4 horizontal raster passes, tool active)
  3. Retract & telescoping mast lift UP (bellows synchronized)
  4. Bay 1 upper zone (4 horizontal raster passes, tool active)
  5. Retract, mast down, 4-wheel swerve steer 90 deg -> lateral crab move 1.35 m -> steer back 0 deg
  6. Bay 2 lower zone -> mast lift UP -> Bay 2 upper zone
  7. Retract & finish
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np


@dataclass
class WallPlanConfig:
    fps: int = 30
    wall_x: float = 4.58           # Work wall plane X (normal = -X, robot faces +X)
    standoff_from_wall: float = 1.18  # Sweet-spot robot chassis center distance from wall_x
    start_y: float = 6.20          # Bay 1 chassis Y
    bay_width: float = 0.96        # Horizontal sweep width per bay
    bay_step: float = 1.30         # Lateral crab step between bays
    num_bays: int = 2
    lower_z_range: tuple[float, float] = (1.05, 1.62)
    upper_z_range: tuple[float, float] = (1.98, 2.65)
    passes_per_zone: int = 4
    tcp_wall_offset: float = 0.04  # Sander ~0.04m standoff; Spray ~0.25m
    retract_dist: float = 0.15     # Retract distance when lifting/moving
    wheel_radius: float = 0.125
    robot_type: str = "sander"     # "sander" or "spray"


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _lerp(a: float, b: float, s: float) -> float:
    return a + (b - a) * s


def _lerp_vec(a: np.ndarray, b: np.ndarray, s: float) -> np.ndarray:
    return a + (b - a) * s


def _rot_err_vec(R_cur: np.ndarray, R_tgt: np.ndarray) -> np.ndarray:
    """World-frame angular error vector from R_cur to R_tgt (small-angle SO(3) log)."""
    R_err = R_tgt @ R_cur.T
    v = np.array([
        R_err[2, 1] - R_err[1, 2],
        R_err[0, 2] - R_err[2, 0],
        R_err[1, 0] - R_err[0, 1],
    ], dtype=np.float64)
    return 0.5 * v


def _sync_bellows(model: mujoco.MjModel, data: mujoco.MjData, lift1: float, lift2: float) -> None:
    for s, lval in ((1, lift1), (2, lift2)):
        for p in (1, 2, 3, 4):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"bellows_s{s}_p{p}_joint")
            if jid >= 0:
                data.qpos[model.jnt_qposadr[jid]] = lval * (p / 4.0)


def solve_arm_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    site_id: int,
    arm_qadr: list[int],
    arm_dadr: list[int],
    arm_ranges: np.ndarray,
    target_pos: np.ndarray,
    target_R: np.ndarray,
    q_init: np.ndarray,
    max_iters: int = 24,
    pos_weight: float = 1.0,
    rot_weight: float = 0.28,
    damping: float = 0.06,
    max_dq_step: float = 0.14,
) -> tuple[np.ndarray, float, float]:
    """Damped-least-squares 6-DOF IK for arm_joint1..arm_joint6."""
    q = q_init.copy()
    jacp = np.zeros((3, model.nv), dtype=np.float64)
    jacr = np.zeros((3, model.nv), dtype=np.float64)

    for _ in range(max_iters):
        for i, qa in enumerate(arm_qadr):
            data.qpos[qa] = q[i]
        mujoco.mj_forward(model, data)

        cur_pos = data.site_xpos[site_id]
        cur_R = data.site_xmat[site_id].reshape(3, 3)

        e_pos = target_pos - cur_pos
        e_rot = _rot_err_vec(cur_R, target_R)
        pos_err = float(np.linalg.norm(e_pos))
        rot_err = float(np.linalg.norm(e_rot))
        if pos_err < 0.002 and rot_err < 0.02:
            return q, pos_err, rot_err

        mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
        Jp = jacp[:, arm_dadr] * pos_weight
        Jr = jacr[:, arm_dadr] * rot_weight
        J = np.vstack([Jp, Jr])
        err = np.concatenate([e_pos * pos_weight, e_rot * rot_weight])

        JJt = J @ J.T + (damping ** 2) * np.eye(6)
        dq = J.T @ np.linalg.solve(JJt, err)
        max_abs = float(np.abs(dq).max())
        if max_abs > max_dq_step:
            dq *= max_dq_step / max_abs
        q = np.clip(q + dq, arm_ranges[:, 0], arm_ranges[:, 1])

    for i, qa in enumerate(arm_qadr):
        data.qpos[qa] = q[i]
    mujoco.mj_forward(model, data)
    pos_err = float(np.linalg.norm(target_pos - data.site_xpos[site_id]))
    rot_err = float(np.linalg.norm(_rot_err_vec(data.site_xmat[site_id].reshape(3, 3), target_R)))
    return q, pos_err, rot_err


def _raster_waypoints(
    work_x: float,
    center_y: float,
    width_y: float,
    z_lo: float,
    z_hi: float,
    num_passes: int,
    fps: int,
    sweep_speed: float = 0.28,
    step_time: float = 0.85,
) -> list[tuple[np.ndarray, bool]]:
    """Generate dense (tcp_target_xyz, tool_active) frames for horizontal raster passes."""
    frames: list[tuple[np.ndarray, bool]] = []
    y_left = center_y - 0.5 * width_y
    y_right = center_y + 0.5 * width_y
    z_vals = np.linspace(z_lo, z_hi, num_passes)

    prev_pt: np.ndarray | None = None
    for p_idx, z in enumerate(z_vals):
        ya, yb = (y_left, y_right) if (p_idx % 2 == 0) else (y_right, y_left)
        p_start = np.array([work_x, ya, float(z)], dtype=np.float64)
        p_end = np.array([work_x, yb, float(z)], dtype=np.float64)

        if prev_pt is not None:
            n_step = max(8, int(round(step_time * fps)))
            for k in range(1, n_step + 1):
                s = _smoothstep(k / n_step)
                frames.append((_lerp_vec(prev_pt, p_start, s), False))

        dist = float(np.linalg.norm(p_end - p_start))
        n_sweep = max(15, int(round((dist / sweep_speed) * fps)))
        for k in range(1, n_sweep + 1):
            s = _smoothstep(k / n_sweep) if (k < 6 or k > n_sweep - 6) else (k / n_sweep)
            frames.append((_lerp_vec(p_start, p_end, s), True))
        prev_pt = p_end
    return frames


def generate_full_wall_trajectory(
    model: mujoco.MjModel,
    cfg: WallPlanConfig,
) -> dict[str, Any]:
    """Generate a full multi-bay continuous wall-working trajectory."""
    data = mujoco.MjData(model)
    site_name = "sander_tcp" if cfg.robot_type == "sander" else "spray_tcp"
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    if site_id < 0:
        raise RuntimeError(f"Site {site_name} not found")

    fb_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint")
    fb_qadr = int(model.jnt_qposadr[fb_jid])

    lift1_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "lift_stage1_joint")])
    lift2_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "lift_stage2_joint")])

    steer_qadrs = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"steer_{w}_joint")]) for w in ("fl", "fr", "rl", "rr")]
    drive_qadrs = [int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"drive_{w}_joint")]) for w in ("fl", "fr", "rl", "rr")]

    arm_qadr: list[int] = []
    arm_dadr: list[int] = []
    arm_ranges = []
    for i in range(1, 7):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"arm_joint{i}")
        arm_qadr.append(int(model.jnt_qposadr[jid]))
        arm_dadr.append(int(model.jnt_dofadr[jid]))
        arm_ranges.append(model.jnt_range[jid])
    arm_ranges_np = np.array(arm_ranges, dtype=np.float64)

    spin_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "sander_spin_joint")
    spin_qadr = int(model.jnt_qposadr[spin_jid]) if spin_jid >= 0 else -1
    spray_jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "spray_servo_joint")
    spray_qadr = int(model.jnt_qposadr[spray_jid]) if spray_jid >= 0 else -1

    # Target tool orientation: +X faces +X into wall, +Z faces -Z (matches zero-pose site xmat)
    target_R = np.diag([1.0, -1.0, -1.0])

    base_x = cfg.wall_x - cfg.standoff_from_wall
    work_x = cfg.wall_x - cfg.tcp_wall_offset
    safe_x = work_x - cfg.retract_dist

    # Comfortable stowed/travel arm pose (positive j2 bends forward toward +X wall)
    q_stow = np.array([0.0, 0.35, -0.85, 0.50, 0.0, 0.0], dtype=np.float64)
    # Working initial seed (arm extended forward toward +X wall, ~1.22m reach)
    q_work_seed = np.array([0.0, 0.90, -0.75, -0.15, 0.0, 0.0], dtype=np.float64)

    lower_lift = (0.18, 0.16)   # total lift ~0.34m -> arm comfortably covers Z=[1.05, 1.62]
    upper_lift = (0.65, 0.60)   # total lift ~1.25m -> arm comfortably covers Z=[1.98, 2.65]

    qpos_list: list[np.ndarray] = []
    state_list: list[np.ndarray] = []
    tcp_list: list[np.ndarray] = []
    phase_list: list[str] = []
    ik_errs: list[float] = []
    rot_errs: list[float] = []

    cur_base_y = cfg.start_y
    cur_steer = 0.0
    cur_drive = 0.0
    cur_lift = lower_lift
    cur_arm = q_stow.copy()
    cur_spin = 0.0
    cur_spray = 0.0

    def _apply_and_record(
        by: float,
        steer: float,
        drive: float,
        lift: tuple[float, float],
        arm_q: np.ndarray,
        tool_active: bool,
        phase_label: str,
        ik_err: float = 0.0,
        r_err: float = 0.0,
    ) -> None:
        nonlocal cur_spin, cur_spray
        mujoco.mj_resetData(model, data)
        data.qpos[fb_qadr : fb_qadr + 3] = [base_x, by, 0.0]
        data.qpos[fb_qadr + 3 : fb_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        for qa in steer_qadrs:
            data.qpos[qa] = steer
        for qa in drive_qadrs:
            data.qpos[qa] = drive
        data.qpos[lift1_qadr] = lift[0]
        data.qpos[lift2_qadr] = lift[1]
        _sync_bellows(model, data, lift[0], lift[1])
        for i, qa in enumerate(arm_qadr):
            data.qpos[qa] = arm_q[i]

        if tool_active:
            cur_spin += 0.55  # spinning sander disc
            cur_spray = min(0.42, cur_spray + 0.08)
        else:
            cur_spin += 0.05
            cur_spray = max(0.0, cur_spray - 0.08)

        if spin_qadr >= 0:
            data.qpos[spin_qadr] = cur_spin
        if spray_qadr >= 0:
            data.qpos[spray_qadr] = cur_spray

        mujoco.mj_forward(model, data)
        tcp_p = data.site_xpos[site_id].copy()
        tcp_q = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(tcp_q, data.site_xmat[site_id])

        tool_cmd = cur_spin if cfg.robot_type == "sander" else cur_spray
        state = np.array([
            base_x, by, 0.0,
            steer, steer, steer, steer,
            lift[0], lift[1],
            *arm_q.tolist(),
            tool_cmd,
            1.0 if tool_active else 0.0,
        ], dtype=np.float32)

        qpos_list.append(data.qpos.copy())
        state_list.append(state)
        tcp_list.append(np.concatenate([tcp_p, tcp_q]).astype(np.float32))
        phase_list.append(phase_label)
        if tool_active:
            ik_errs.append(ik_err)
            rot_errs.append(r_err)

    def _set_base_and_lift_for_ik(by: float, lift: tuple[float, float]) -> None:
        mujoco.mj_resetData(model, data)
        data.qpos[fb_qadr : fb_qadr + 3] = [base_x, by, 0.0]
        data.qpos[fb_qadr + 3 : fb_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        data.qpos[lift1_qadr] = lift[0]
        data.qpos[lift2_qadr] = lift[1]
        _sync_bellows(model, data, lift[0], lift[1])

    # Pre-solve an exact joint seed at given (by, lift, target)
    def _ik_at(by: float, lift: tuple[float, float], tgt: np.ndarray, seed: np.ndarray) -> tuple[np.ndarray, float, float]:
        _set_base_and_lift_for_ik(by, lift)
        return solve_arm_ik(
            model, data, site_id, arm_qadr, arm_dadr, arm_ranges_np,
            tgt, target_R, seed, max_iters=32,
        )

    fps = cfg.fps

    # --- Phase 0: Approach / Unfold into Bay 1 Lower Start (2.5s) ---
    p_first = np.array([work_x, cur_base_y - 0.5 * cfg.bay_width, cfg.lower_z_range[0]], dtype=np.float64)
    p_first_safe = p_first.copy()
    p_first_safe[0] = safe_x
    q_first, _, _ = _ik_at(cur_base_y, lower_lift, p_first, q_work_seed)
    n_unfold = int(round(2.5 * fps))
    for k in range(n_unfold):
        s = _smoothstep(k / max(n_unfold - 1, 1))
        arm_k = _lerp_vec(q_stow, q_first, s)
        _apply_and_record(cur_base_y, cur_steer, cur_drive, lower_lift, arm_k, False, "unfold")
    cur_arm = q_first.copy()
    cur_lift = lower_lift

    # --- Loop across Bays ---
    for bay_idx in range(cfg.num_bays):
        bay_label = f"bay{bay_idx + 1}"

        # Lower Zone Raster Passes
        lower_pts = _raster_waypoints(
            work_x=work_x,
            center_y=cur_base_y,
            width_y=cfg.bay_width,
            z_lo=cfg.lower_z_range[0],
            z_hi=cfg.lower_z_range[1],
            num_passes=cfg.passes_per_zone,
            fps=fps,
            sweep_speed=0.30 if cfg.robot_type == "sander" else 0.36,
            step_time=0.75,
        )
        for tgt, active in lower_pts:
            cur_arm, pe, re = _ik_at(cur_base_y, cur_lift, tgt, cur_arm)
            _apply_and_record(cur_base_y, cur_steer, cur_drive, cur_lift, cur_arm, active, f"{bay_label}_lower", pe, re)

        # Retract from wall -> Lift UP -> Approach Upper Zone Start (~4.0s)
        last_lower_tgt = lower_pts[-1][0]
        p_retract = last_lower_tgt.copy(); p_retract[0] = safe_x
        q_retract, _, _ = _ik_at(cur_base_y, cur_lift, p_retract, cur_arm)
        n_ret = int(round(1.0 * fps))
        for k in range(1, n_ret + 1):
            s = _smoothstep(k / n_ret)
            _apply_and_record(cur_base_y, cur_steer, cur_drive, cur_lift, _lerp_vec(cur_arm, q_retract, s), False, f"{bay_label}_retract_to_lift")
        cur_arm = q_retract.copy()

        upper_start = np.array([work_x, cur_base_y - 0.5 * cfg.bay_width, cfg.upper_z_range[0]], dtype=np.float64)
        upper_start_safe = upper_start.copy(); upper_start_safe[0] = safe_x
        q_upper_safe, _, _ = _ik_at(cur_base_y, upper_lift, upper_start_safe, q_work_seed)
        n_lift = int(round(2.5 * fps))
        for k in range(1, n_lift + 1):
            s = _smoothstep(k / n_lift)
            l_k = (_lerp(cur_lift[0], upper_lift[0], s), _lerp(cur_lift[1], upper_lift[1], s))
            _apply_and_record(cur_base_y, cur_steer, cur_drive, l_k, _lerp_vec(cur_arm, q_upper_safe, s), False, f"{bay_label}_mast_lift_up")
        cur_lift = upper_lift
        cur_arm = q_upper_safe.copy()

        q_upper_in, _, _ = _ik_at(cur_base_y, cur_lift, upper_start, cur_arm)
        n_in = int(round(0.9 * fps))
        for k in range(1, n_in + 1):
            s = _smoothstep(k / n_in)
            _apply_and_record(cur_base_y, cur_steer, cur_drive, cur_lift, _lerp_vec(cur_arm, q_upper_in, s), False, f"{bay_label}_approach_upper")
        cur_arm = q_upper_in.copy()

        # Upper Zone Raster Passes
        upper_pts = _raster_waypoints(
            work_x=work_x,
            center_y=cur_base_y,
            width_y=cfg.bay_width,
            z_lo=cfg.upper_z_range[0],
            z_hi=cfg.upper_z_range[1],
            num_passes=cfg.passes_per_zone,
            fps=fps,
            sweep_speed=0.30 if cfg.robot_type == "sander" else 0.36,
            step_time=0.75,
        )
        for tgt, active in upper_pts:
            cur_arm, pe, re = _ik_at(cur_base_y, cur_lift, tgt, cur_arm)
            _apply_and_record(cur_base_y, cur_steer, cur_drive, cur_lift, cur_arm, active, f"{bay_label}_upper", pe, re)

        # If more bays remain: stow arm, lower mast, 4-wheel swerve steer 90 deg, crab sideways, steer back
        if bay_idx < cfg.num_bays - 1:
            # 1) Retract & lower mast to travel height (~2.8s)
            n_down = int(round(2.8 * fps))
            start_lift = cur_lift
            start_arm = cur_arm.copy()
            for k in range(1, n_down + 1):
                s = _smoothstep(k / n_down)
                l_k = (_lerp(start_lift[0], lower_lift[0], s), _lerp(start_lift[1], lower_lift[1], s))
                _apply_and_record(cur_base_y, cur_steer, cur_drive, l_k, _lerp_vec(start_arm, q_stow, s), False, "reposition_stow_lower")
            cur_lift = lower_lift
            cur_arm = q_stow.copy()

            # 2) Steer all 4 swerve wheels to +90 deg (~1.2s)
            n_steer = int(round(1.2 * fps))
            target_steer = math.pi / 2.0
            for k in range(1, n_steer + 1):
                s = _smoothstep(k / n_steer)
                _apply_and_record(cur_base_y, _lerp(0.0, target_steer, s), cur_drive, cur_lift, cur_arm, False, "reposition_steer_90")
            cur_steer = target_steer

            # 3) Crab sideways along +Y by bay_step (~3.8s)
            n_move = int(round(3.8 * fps))
            y0 = cur_base_y
            y1 = cur_base_y + cfg.bay_step
            d0 = cur_drive
            for k in range(1, n_move + 1):
                s = _smoothstep(k / n_move)
                y_k = _lerp(y0, y1, s)
                d_k = d0 + (y_k - y0) / cfg.wheel_radius
                _apply_and_record(y_k, cur_steer, d_k, cur_lift, cur_arm, False, "reposition_crab_move")
            cur_base_y = y1
            cur_drive = d0 + cfg.bay_step / cfg.wheel_radius

            # 4) Steer wheels back to 0 deg (~1.2s)
            for k in range(1, n_steer + 1):
                s = _smoothstep(k / n_steer)
                _apply_and_record(cur_base_y, _lerp(target_steer, 0.0, s), cur_drive, cur_lift, cur_arm, False, "reposition_steer_0")
            cur_steer = 0.0

            # 5) Unfold arm into next bay lower start (~1.8s)
            p_next = np.array([work_x, cur_base_y - 0.5 * cfg.bay_width, cfg.lower_z_range[0]], dtype=np.float64)
            q_next, _, _ = _ik_at(cur_base_y, cur_lift, p_next, q_work_seed)
            n_unfold2 = int(round(1.8 * fps))
            for k in range(1, n_unfold2 + 1):
                s = _smoothstep(k / n_unfold2)
                _apply_and_record(cur_base_y, cur_steer, cur_drive, cur_lift, _lerp_vec(cur_arm, q_next, s), False, f"bay{bay_idx+2}_unfold")
            cur_arm = q_next.copy()

    # --- Final Phase: Stow & Return (2.5s) ---
    n_end = int(round(2.5 * fps))
    start_lift = cur_lift
    start_arm = cur_arm.copy()
    for k in range(1, n_end + 1):
        s = _smoothstep(k / n_end)
        l_k = (_lerp(start_lift[0], 0.05, s), _lerp(start_lift[1], 0.05, s))
        _apply_and_record(cur_base_y, cur_steer, cur_drive, l_k, _lerp_vec(start_arm, q_stow, s), False, "finish_stow")

    qpos_arr = np.stack(qpos_list, axis=0)
    state_arr = np.stack(state_list, axis=0)
    tcp_arr = np.stack(tcp_list, axis=0)
    return {
        "qpos": qpos_arr,
        "state": state_arr,
        "tcp_pose": tcp_arr,
        "phases": phase_list,
        "num_frames": len(qpos_list),
        "duration_sec": round(len(qpos_list) / fps, 3),
        "ik_pos_err_mean_mm": round(float(np.mean(ik_errs) * 1000.0), 3) if ik_errs else 0.0,
        "ik_pos_err_max_mm": round(float(np.max(ik_errs) * 1000.0), 3) if ik_errs else 0.0,
        "ik_rot_err_mean_deg": round(float(math.degrees(np.mean(rot_errs))), 3) if rot_errs else 0.0,
    }
