#!/usr/bin/env python3
"""Render BOTH proof sheets across representative stations (S000, S005, S018, S019, S062, S074):
  1. outputs/station_review/flush_corner_proof.png  -- TRUE worst-case minimum-side-wall frame (rep["worst_side_fi"])
  2. outputs/station_review/wrist_endbay_proof.png  -- End-bay frame where |w_u - base_u| is smallest (proves WristCamera clear!)
"""

from __future__ import annotations

import sys
from pathlib import Path

PROD_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = PROD_DIR.parent
ROOT = SCRIPTS_DIR.parent
for _p in (str(PROD_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gl_backend

gl_backend.configure_mujoco_gl_env()

import cv2
import mujoco
import numpy as np
from PIL import Image

from vertical_spray_planner import (
    DynamicPaintWall3D,
    load_robot_profile,
    load_wall_stations,
    make_6_cameras_and_poses,
    plan_safe_vertical_episode,
)

OUT_CORNER = ROOT / "outputs" / "station_review" / "flush_corner_proof.png"
OUT_WRIST = ROOT / "outputs" / "station_review" / "wrist_endbay_proof.png"


def _render_triptych(
    model: mujoco.MjModel,
    wall,
    plan: dict,
    fi: int,
    pw: DynamicPaintWall3D,
    header_text: str,
) -> np.ndarray:
    data = mujoco.MjData(model)
    fb_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint")])
    renderer = mujoco.Renderer(model, height=270, width=480, max_geom=8000)
    gl_backend.make_context_current(renderer)
    pw.upload_if_dirty(renderer._mjr_context)
    opt = mujoco.MjvOption()
    opt.geomgroup[0] = 1
    opt.geomgroup[1] = 1
    opt.geomgroup[2] = 1
    opt.geomgroup[3] = 0

    data.qpos[:] = plan["qpos"][fi]
    mujoco.mj_forward(model, data)
    bp = data.qpos[fb_qadr : fb_qadr + 3]
    bu = float(np.dot(bp - wall.origin, wall.tangent))
    tcp = plan["tcp_pose"][fi, :3]
    cams, _ = make_6_cameras_and_poses(wall, bu, float(plan["obs_state"][fi, 3]), tcp, plan["cam_jitter"], plan["standoff"], plan["work_u_center"])
    cam_map = dict(cams)
    tiles = []
    for cname in ("WristCamera", "FollowCamera", "TopCamera"):
        renderer.update_scene(data, camera=cam_map[cname], scene_option=opt)
        img = renderer.render().copy()
        cv2.rectangle(img, (4, 4), (4 + len(cname) * 9 + 12, 26), (12, 16, 20), -1)
        cv2.putText(img, cname, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 248, 252), 1, cv2.LINE_AA)
        tiles.append(img)
    renderer.close()

    hdr = np.full((30, 1440, 3), (20, 26, 34), dtype=np.uint8)
    cv2.putText(hdr, header_text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (120, 235, 175), 1, cv2.LINE_AA)
    return np.concatenate([hdr, np.concatenate(tiles, axis=1)], axis=0)


def main() -> None:
    prof = dict(load_robot_profile())
    prof["video_width"] = 480
    prof["video_height"] = 270
    walls = {w.station_id: w for w in load_wall_stations()}
    wdir = ROOT / "outputs" / "station_review" / "_proof_tmp"
    wdir.mkdir(parents=True, exist_ok=True)

    targets = ["S000", "S005", "S018", "S019", "S062", "S074"]
    rows_corner = []
    rows_wrist = []
    for sid in targets:
        wall = walls[sid]
        model, plan, rep = plan_safe_vertical_episode(prof, wall, base_seed=9100 + int(sid[1:]), work_dir=wdir, smoke_mode=False, full_wall=True)
        # 1. TRUE worst-case minimum-side-wall frame from exact ConvexHull gate
        fi_worst = int(rep["worst_side_fi"])
        # 2. Exact end-bay active frame where |w_u - base_u| is smallest (old WristCamera embedding spot!)
        u_lo = 0.30
        u_hi = max(0.35, wall.width_m - 0.30)
        side = 1.0 if plan["work_u_center"] < 0.5 * wall.width_m else -1.0
        best_gap = 999.0
        fi_wrist = 0
        for fi in range(0, plan["num_frames"], 12):
            if not plan["active"][fi]:
                continue
            bu = float(np.dot(plan["obs_state"][fi, :3] - wall.origin, wall.tangent))
            w_u = float(np.clip(bu + side * 1.24, u_lo, u_hi))
            gap = abs(w_u - bu)
            if gap < best_gap:
                best_gap = gap
                fi_wrist = fi

        pw1 = DynamicPaintWall3D(model, wall.width_m, float(prof["wall_height"]), float(plan["sweep_speed"]), seed=42)
        for fi in range(0, fi_worst + 1, 3):
            if plan["active"][fi]:
                pw1.apply_spray(float(plan["hit_uzr"][fi, 0]), float(plan["hit_uzr"][fi, 1]), intensity=1.0)
        msg_c = (
            f"{sid} | TRUE WORST SIDE FRAME={fi_worst} ({rep['worst_side_ph']}, {rep['worst_side_body']}) | "
            f"ConvexHull min_side={rep['min_side_wall_mm']:.1f}mm | self={rep['min_self_clearance_mm']:.1f}mm | wall={rep['min_wall_clearance_mm']:.1f}mm"
        )
        rows_corner.append(_render_triptych(model, wall, plan, fi_worst, pw1, msg_c))
        print(f"[CORNER] {msg_c}", flush=True)

        pw2 = DynamicPaintWall3D(model, wall.width_m, float(prof["wall_height"]), float(plan["sweep_speed"]), seed=42)
        for fi in range(0, fi_wrist + 1, 3):
            if plan["active"][fi]:
                pw2.apply_spray(float(plan["hit_uzr"][fi, 0]), float(plan["hit_uzr"][fi, 1]), intensity=1.0)
        msg_w = (
            f"{sid} | END-BAY WRIST FRAME={fi_wrist} ({plan['phases'][fi_wrist]}) | min |w_u-base_u|={best_gap:.2f}m | "
            f"min_wrist_chassis={rep['min_wrist_chassis_mm']:.1f}mm | in_chassis_frames={rep['wrist_in_chassis_frames']}"
        )
        rows_wrist.append(_render_triptych(model, wall, plan, fi_wrist, pw2, msg_w))
        print(f"[WRIST]  {msg_w}", flush=True)

    for f in wdir.glob("*"):
        f.unlink(missing_ok=True)
    wdir.rmdir()
    Image.fromarray(np.concatenate(rows_corner, axis=0)).save(OUT_CORNER)
    Image.fromarray(np.concatenate(rows_wrist, axis=0)).save(OUT_WRIST)
    print(f"Saved TRUE worst-frame proof -> {OUT_CORNER}")
    print(f"Saved WristCamera end-bay proof -> {OUT_WRIST}")


if __name__ == "__main__":
    main()