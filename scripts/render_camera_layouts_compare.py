#!/usr/bin/env python3
"""Render side-by-side comparison videos & contact sheets of:
  A) Golden 6-Camera Layout (wrist, front, follow, left, right, top)
  B) Colleague 5-Camera Layout (LeftCamera, BackCamera, RightCamera, TopCamera, FollowCamera + info card)

Uses the exact same P320_Max.usd robot (p320_max.xml), baked interior hall, and
verified 2-bay full-wall spraying trajectory (1,759 frames / 58.63s @ 30fps).
"""

from __future__ import annotations

import argparse
import sys
import time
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
    _lookat_cam,
    build_combined_model,
    plan_p320_spray,
)

TILE_W = 640
TILE_H = 360
GRID_W = TILE_W * 3  # 1920
GRID_H = TILE_H * 2  # 720

GOLDEN_SHEET = POC_DIR / "p320_spray_golden_6cam_sheet.png"
COLLEAGUE_SHEET = POC_DIR / "p320_spray_colleague_5cam_sheet.png"
GOLDEN_MP4 = POC_DIR / "p320_spray_golden_6cam.mp4"
COLLEAGUE_MP4 = POC_DIR / "p320_spray_colleague_5cam.mp4"

PHASE_LABELS = {
    "unfold": "Unfold / Approach",
    "bay1_lower": "Bay 1 Lower (Spraying)",
    "bay1_retract": "Bay 1 Retract",
    "bay1_lift_up": "Mast Lift UP",
    "bay1_approach_upper": "Approach Bay 1 Upper",
    "bay1_upper": "Bay 1 Upper (Spraying)",
    "reposition_lower": "Stow & Mast Down",
    "reposition_steer_90": "4-Wheel Steer -> 90 deg",
    "reposition_crab_move": "Crab Move +1.25 m",
    "reposition_steer_0": "4-Wheel Steer -> 0 deg",
    "bay2_unfold": "Bay 2 Unfold",
    "bay2_lower": "Bay 2 Lower (Spraying)",
    "bay2_retract": "Bay 2 Retract",
    "bay2_lift_up": "Mast Lift UP",
    "bay2_approach_upper": "Approach Bay 2 Upper",
    "bay2_upper": "Bay 2 Upper (Spraying)",
    "finish_stow": "Finish & Stow",
}


def make_golden_6cam(
    base_x: float,
    base_y: float,
    lift_val: float,
    tcp_pos: np.ndarray,
    wall_x: float,
) -> list[tuple[str, mujoco.MjvCamera]]:
    """Fused Golden 6-Camera Layout: balances LeRobot ego detail & surround awareness."""
    eye_w = tcp_pos + np.array([-0.55, -0.45, 0.24], dtype=np.float64)
    eye_w[0] = min(eye_w[0], wall_x - 0.50)
    tgt_w = np.array([wall_x, tcp_pos[1], tcp_pos[2]], dtype=np.float64)

    return [
        # Row 1: Ego & close tracking
        ("wrist", _lookat_cam(eye_w, tgt_w)),
        ("front", _lookat_cam([base_x + 0.42, base_y - 0.78, 1.25 + 0.35 * lift_val], [wall_x - 0.08, base_y + 0.10, 1.15 + 0.75 * lift_val])),
        ("follow", _lookat_cam([base_x - 0.85, base_y - 2.35, 1.85 + 0.35 * lift_val], [base_x + 0.65, base_y + 0.05, 1.25 + 0.50 * lift_val])),
        # Row 2: Closer surround (3.5-5m) + overhead top
        ("left", _lookat_cam([base_x - 1.35, 10.65, 2.05], [wall_x - 0.90, 6.85, 1.45])),
        ("right", _lookat_cam([base_x - 1.20, 3.15, 2.05], [wall_x - 0.90, 6.85, 1.45])),
        ("top", _lookat_cam([-1.40, 6.85, 6.40], [3.55, 6.85, 1.10])),
    ]


def make_colleague_5cam(
    base_x: float,
    base_y: float,
    lift_val: float,
    tcp_pos: np.ndarray,
    wall_x: float,
) -> list[tuple[str, mujoco.MjvCamera]]:
    """Faithful recreation of colleague's Isaac Sim 5-camera layout (far surround + follow)."""
    return [
        ("LeftCamera (far)", _lookat_cam([-2.10, 11.40, 2.25], [3.50, 6.80, 1.45])),
        ("BackCamera (far)", _lookat_cam([-3.30, 6.85, 2.35], [3.80, 6.85, 1.45])),
        ("RightCamera (far)", _lookat_cam([-2.10, 2.35, 2.25], [3.50, 6.85, 1.45])),
        ("TopCamera (overhead)", _lookat_cam([-2.20, 6.85, 7.10], [3.55, 6.85, 1.00])),
        ("FollowCamera", _lookat_cam([base_x - 1.65, base_y - 1.95, 2.15 + 0.30 * lift_val], [base_x + 0.45, base_y, 1.25 + 0.45 * lift_val])),
    ]


def _make_info_tile(title: str, lines: list[str]) -> np.ndarray:
    img = Image.new("RGB", (TILE_W, TILE_H), (30, 33, 38))
    draw = ImageDraw.Draw(img)
    f_title = platform_hw.find_system_font(24)
    f_body = platform_hw.find_system_font(18)
    draw.rectangle([16, 16, TILE_W - 16, TILE_H - 16], outline=(85, 92, 108), width=2)
    draw.text((36, 48), title, fill=(255, 215, 120), font=f_title)
    y = 108
    for ln in lines:
        draw.text((36, y), ln, fill=(215, 222, 232), font=f_body)
        y += 34
    return np.array(img, dtype=np.uint8)


def _draw_label(tile: np.ndarray, label: str, sub: str = "") -> np.ndarray:
    out = tile.copy()
    cv2.rectangle(out, (8, 8), (8 + max(len(label) * 11 + 18, 120), 40), (15, 18, 22), -1)
    cv2.putText(out, label, (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (245, 248, 252), 2, cv2.LINE_AA)
    if sub:
        tw = len(sub) * 10 + 18
        cv2.rectangle(out, (8, TILE_H - 36), (8 + tw, TILE_H - 8), (15, 18, 22), -1)
        cv2.putText(out, sub, (16, TILE_H - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 220, 120), 1, cv2.LINE_AA)
    return out


def _compose_grid(tiles: list[np.ndarray]) -> np.ndarray:
    top = np.concatenate(tiles[:3], axis=1)
    bot = np.concatenate(tiles[3:6], axis=1)
    return np.concatenate([top, bot], axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-only", action="store_true", help="Render single mid-spray sheet for both layouts")
    parser.add_argument("--encoder", default="auto", help="Video encoder (auto, h264_nvenc, h264_vaapi, h264_qsv, h264_amf, h264_mf, libx264)")
    args = parser.parse_args()

    print("[1/3] Building P320_Max + baked hall model & planning trajectory ...")
    model = build_combined_model()
    data = mujoco.MjData(model)
    plan = plan_p320_spray(model)
    n_frames = plan["num_frames"]
    print(f"  Planned {n_frames} frames ({plan['duration_sec']:.2f}s @ {FPS}fps) | IK mean={plan['ik_pos_err_mean_mm']}mm")

    fan_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "vis_spray_fan")
    renderer = mujoco.Renderer(model, height=TILE_H, width=TILE_W)
    opt = mujoco.MjvOption()
    opt.geomgroup[0] = 1
    opt.geomgroup[1] = 1
    opt.geomgroup[2] = 1
    opt.geomgroup[3] = 0

    qpos_arr = plan["qpos"]
    state_arr = plan["state"]
    tcp_arr = plan["tcp_pose"]
    active_arr = plan["active"]
    phases = plan["phases"]

    colleague_info_tile = _make_info_tile(
        "Colleague Layout: 5 Cams",
        [
            "LeftCamera (far surround)",
            "BackCamera (far rear view)",
            "RightCamera (far surround)",
            "TopCamera (high overhead)",
            "FollowCamera (trailing follow)",
            "Note: No wrist / front close-up",
        ],
    )

    def _render_frame_pair(fi: int) -> tuple[np.ndarray, np.ndarray]:
        data.qpos[:] = qpos_arr[fi]
        if fan_gid >= 0:
            model.geom_rgba[fan_gid, 3] = 0.25 if active_arr[fi] else 0.0
        mujoco.mj_forward(model, data)

        bx, by, lv = float(state_arr[fi, 0]), float(state_arr[fi, 1]), float(state_arr[fi, 7])
        tp = tcp_arr[fi, :3]
        sub = PHASE_LABELS.get(phases[fi], phases[fi])

        # Golden 6-cam
        g_tiles = []
        for idx, (cname, cam) in enumerate(make_golden_6cam(bx, by, lv, tp, plan["wall_x"])):
            renderer.update_scene(data, camera=cam, scene_option=opt)
            rgb = renderer.render()
            g_tiles.append(_draw_label(rgb, cname, sub if idx == 0 else ""))
        g_grid = _compose_grid(g_tiles)

        # Colleague 5-cam + info tile
        c_tiles = []
        for idx, (cname, cam) in enumerate(make_colleague_5cam(bx, by, lv, tp, plan["wall_x"])):
            renderer.update_scene(data, camera=cam, scene_option=opt)
            rgb = renderer.render()
            c_tiles.append(_draw_label(rgb, cname, sub if idx == 0 else ""))
        c_tiles.append(colleague_info_tile)
        c_grid = _compose_grid(c_tiles)
        return g_grid, c_grid

    # Save mid-spray contact sheet (bay1_upper so lift height is showcased cleanly)
    mid_idxs = [i for i, p in enumerate(phases) if p == "bay1_upper"]
    check_fi = mid_idxs[len(mid_idxs) // 2] if mid_idxs else n_frames // 3
    g_sheet, c_sheet = _render_frame_pair(check_fi)
    Image.fromarray(g_sheet).save(GOLDEN_SHEET)
    Image.fromarray(c_sheet).save(COLLEAGUE_SHEET)
    print(f"[check] Saved sheets at frame {check_fi} ({phases[check_fi]}):")
    print(f"  {GOLDEN_SHEET}")
    print(f"  {COLLEAGUE_SHEET}")

    if args.check_only:
        renderer.close()
        return

    print(f"[2/3] Rendering both full {plan['duration_sec']:.1f}s 1920x720@30fps comparison videos ...")
    w_golden = FFmpegPipeWriter(GOLDEN_MP4, GRID_W, GRID_H, fps=FPS, is_depth=False, encoder=args.encoder, crf_or_cq=22)
    w_colleague = FFmpegPipeWriter(COLLEAGUE_MP4, GRID_W, GRID_H, fps=FPS, is_depth=False, encoder=args.encoder, crf_or_cq=22)

    t0 = time.perf_counter()
    for fi in tqdm(range(n_frames), desc="Rendering both layouts", unit="step"):
        g_grid, c_grid = _render_frame_pair(fi)
        w_golden.write(g_grid)
        w_colleague.write(c_grid)

    w_golden.close()
    w_colleague.close()
    renderer.close()
    dt = time.perf_counter() - t0
    print(f"[3/3] DONE in {dt:.1f}s ({n_frames/dt:.1f} steps/s):")
    print(f"  Golden 6-cam:    {GOLDEN_MP4} ({GOLDEN_MP4.stat().st_size/1024/1024:.2f} MB)")
    print(f"  Colleague 5-cam: {COLLEAGUE_MP4} ({COLLEAGUE_MP4.stat().st_size/1024/1024:.2f} MB)")


if __name__ == "__main__":
    main()
