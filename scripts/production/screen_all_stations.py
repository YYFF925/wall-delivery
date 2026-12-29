#!/usr/bin/env python3
"""Step 2: Screen all 87 candidate 3.15 m wall stations across ALL bay positions and
ALL 6 camera sightlines (start/mid/end), then render a crisp 6-camera 3x2 contact sheet
for every script-passing station for AI & human visual audit.
"""

from __future__ import annotations

import json
import math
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
    WallFrame,
    _quat_from_yaw,
    _R_local_pitch_yaw,
    _solve_ik,
    build_production_model,
    load_robot_profile,
    load_wall_stations,
    make_6_cameras_and_poses,
)

OUT_DIR = ROOT / "outputs" / "station_review"
THUMBS_DIR = OUT_DIR / "thumbs"


def _full_wall_layout(width_m: float, bay_width: float = 0.78, target_step: float = 0.71) -> tuple[int, float, float]:
    n_bays = max(2, int(math.ceil(max(0.01, width_m - bay_width) / target_step)) + 1)
    bay_step = (width_m - bay_width) / max(1, n_bays - 1)
    if bay_step > 0.76:
        n_bays += 1
        bay_step = (width_m - bay_width) / max(1, n_bays - 1)
    # Estimate full-wall single-stream duration at ~0.15 m/s average speed
    # Per bay: 5.5 cols * 2.6m / 0.15 m/s ~= 95s spray + ~28s lift/step/crab ~= 123s
    est_sim_sec = n_bays * 123.0
    return n_bays, bay_step, est_sim_sec


def _check_all_bays_and_cams(
    scene_model: mujoco.MjModel,
    scene_data: mujoco.MjData,
    wall: WallFrame,
    n_bays: int,
    bay_step: float,
    bay_width: float = 0.78,
    standoff: float = 1.42,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    geomgroup = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
    geomid = np.array([-1], dtype=np.int32)
    zero_jitter = {k: np.zeros(6) for k in ("LeftCamera", "RightCamera", "BackCamera", "TopCamera")}

    bay_us = [0.5 * bay_width + bi * bay_step for bi in range(n_bays)]
    check_bays = sorted({0, len(bay_us) // 2, len(bay_us) - 1})
    work_u_center = 0.5 * wall.width_m

    # Check forward & floor clearance at every bay
    for bi, bu in enumerate(bay_us):
        bp = wall.to_world(standoff, bu, 0.0)
        # Forward ray from robot base zone toward wall should hit at ~standoff
        for z in (0.45, 1.45, 2.45):
            pt = bp + np.array([0.0, 0.0, z])
            dist = float(mujoco.mj_ray(scene_model, scene_data, pt, -wall.normal, geomgroup, 1, -1, geomid))
            if dist < standoff - 0.18 or dist > standoff + 0.18:
                reasons.append(f"bay{bi+1}_wall_hit({dist:.2f}m@z{z})")
                break
        # Check lateral clearance (robot width ~0.82m) behind robot
        dist_back = float(mujoco.mj_ray(scene_model, scene_data, bp + np.array([0.0, 0.0, 1.2]), wall.normal, geomgroup, 1, -1, geomid))
        if 0.0 <= dist_back < 1.35:
            reasons.append(f"bay{bi+1}_tight_back({dist_back:.2f}m)")

    # Check 6-camera sightlines at start, mid, end bays
    occ_cams: set[str] = set()
    for bi in check_bays:
        bu = bay_us[bi]
        bp = wall.to_world(standoff, bu, 0.0)
        tcp = wall.to_world(0.25, bu, 1.55)
        _, poses = make_6_cameras_and_poses(wall, bu, 0.45, tcp, zero_jitter, standoff, work_u_center)
        for cname, p7 in poses.items():
            eye = p7[:3].astype(np.float64)
            tgt = tcp if cname == "WristCamera" else (bp + np.array([0.0, 0.0, 1.30]))
            ray = tgt - eye
            dist_tgt = float(np.linalg.norm(ray))
            if dist_tgt < 0.2:
                occ_cams.add(f"{cname}@b{bi+1}")
                continue
            hit = float(mujoco.mj_ray(scene_model, scene_data, eye, ray / dist_tgt, geomgroup, 1, -1, geomid))
            if 0.0 <= hit < dist_tgt - 0.55:
                if int(geomid[0]) >= 0 and int(scene_model.geom_bodyid[int(geomid[0])]) == 0:
                    occ_cams.add(f"{cname}@b{bi+1}")
    if occ_cams:
        reasons.append("cam_occ(" + ",".join(sorted(occ_cams)) + ")")
    return len(reasons) == 0, reasons


def _render_station_6cam(profile: dict, wall: WallFrame, n_bays: int, est_sim_min: float, out_jpg: Path) -> None:
    tmp_obj = OUT_DIR / f"_tmp_canvas_{wall.station_id}.obj"
    # Render crisp 480x270 per camera -> 1440x540 3x2 sheet (exact 16:9 tiles!)
    p_copy = dict(profile)
    p_copy["video_width"] = 480
    p_copy["video_height"] = 270
    model = build_production_model(p_copy, wall, tmp_obj, seed=42, tex_w=512, tex_h=256, fov_deg=52.0)
    data = mujoco.MjData(model)

    standoff = 1.42
    bu = 0.5 * wall.width_m
    lift = 0.45
    yaw = math.atan2(wall.normal[1], wall.normal[0])
    fb_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint")])
    lift_qadr = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "lift_joint")])
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "spray_tcp")
    arm_qadr, arm_dadr, arm_ranges = [], [], []
    for i in range(1, 7):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"arm_j{i}")
        arm_qadr.append(int(model.jnt_qposadr[jid]))
        arm_dadr.append(int(model.jnt_dofadr[jid]))
        arm_ranges.append(model.jnt_range[jid])
    data.qpos[fb_qadr : fb_qadr + 3] = wall.to_world(standoff, bu, 0.0)
    data.qpos[fb_qadr + 3 : fb_qadr + 7] = _quat_from_yaw(yaw)
    data.qpos[lift_qadr] = lift
    tgt = wall.to_world(0.25, bu, 1.55)
    tgt_R = wall.R_wall_to_world @ _R_local_pitch_yaw(0.0, 0.0)
    q_init = np.array([0.0, 0.15, -0.25, 0.10, 0.0, 0.0], dtype=np.float64)
    _solve_ik(model, data, site_id, arm_qadr, arm_dadr, np.asarray(arm_ranges), tgt, tgt_R, q_init, max_iters=50)
    tcp_pos = data.site_xpos[site_id].copy()

    # Paint left half of the wall to preview full-wall coverage vs raw putty
    pw = DynamicPaintWall3D(model, wall.width_m, float(profile["wall_height"]), 0.16, seed=42)
    pw.current[:, : pw.w // 2, :] = pw.painted[:, : pw.w // 2, :]
    pw.dirty = True

    renderer = mujoco.Renderer(model, height=270, width=480, max_geom=8000)
    gl_backend.make_context_current(renderer)
    pw.upload_if_dirty(renderer._mjr_context)
    opt = mujoco.MjvOption()
    opt.geomgroup[0] = 1
    opt.geomgroup[1] = 1
    opt.geomgroup[2] = 1
    opt.geomgroup[3] = 0

    zero_jitter = {k: np.zeros(6) for k in ("LeftCamera", "RightCamera", "BackCamera", "TopCamera")}
    cams, _ = make_6_cameras_and_poses(wall, bu, lift, tcp_pos, zero_jitter, standoff, bu)
    tiles = []
    for cname, cam in cams:
        renderer.update_scene(data, camera=cam, scene_option=opt)
        img = renderer.render().copy()
        cv2.rectangle(img, (4, 4), (4 + len(cname) * 9 + 12, 26), (12, 16, 20), -1)
        cv2.putText(img, cname, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 248, 252), 1, cv2.LINE_AA)
        tiles.append(img)
    renderer.close()
    tmp_obj.unlink(missing_ok=True)

    # Header bar + 3x2 grid
    hdr = np.full((34, 1440, 3), (20, 26, 34), dtype=np.uint8)
    title = f"{wall.station_id} | w={wall.width_m:.2f}m | bays={n_bays} | est={est_sim_min:.1f}min (6cam={est_sim_min*6/60:.2f}h) | n={wall.normal.astype(int).tolist()} | orig={[round(x,2) for x in wall.origin.tolist()]}"
    cv2.putText(hdr, title, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (120, 230, 170), 1, cv2.LINE_AA)
    row1 = np.concatenate(tiles[:3], axis=1)
    row2 = np.concatenate(tiles[3:6], axis=1)
    sheet = np.concatenate([hdr, row1, row2], axis=0)
    Image.fromarray(sheet).save(out_jpg, quality=88)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    THUMBS_DIR.mkdir(parents=True, exist_ok=True)
    for old in OUT_DIR.glob("batch_*.png"):
        old.unlink()

    profile = load_robot_profile()
    stations = load_wall_stations()
    raw_catalog = {x["station_id"]: x for x in json.loads((ROOT / "configs" / "wall_stations_3m2.json").read_text(encoding="utf-8"))}
    max_w = float(profile.get("full_wall_max_width_m", 5.5))

    scene_model = mujoco.MjModel.from_xml_path(str(ROOT / profile["scene_xml"]))
    scene_data = mujoco.MjData(scene_model)
    mujoco.mj_forward(scene_model, scene_data)

    results = []
    passed_sheets: list[Path] = []
    for w in stations:
        n_bays, bay_step, est_sim_sec = _full_wall_layout(w.width_m, float(profile["bay_width"]))
        reasons = []
        if w.width_m > max_w:
            reasons.append(f"too_wide({w.width_m:.2f}m>{max_w}m)")
        ok_geom, geom_reasons = _check_all_bays_and_cams(scene_model, scene_data, w, n_bays, bay_step, float(profile["bay_width"]))
        reasons.extend(geom_reasons)
        passed = len(reasons) == 0
        raw = raw_catalog[w.station_id]
        rec = {
            **raw,
            "full_bays": n_bays,
            "bay_step_m": round(bay_step, 4),
            "est_sim_min": round(est_sim_sec / 60.0, 2),
            "est_cam_hours": round(est_sim_sec * 6.0 / 3600.0, 4),
            "script_passed": passed,
            "script_reasons": reasons,
        }
        if passed:
            thumb_path = THUMBS_DIR / f"6cam_{w.station_id}.jpg"
            _render_station_6cam(profile, w, n_bays, est_sim_sec / 60.0, thumb_path)
            rec["thumb_rel"] = str(thumb_path.relative_to(ROOT)).replace("\\", "/")
            passed_sheets.append(thumb_path)
            print(f"[PASS] {w.station_id} | {raw['mesh']:14s} {raw['normal_label']} w={w.width_m:.2f}m bays={n_bays} est={rec['est_sim_min']:.1f}m", flush=True)
        else:
            print(f"[DROP] {w.station_id} | {raw['mesh']:14s} {raw['normal_label']} w={w.width_m:.2f}m -> {'; '.join(reasons)}", flush=True)
        results.append(rec)

    (OUT_DIR / "script_screen_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    # Pack 4 station sheets vertically per batch PNG for fast high-res AI visual audit
    per_batch = 4
    batch_files = []
    for bi in range(0, len(passed_sheets), per_batch):
        chunk = [np.asarray(Image.open(p)) for p in passed_sheets[bi : bi + per_batch]]
        sep = np.full((8, chunk[0].shape[1], 3), (45, 55, 70), dtype=np.uint8)
        rows = []
        for idx, arr in enumerate(chunk):
            if idx > 0:
                rows.append(sep)
            rows.append(arr)
        bp = OUT_DIR / f"batch_{bi // per_batch + 1:02d}.png"
        Image.fromarray(np.concatenate(rows, axis=0)).save(bp)
        batch_files.append(str(bp.name))

    print(f"\n=== SCRIPT SCREENING DONE ===")
    print(f"  Passed: {len(passed_sheets)} / {len(stations)}")
    print(f"  Review batches ({len(batch_files)}): {', '.join(batch_files)}")


if __name__ == "__main__":
    main()