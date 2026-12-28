#!/usr/bin/env python3
"""Step 4: Run full-wall multi-bay kinematics & 4-layer zero-collision safety gate
(including 3-checkpoint 6-camera raycast occlusion) on every AI-approved station,
using 4 parallel worker processes.

Outputs:
  - configs/candidate_golden_stations_3m2.json
  - outputs/station_review/full_wall_gate_results.json
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

PROD_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = PROD_DIR.parent
ROOT = SCRIPTS_DIR.parent
for _p in (str(PROD_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from vertical_spray_planner import (
    BASE_INSET_L,
    BASE_INSET_R,
    TCP_INSET_L,
    TCP_INSET_R,
    WallFrame,
    load_robot_profile,
    plan_safe_vertical_episode,
)

import numpy as np

OUT_DIR = ROOT / "outputs" / "station_review"
WORK_DIR = OUT_DIR / "_gate_tmp"
GOLDEN_JSON = ROOT / "configs" / "candidate_golden_stations_3m2.json"


def _verify_one(item: dict) -> dict:
    for _p in (str(PROD_DIR), str(SCRIPTS_DIR)):
        if _p not in sys.path:
            sys.path.insert(0, _p)
    prof = load_robot_profile()
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    w = WallFrame(
        station_id=item["station_id"],
        origin=np.asarray(item["origin"], dtype=np.float64),
        normal=np.asarray(item["normal"], dtype=np.float64),
        tangent=np.asarray(item["tangent"], dtype=np.float64),
        width_m=float(item["width_m"]),
        height_m=float(item["height_m"]),
        is_left_corner=bool(item.get("is_left_corner", False)),
        is_right_corner=bool(item.get("is_right_corner", False)),
    )
    seed = 7000 + int(item["station_id"][1:]) * 17
    t0 = time.perf_counter()
    try:
        # Use smoke_mode=False & full_wall=True to test COMPLETE corner-to-corner multi-bay job!
        _, plan, report = plan_safe_vertical_episode(prof, w, base_seed=seed, work_dir=WORK_DIR, smoke_mode=False, full_wall=True)
        # Clean temp canvas obj
        for f in WORK_DIR.glob(f"_canvas_{w.station_id}_*.obj"):
            f.unlink(missing_ok=True)
        return {
            **item,
            "gate_passed": True,
            "gate_attempt": int(report["attempt"]),
            "gate_elapsed_s": round(time.perf_counter() - t0, 1),
            "verified_bays": int(plan["n_bays"]),
            "verified_cols": int(plan["n_cols"]),
            "verified_frames": int(plan["num_frames"]),
            "verified_dur_min": round(float(plan["duration_sec"]) / 60.0, 2),
            "verified_cam_hours": round(float(plan["duration_sec"]) * 6.0 / 3600.0, 4),
            "min_self_mm": report["min_self_clearance_mm"],
            "min_wall_mm": report["min_wall_clearance_mm"],
            "min_side_wall_mm": report["min_side_wall_mm"],
            "worst_side_body": report["worst_side_body"],
            "worst_side_ph": report["worst_side_ph"],
            "worst_side_fi": report["worst_side_fi"],
            "audit_step": report["audit_step"],
            "min_wrist_chassis_mm": report["min_wrist_chassis_mm"],
            "wrist_in_chassis_frames": report["wrist_in_chassis_frames"],
            "clear_L_m": report["clear_L_m"],
            "clear_R_m": report["clear_R_m"],
            "flush_L": bool(report["clear_L_m"] < 0.22),
            "flush_R": bool(report["clear_R_m"] < 0.30),
            "min_arm_floor_mm": report["min_arm_floor_mm"],
            "max_z_m": report["max_z_m"],
            "max_jstep_deg": report["max_joint_step_deg"],
            "ik_max_mm": report["ik_pos_err_max_mm"],
            "occluded_cameras": report["occluded_cameras"],
        }
    except Exception as e:
        for f in WORK_DIR.glob(f"_canvas_{w.station_id}_*.obj"):
            f.unlink(missing_ok=True)
        return {
            **item,
            "gate_passed": False,
            "gate_elapsed_s": round(time.perf_counter() - t0, 1),
            "gate_error": str(e)[:300],
        }


def main() -> None:
    screen = json.loads((OUT_DIR / "script_screen_results.json").read_text(encoding="utf-8"))
    ai_dec = json.loads((OUT_DIR / "ai_audit_decisions.json").read_text(encoding="utf-8"))
    ai_map = {d["station_id"]: d for d in ai_dec}

    targets = []
    for rec in screen:
        sid = rec["station_id"]
        if rec.get("script_passed") and ai_map.get(sid, {}).get("decision") == "AI_PASS":
            rec["ai_decision"] = "AI_PASS"
            rec["ai_note"] = ai_map[sid].get("note", "")
            targets.append(rec)

    print(f"Verifying {len(targets)} AI_PASS stations with FULL-WALL multi-bay kinematics gate (12 workers) ...", flush=True)
    t0 = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(_verify_one, item): item["station_id"] for item in targets}
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            if res["gate_passed"]:
                print(
                    f"[PASS] {res['station_id']} att={res['gate_attempt']} bays={res['verified_bays']} "
                    f"dur={res['verified_dur_min']:.1f}m self={res['min_self_mm']:.1f}mm "
                    f"wall={res['min_wall_mm']:.1f}mm side={res['min_side_wall_mm']:.1f}mm({res['worst_side_ph']}) "
                    f"wrist={res['min_wrist_chassis_mm']:.0f}mm({res['wrist_in_chassis_frames']}f) "
                    f"jstep={res['max_jstep_deg']:.2f}deg ik={res['ik_max_mm']:.2f}mm",
                    flush=True,
                )
            else:
                print(f"[FAIL] {res['station_id']} -> {res['gate_error']}", flush=True)

    results.sort(key=lambda x: x["station_id"])
    (OUT_DIR / "full_wall_gate_results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    golden = [r for r in results if r["gate_passed"]]
    GOLDEN_JSON.write_text(json.dumps(golden, indent=2, ensure_ascii=False), encoding="utf-8")
    # Clean empty temp dir
    try:
        WORK_DIR.rmdir()
    except Exception:
        pass

    tot_cam_h = sum(float(r["verified_cam_hours"]) for r in golden)
    by_norm: dict[str, int] = {}
    for r in golden:
        by_norm[r["normal_label"]] = by_norm.get(r["normal_label"], 0) + 1
    print(f"\n=== FULL-WALL GATE COMPLETE in {time.perf_counter() - t0:.1f}s ===")
    print(f"  Golden passed: {len(golden)} / {len(targets)}")
    print(f"  By normal: {by_norm}")
    print(f"  Sum of 1 full pass over all golden walls: {tot_cam_h:.2f} camera-hours")
    print(f"  Saved: {GOLDEN_JSON}")


if __name__ == "__main__":
    main()