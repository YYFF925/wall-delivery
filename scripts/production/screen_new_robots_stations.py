#!/usr/bin/env python3
"""Parallel 73-station layered ConvexHull safety-gate screening for the two new robots.

Reads frozen `configs/approved_stations_3m2.json` and writes:
  - configs/approved_stations_sander_3m2.json
  - configs/approved_stations_putty_3m2.json
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

PROD_DIR = Path(__file__).resolve().parent
ROOT = PROD_DIR.parents[1]
for _p in (str(PROD_DIR), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from vertical_spray_planner import load_robot_profile, load_wall_stations
from wall_process_planners import plan_safe_process_episode


def _check_one(args: tuple[str, dict, int]) -> dict:
    profile_path, raw_st, seed = args
    profile = load_robot_profile(Path(profile_path))
    from vertical_spray_planner import WallFrame
    import numpy as np

    wall = WallFrame(
        station_id=raw_st["station_id"],
        origin=np.asarray(raw_st["origin"], dtype=np.float64),
        normal=np.asarray(raw_st["normal"], dtype=np.float64),
        tangent=np.asarray(raw_st["tangent"], dtype=np.float64),
        width_m=float(raw_st["width_m"]),
        height_m=float(raw_st["height_m"]),
        is_left_corner=bool(raw_st.get("is_left_corner", False)),
        is_right_corner=bool(raw_st.get("is_right_corner", False)),
    )
    with tempfile.TemporaryDirectory() as td:
        try:
            _, plan, rep = plan_safe_process_episode(profile, wall, base_seed=seed, work_dir=Path(td), smoke_mode=False, full_wall=True)
            return {
                "station_id": wall.station_id,
                "passed": True,
                "raw": raw_st,
                "duration_sec": plan["duration_sec"],
                "min_self_mm": rep["min_self_clearance_mm"],
                "min_arm_wall_mm": rep["min_arm_wall_clearance_mm"],
                "min_tool_wall_mm": rep["min_tool_wall_clearance_mm"],
                "min_side_mm": rep["min_side_wall_mm"],
                "max_jstep_deg": rep["max_joint_step_deg"],
                "ik_pos_max_mm": rep["ik_pos_err_max_mm"],
                "attempt": rep["attempt"],
            }
        except Exception as e:
            return {
                "station_id": wall.station_id,
                "passed": False,
                "reason": str(e)[:260],
            }


def screen_robot(profile_path: Path, src_stations_path: Path, out_path: Path, max_workers: int = 8) -> dict:
    t0 = time.perf_counter()
    raw_stations = json.loads(src_stations_path.read_text(encoding="utf-8"))
    print("=" * 72)
    print(f"[SCREEN] {profile_path.name} over {len(raw_stations)} golden stations (workers={max_workers})")
    tasks = [(str(profile_path), raw, 20261228 + i * 31) for i, raw in enumerate(raw_stations)]
    results: list[dict] = []
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_check_one, t) for t in tasks]
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            if not r["passed"]:
                print(f"  [REJECT] {r['station_id']}: {r['reason']}")
    by_id = {r["station_id"]: r for r in results}
    passed_list = [by_id[s["station_id"]] for s in raw_stations if by_id[s["station_id"]]["passed"]]
    rejected_list = [by_id[s["station_id"]] for s in raw_stations if not by_id[s["station_id"]]["passed"]]

    out_stations = [r["raw"] for r in passed_list]
    out_path.write_text(json.dumps(out_stations, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "profile": profile_path.name,
        "total": len(raw_stations),
        "passed": len(passed_list),
        "rejected": len(rejected_list),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "min_self_mm": min((r["min_self_mm"] for r in passed_list), default=None),
        "min_arm_wall_mm": min((r["min_arm_wall_mm"] for r in passed_list), default=None),
        "min_tool_wall_mm": min((r["min_tool_wall_mm"] for r in passed_list), default=None),
        "min_side_mm": min((r["min_side_mm"] for r in passed_list), default=None),
        "max_jstep_deg": max((r["max_jstep_deg"] for r in passed_list), default=None),
        "max_ik_pos_mm": max((r["ik_pos_max_mm"] for r in passed_list), default=None),
        "rejected_ids": [r["station_id"] for r in rejected_list],
        "out_file": str(out_path),
    }
    print(f"  [SUMMARY] {json.dumps(summary, ensure_ascii=False)}")
    return summary


def main() -> None:
    src = ROOT / "configs" / "approved_stations_3m2.json"
    s1 = screen_robot(
        ROOT / "configs" / "robots" / "robot_01_sander.yaml",
        src,
        ROOT / "configs" / "approved_stations_sander_3m2.json",
        max_workers=12,
    )
    s2 = screen_robot(
        ROOT / "configs" / "robots" / "robot_03_putty_spray.yaml",
        src,
        ROOT / "configs" / "approved_stations_putty_3m2.json",
        max_workers=12,
    )
    report_path = ROOT / "outputs" / "poc" / "new_robots_station_screen.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps({"sander": s1, "putty": s2}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved report: {report_path}")


if __name__ == "__main__":
    main()
