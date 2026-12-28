#!/usr/bin/env python3
"""Validate a LeRobot v3.0 dataset directory: schema, NaNs, stats, and exact CFR video frame parity."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

_SCRIPTS_DIR = Path(__file__).resolve().parent
_PROD_DIR = _SCRIPTS_DIR / "production"
for _p in (str(_PROD_DIR), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import platform_hw

import numpy as np
import pyarrow.parquet as pq


def _probe_video(mp4_path: Path) -> dict[str, object]:
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        raise FileNotFoundError(
            "ffprobe not found on PATH. Install ffmpeg/ffprobe "
            "(e.g. apt install ffmpeg, brew install ffmpeg, or winget install Gyan.FFmpeg)."
        )
    cmd = [
        ffprobe_bin, "-v", "error", "-select_streams", "v:0",
        "-count_packets",
        "-show_entries", "stream=codec_name,width,height,r_frame_rate,nb_read_packets",
        "-of", "json",
        str(mp4_path),
    ]
    out = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=True,
        creationflags=platform_hw.subprocess_creationflags(),
    )
    stream = json.loads(out.stdout)["streams"][0]
    return {
        "codec": stream.get("codec_name"),
        "width": int(stream.get("width", 0)),
        "height": int(stream.get("height", 0)),
        "r_frame_rate": stream.get("r_frame_rate"),
        "frames": int(stream.get("nb_read_packets", 0)),
    }


def validate(dataset_dir: Path) -> bool:
    errors: list[str] = []
    print(f"[validate] Checking {dataset_dir}")

    required = [
        dataset_dir / "data" / "chunk-000" / "file-000.parquet",
        dataset_dir / "meta" / "info.json",
        dataset_dir / "meta" / "stats.json",
        dataset_dir / "meta" / "tasks.parquet",
        dataset_dir / "meta" / "episodes" / "chunk-000" / "file-000.parquet",
    ]
    for p in required:
        if not p.exists():
            errors.append(f"Missing required file: {p}")

    if errors:
        for e in errors:
            print("  ERROR:", e)
        return False

    info = json.loads((dataset_dir / "meta" / "info.json").read_text(encoding="utf-8"))
    stats = json.loads((dataset_dir / "meta" / "stats.json").read_text(encoding="utf-8"))
    data_tbl = pq.read_table(dataset_dir / "data" / "chunk-000" / "file-000.parquet")
    ep_tbl = pq.read_table(dataset_dir / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    task_tbl = pq.read_table(dataset_dir / "meta" / "tasks.parquet")

    n_rows = data_tbl.num_rows
    expected_frames = int(info["total_frames"])
    fps = int(info["fps"])
    print(f"  codebase_version={info['codebase_version']} fps={fps} parquet_rows={n_rows} info_total_frames={expected_frames}")
    print(f"  episodes_rows={ep_tbl.num_rows} tasks_rows={task_tbl.num_rows}")

    if n_rows != expected_frames:
        errors.append(f"Row mismatch: parquet={n_rows} != info.json={expected_frames}")

    # Check numeric columns for NaN/Inf
    for col in ("observation.state", "action", "observation.tcp_pose"):
        arr = np.array(data_tbl[col].to_pylist(), dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            errors.append(f"Non-finite values found in {col}")
        # Check stats.json parity on min/max
        st_min = np.array(stats[col]["min"], dtype=np.float64)
        st_max = np.array(stats[col]["max"], dtype=np.float64)
        if np.max(np.abs(arr.min(axis=0) - st_min)) > 1e-4 or np.max(np.abs(arr.max(axis=0) - st_max)) > 1e-4:
            errors.append(f"stats.json min/max mismatch for {col}")

    # Check every video feature declared in info.json
    video_keys = [k for k, v in info["features"].items() if v.get("dtype") == "video"]
    print(f"  Checking {len(video_keys)} video streams ...")
    for key in sorted(video_keys):
        vpath = dataset_dir / "videos" / key / "chunk-000" / "file-000.mp4"
        if not vpath.exists():
            errors.append(f"Missing video: {vpath}")
            continue
        try:
            meta = _probe_video(vpath)
        except FileNotFoundError as exc:
            errors.append(str(exc))
            print(f"    [FAIL] {key}: {exc}")
            break
        size_mb = vpath.stat().st_size / (1024 ** 2)
        ok = (
            meta["width"] == info["features"][key]["info"]["video.width"]
            and meta["height"] == info["features"][key]["info"]["video.height"]
            and meta["r_frame_rate"] == f"{fps}/1"
            and meta["frames"] == n_rows
        )
        mark = "OK" if ok else "FAIL"
        print(f"    [{mark}] {key:40s} {meta['width']}x{meta['height']} {meta['r_frame_rate']} frames={meta['frames']} ({size_mb:.2f} MB)")
        if not ok:
            errors.append(f"Video check failed for {key}: {meta} (expected frames={n_rows})")

    if errors:
        print("[validate] FAILED:")
        for e in errors:
            print("  -", e)
        return False
    print("[validate] ALL CHECKS PASSED (100% frame parity, zero NaNs, valid LeRobot v3.0).")
    return True


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent.parent / "outputs" / "poc" / "lerobot_v3_demo"
    ok = validate(target)
    raise SystemExit(0 if ok else 1)
