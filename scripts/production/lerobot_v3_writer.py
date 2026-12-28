#!/usr/bin/env python3
"""Per-episode LeRobot v3.0-compatible atomic writer & QC validator.

Matches colleague `datasetTest1.zip` schema 1-to-1:
  - observation.state: float32[11]
  - action:            float32[11]
  - observation.camera_pose.<Cam>: float32[7] for each of 6 independent cameras
  - timestamp (float32), frame_index (int64), episode_index (int64), index (int64), task_index (int64)
  - 6 separate 1280x720 @ 30fps H.264 yuv420p MP4s (NO depth maps!)
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def compute_array_stats(arr: np.ndarray) -> dict:
    """Compute min, max, mean, std, count, q01, q10, q50, q90, q99 along axis 0."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    n = int(a.shape[0])
    qs = np.quantile(a, [0.01, 0.10, 0.50, 0.90, 0.99], axis=0)
    return {
        "min": a.min(axis=0).tolist(),
        "max": a.max(axis=0).tolist(),
        "mean": a.mean(axis=0).tolist(),
        "std": a.std(axis=0).tolist(),
        "count": [n],
        "q01": qs[0].tolist(),
        "q10": qs[1].tolist(),
        "q50": qs[2].tolist(),
        "q90": qs[3].tolist(),
        "q99": qs[4].tolist(),
    }


def write_episode_parquet(
    out_path: Path,
    obs_state: np.ndarray,
    action: np.ndarray,
    camera_poses: dict[str, np.ndarray],
    cameras: list[str],
    fps: int = 30,
    episode_index: int = 0,
    start_global_index: int = 0,
    task_index: int = 0,
) -> None:
    n = int(obs_state.shape[0])
    fields = [
        ("observation.state", pa.FixedSizeListArray.from_arrays(pa.array(obs_state.astype(np.float32).ravel(), type=pa.float32()), 11)),
        ("action", pa.FixedSizeListArray.from_arrays(pa.array(action.astype(np.float32).ravel(), type=pa.float32()), 11)),
    ]
    for cname in cameras:
        p = np.asarray(camera_poses[cname], dtype=np.float32)
        fields.append((f"observation.camera_pose.{cname}", pa.FixedSizeListArray.from_arrays(pa.array(p.ravel(), type=pa.float32()), 7)))
    ts = (np.arange(n, dtype=np.float32) / float(fps))
    fields.append(("timestamp", pa.array(ts, type=pa.float32())))
    fields.append(("frame_index", pa.array(np.arange(n, dtype=np.int64), type=pa.int64())))
    fields.append(("episode_index", pa.array(np.full(n, episode_index, dtype=np.int64), type=pa.int64())))
    fields.append(("index", pa.array(np.arange(start_global_index, start_global_index + n, dtype=np.int64), type=pa.int64())))
    fields.append(("task_index", pa.array(np.full(n, task_index, dtype=np.int64), type=pa.int64())))

    names = [k for k, _ in fields]
    arrays = [v for _, v in fields]
    table = pa.Table.from_arrays(arrays, names=names)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, out_path, compression="snappy")


def probe_mp4(path: Path) -> dict:
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate,nb_frames,codec_name,pix_fmt,duration",
        "-of", "json", str(path),
    ]
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, creationflags=creationflags)
    except FileNotFoundError as e:
        raise RuntimeError(
            "ffprobe not found in PATH. Install FFmpeg (including ffprobe) and ensure it is on PATH."
        ) from e
    streams = json.loads(out).get("streams", [])
    if not streams:
        raise RuntimeError(f"No video stream in {path}")
    return streams[0]


def verify_episode_outputs(
    ep_dir: Path,
    cameras: list[str],
    expected_frames: int,
    expected_w: int,
    expected_h: int,
    expected_fps: int,
) -> dict:
    """Strictly verify parquet integrity (zero NaN/Inf) and all 6 independent MP4 streams."""
    pq_path = ep_dir / "data.parquet"
    t = pq.read_table(pq_path)
    if t.num_rows != expected_frames:
        raise RuntimeError(f"Parquet row count {t.num_rows} != expected {expected_frames}")
    for col in t.column_names:
        if col.startswith(("observation.", "action", "timestamp")):
            arr = t[col].combine_chunks()
            if pa.types.is_fixed_size_list(arr.type):
                vals = arr.values.to_numpy(zero_copy_only=False)
            else:
                vals = arr.to_numpy(zero_copy_only=False)
            if not np.isfinite(vals).all():
                raise RuntimeError(f"NaN/Inf detected in parquet column {col}")

    video_checks = {}
    for cname in cameras:
        mp4 = ep_dir / "videos" / f"{cname}.mp4"
        if not mp4.exists():
            raise RuntimeError(f"Missing video: {mp4}")
        info = probe_mp4(mp4)
        w = int(info["width"])
        h = int(info["height"])
        nf = int(info.get("nb_frames", 0))
        fr = info["r_frame_rate"]
        ok = (w == expected_w and h == expected_h and nf == expected_frames and fr == f"{expected_fps}/1")
        if not ok:
            raise RuntimeError(f"MP4 QC failed for {mp4.name}: {info}")
        video_checks[cname] = {
            "width": w,
            "height": h,
            "nb_frames": nf,
            "fps": fr,
            "codec": info.get("codec_name"),
            "pix_fmt": info.get("pix_fmt"),
            "size_bytes": mp4.stat().st_size,
            "duration_sec": float(info.get("duration", expected_frames / expected_fps)),
        }
    return {"parquet_rows": t.num_rows, "videos": video_checks, "passed": True}


class RunningImageStats:
    """Lightweight streaming per-channel RGB mean/std/min/max/quantiles (sampled)."""

    def __init__(self, cameras: list[str]) -> None:
        self.samples: dict[str, list[np.ndarray]] = {c: [] for c in cameras}

    def observe(self, cname: str, rgb: np.ndarray, stride: int = 32) -> None:
        # Subsample 20x40 pixels normalized to [0,1] matching LeRobot v3 image stats
        sub = rgb[::stride, ::stride, :].reshape(-1, 3).astype(np.float32) / 255.0
        self.samples[cname].append(sub)

    def finalize(self) -> dict[str, dict]:
        out = {}
        for cname, chunks in self.samples.items():
            if not chunks:
                continue
            arr = np.concatenate(chunks, axis=0)
            n = len(chunks)
            qs = np.quantile(arr, [0.01, 0.10, 0.50, 0.90, 0.99], axis=0)
            def _chw(v):
                return [[[float(v[0])]], [[float(v[1])]], [[float(v[2])]]]
            out[cname] = {
                "min": _chw(arr.min(axis=0)),
                "max": _chw(arr.max(axis=0)),
                "mean": _chw(arr.mean(axis=0)),
                "std": _chw(arr.std(axis=0)),
                "count": [n],
                "q01": _chw(qs[0]),
                "q10": _chw(qs[1]),
                "q50": _chw(qs[2]),
                "q90": _chw(qs[3]),
                "q99": _chw(qs[4]),
            }
        return out
