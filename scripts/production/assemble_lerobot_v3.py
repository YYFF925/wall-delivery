#!/usr/bin/env python3
"""Merge validated per-episode `ep_*_DONE` folders (from 1 or 8 PCs) into a single
strict LeRobot v3.0 dataset matching colleague `datasetTest1.zip`:
  - Lossless ffmpeg stream-copy concatenation into ~200 MB MP4 chunks per camera
  - ~100 MB parquet chunks with continuous global `index` & `episode_index`
  - `meta/info.json` (`v3.0`, `splits`, `video.is_depth_map: false`, 6 independent RGB cameras)
  - `meta/tasks.parquet`
  - `meta/stats.json` (with min/max/mean/std/count/q01/q10/q50/q90/q99)
  - `meta/episodes/chunk-000/file-000.parquet` (with per-episode video timestamps & `stats/*` cols)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from lerobot_v3_writer import compute_array_stats, probe_mp4


def _concat_mp4s(inputs: list[Path], out_mp4: Path, fps: int = 30) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if len(inputs) == 1:
        shutil.copy2(inputs[0], out_mp4)
        return
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    list_file = out_mp4.with_suffix(".concat.txt")
    lines = ["file '" + str(p.resolve()).replace("\\", "/").replace("'", "'\\''") + "'" for p in inputs]
    list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        copy_cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(list_file),
            "-c", "copy", str(out_mp4),
        ]
        try:
            res = subprocess.run(
                copy_cmd,
                stderr=subprocess.PIPE,
                text=True,
                creationflags=creationflags,
            )
            copy_ok = res.returncode == 0
            copy_err = (res.stderr or "").strip() if not copy_ok else ""
        except FileNotFoundError as e:
            raise RuntimeError(
                "ffmpeg not found in PATH. Install FFmpeg and ensure it is on PATH."
            ) from e
        except OSError as e:
            copy_ok = False
            copy_err = str(e)

        if not copy_ok:
            print(
                f"[WARN] Lossless concat (-c copy) failed for {out_mp4.name}"
                f"{f': {copy_err}' if copy_err else ''}; falling back to CFR H.264 re-encode (fps={fps}).",
                flush=True,
            )
            reenc_cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "concat", "-safe", "0", "-i", str(list_file),
                "-c:v", "libx264", "-preset", "fast", "-crf", "20",
                "-pix_fmt", "yuv420p", "-r", str(fps), "-fps_mode", "cfr",
                "-video_track_timescale", "15360", "-movflags", "+faststart",
                str(out_mp4),
            ]
            try:
                subprocess.run(reenc_cmd, check=True, creationflags=creationflags)
            except FileNotFoundError as e:
                raise RuntimeError(
                    "ffmpeg not found in PATH. Install FFmpeg and ensure it is on PATH."
                ) from e
    finally:
        if list_file.exists():
            list_file.unlink()


def _merge_stats_list(stat_dicts: list[dict], is_image: bool = False) -> dict:
    """Aggregate per-episode stats into global stats (weighted mean/std, exact min/max, avg quantiles)."""
    if len(stat_dicts) == 1:
        return stat_dicts[0]
    counts = np.array([d["count"][0] for d in stat_dicts], dtype=np.float64)
    w = counts / counts.sum()
    if is_image:
        def _flat(v): return np.array([v[0][0][0], v[1][0][0], v[2][0][0]], dtype=np.float64)
        def _wrap(v): return [[[float(v[0])]], [[float(v[1])]], [[float(v[2])]]]
        mins = np.stack([_flat(d["min"]) for d in stat_dicts]).min(axis=0)
        maxs = np.stack([_flat(d["max"]) for d in stat_dicts]).max(axis=0)
        means = sum(w[i] * _flat(d["mean"]) for i, d in enumerate(stat_dicts))
        vars_ = sum(w[i] * (_flat(d["std"]) ** 2 + (_flat(d["mean"]) - means) ** 2) for i, d in enumerate(stat_dicts))
        out = {"min": _wrap(mins), "max": _wrap(maxs), "mean": _wrap(means), "std": _wrap(np.sqrt(np.maximum(vars_, 0.0))), "count": [int(counts.sum())]}
        for qk in ("q01", "q10", "q50", "q90", "q99"):
            q = sum(w[i] * _flat(d[qk]) for i, d in enumerate(stat_dicts))
            out[qk] = _wrap(q)
        return out
    mins = np.stack([np.asarray(d["min"], dtype=np.float64) for d in stat_dicts]).min(axis=0)
    maxs = np.stack([np.asarray(d["max"], dtype=np.float64) for d in stat_dicts]).max(axis=0)
    means = sum(w[i] * np.asarray(d["mean"], dtype=np.float64) for i, d in enumerate(stat_dicts))
    vars_ = sum(
        w[i] * (np.asarray(d["std"], dtype=np.float64) ** 2 + (np.asarray(d["mean"], dtype=np.float64) - means) ** 2)
        for i, d in enumerate(stat_dicts)
    )
    out = {
        "min": mins.tolist(),
        "max": maxs.tolist(),
        "mean": means.tolist(),
        "std": np.sqrt(np.maximum(vars_, 0.0)).tolist(),
        "count": [int(counts.sum())],
    }
    for qk in ("q01", "q10", "q50", "q90", "q99"):
        q = sum(w[i] * np.asarray(d[qk], dtype=np.float64) for i, d in enumerate(stat_dicts))
        out[qk] = q.tolist()
    return out


def _build_features_dict(cameras: list[str], state_names: list[str], width: int, height: int, fps: int) -> dict:
    feats: dict = {
        "observation.state": {"dtype": "float32", "shape": [len(state_names)], "names": state_names},
        "action": {"dtype": "float32", "shape": [len(state_names)], "names": state_names},
    }
    for cname in cameras:
        feats[f"observation.images.{cname}"] = {
            "dtype": "video",
            "shape": [height, width, 3],
            "names": ["height", "width", "channels"],
            "info": {
                "video.height": height,
                "video.width": width,
                "video.codec": "h264",
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "video.fps": fps,
                "video.channels": 3,
                "has_audio": False,
            },
        }
        feats[f"observation.camera_pose.{cname}"] = {
            "dtype": "float32",
            "shape": [7],
            "names": ["x_m", "y_m", "z_m", "qx", "qy", "qz", "qw"],
        }
    feats.update(
        {
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        }
    )
    return feats


def assemble_dataset(episodes_root: Path, out_dir: Path, video_chunk_mb: int = 200, data_chunk_mb: int = 100) -> dict:
    ep_dirs = sorted(p for p in episodes_root.rglob("ep_*_DONE") if p.is_dir())
    if not ep_dirs:
        raise RuntimeError(f"No ep_*_DONE folders found under {episodes_root}")

    valid_eps: list[tuple[Path, dict, dict]] = []
    seen_sha: set[str] = set()
    dup_count = 0
    for ep_dir in ep_dirs:
        qc_path = ep_dir / "qc_report.json"
        meta_path = ep_dir / "episode_meta.json"
        if not (qc_path.exists() and meta_path.exists()):
            print(f"[SKIP] Missing qc/meta: {ep_dir}")
            continue
        qc = json.loads(qc_path.read_text(encoding="utf-8"))
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not qc.get("passed", False):
            print(f"[SKIP] Failed QC: {ep_dir}")
            continue
        sha = meta.get("state_sha256", "")
        if sha and sha in seen_sha:
            dup_count += 1
            print(f"[SKIP] Duplicate state_sha256: {ep_dir}")
            continue
        seen_sha.add(sha)
        valid_eps.append((ep_dir, meta, qc))

    if not valid_eps:
        raise RuntimeError("No QC-passing unique episodes found!")

    meta0 = valid_eps[0][1]
    cameras: list[str] = list(meta0["cameras"])
    state_names: list[str] = list(meta0["state_names"])
    fps = int(meta0["fps"])
    width = int(meta0["video_width"])
    height = int(meta0["video_height"])
    robot_type = str(meta0["robot_type"])

    # Clean output directory
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (out_dir / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)

    # Task index table
    tasks_list: list[str] = []
    task_to_idx: dict[str, int] = {}
    for _, meta, _ in valid_eps:
        tstr = meta["task"]
        if tstr not in task_to_idx:
            task_to_idx[tstr] = len(tasks_list)
            tasks_list.append(tstr)

    # Chunk video files per camera (~video_chunk_mb each)
    video_chunk_limit = video_chunk_mb * 1024 * 1024
    cam_video_assign: dict[str, list[tuple[int, int, float, float]]] = {c: [] for c in cameras}
    for cname in cameras:
        cur_file_idx = 0
        cur_bytes = 0
        cur_ts = 0.0
        cur_batch: list[Path] = []
        for ep_dir, meta, qc in valid_eps:
            mp4 = ep_dir / "videos" / f"{cname}.mp4"
            sz = mp4.stat().st_size
            dur = float(meta["num_frames"]) / float(fps)
            if cur_batch and cur_bytes + sz > video_chunk_limit:
                dst = out_dir / "videos" / f"observation.images.{cname}" / "chunk-000" / f"file-{cur_file_idx:03d}.mp4"
                _concat_mp4s(cur_batch, dst, fps=fps)
                cur_file_idx += 1
                cur_bytes = 0
                cur_ts = 0.0
                cur_batch = []
            cam_video_assign[cname].append((0, cur_file_idx, cur_ts, cur_ts + dur))
            cur_batch.append(mp4)
            cur_bytes += sz
            cur_ts += dur
        if cur_batch:
            dst = out_dir / "videos" / f"observation.images.{cname}" / "chunk-000" / f"file-{cur_file_idx:03d}.mp4"
            _concat_mp4s(cur_batch, dst, fps=fps)

    # Merge parquet tables in ~data_chunk_mb files + collect stats
    data_chunk_limit = data_chunk_mb * 1024 * 1024
    cur_data_file = 0
    cur_data_bytes = 0
    cur_tables: list[pa.Table] = []
    global_frame_idx = 0

    ep_rows: list[dict] = []
    global_stats_acc: dict[str, list[dict]] = {}
    def _acc(k: str, st: dict) -> None:
        global_stats_acc.setdefault(k, []).append(st)

    for ep_idx, (ep_dir, meta, qc) in enumerate(valid_eps):
        t = pq.read_table(ep_dir / "data.parquet")
        n = int(t.num_rows)
        t_idx = task_to_idx[meta["task"]]

        # Rebuild index columns cleanly for merged dataset
        cols = {}
        for cn in t.column_names:
            if cn == "episode_index":
                cols[cn] = pa.array(np.full(n, ep_idx, dtype=np.int64), type=pa.int64())
            elif cn == "index":
                cols[cn] = pa.array(np.arange(global_frame_idx, global_frame_idx + n, dtype=np.int64), type=pa.int64())
            elif cn == "task_index":
                cols[cn] = pa.array(np.full(n, t_idx, dtype=np.int64), type=pa.int64())
            else:
                cols[cn] = t[cn]
        t_new = pa.Table.from_pydict(cols, schema=t.schema)
        sz_est = (ep_dir / "data.parquet").stat().st_size
        if cur_tables and cur_data_bytes + sz_est > data_chunk_limit:
            pq.write_table(pa.concat_tables(cur_tables), out_dir / "data" / "chunk-000" / f"file-{cur_data_file:03d}.parquet", compression="snappy")
            cur_data_file += 1
            cur_data_bytes = 0
            cur_tables = []
        ep_data_file = cur_data_file
        cur_tables.append(t_new)
        cur_data_bytes += sz_est

        # Per-episode stats (matching datasetTest1.zip columns!)
        ep_row: dict = {
            "episode_index": ep_idx,
            "tasks": [meta["task"]],
            "length": n,
            "data/chunk_index": 0,
            "data/file_index": ep_data_file,
            "dataset_from_index": global_frame_idx,
            "dataset_to_index": global_frame_idx + n,
            "meta/episodes/chunk_index": 0,
            "meta/episodes/file_index": 0,
        }
        for cname in cameras:
            ch_i, f_i, t0, t1 = cam_video_assign[cname][ep_idx]
            ep_row[f"videos/observation.images.{cname}/chunk_index"] = ch_i
            ep_row[f"videos/observation.images.{cname}/file_index"] = f_i
            ep_row[f"videos/observation.images.{cname}/from_timestamp"] = float(t0)
            ep_row[f"videos/observation.images.{cname}/to_timestamp"] = float(t1)

        # Numeric feature stats
        for cn in t_new.column_names:
            arr = t_new[cn].combine_chunks()
            if pa.types.is_fixed_size_list(arr.type):
                dim = arr.type.list_size
                mat = arr.values.to_numpy(zero_copy_only=False).reshape(n, dim)
            else:
                mat = arr.to_numpy(zero_copy_only=False)
            st = compute_array_stats(mat)
            _acc(cn, st)
            for sk, sv in st.items():
                ep_row[f"stats/{cn}/{sk}"] = sv

        # Image feature stats saved in episode_meta.json
        img_stats = meta.get("image_stats", {})
        for cname in cameras:
            if cname in img_stats:
                ist = img_stats[cname]
                _acc(f"observation.images.{cname}", ist)
                for sk, sv in ist.items():
                    ep_row[f"stats/observation.images.{cname}/{sk}"] = sv

        ep_rows.append(ep_row)
        global_frame_idx += n

    if cur_tables:
        pq.write_table(pa.concat_tables(cur_tables), out_dir / "data" / "chunk-000" / f"file-{cur_data_file:03d}.parquet", compression="snappy")

    # meta/tasks.parquet (exact index format matching datasetTest1.zip)
    tasks_df = pd.DataFrame({"task_index": list(range(len(tasks_list)))}, index=pd.Index(tasks_list, name="task"))
    tasks_df.to_parquet(out_dir / "meta" / "tasks.parquet")

    # meta/episodes/chunk-000/file-000.parquet
    ep_df = pd.DataFrame(ep_rows)
    ep_df.to_parquet(out_dir / "meta" / "episodes" / "chunk-000" / "file-000.parquet", index=False)

    # meta/stats.json
    global_stats = {}
    for k, st_list in global_stats_acc.items():
        global_stats[k] = _merge_stats_list(st_list, is_image=k.startswith("observation.images."))
    (out_dir / "meta" / "stats.json").write_text(json.dumps(global_stats, indent=2), encoding="utf-8")

    # meta/info.json
    n_eps = len(valid_eps)
    info = {
        "codebase_version": "v3.0",
        "robot_type": robot_type,
        "total_episodes": n_eps,
        "total_frames": global_frame_idx,
        "total_tasks": len(tasks_list),
        "chunks_size": 1000,
        "data_files_size_in_mb": data_chunk_mb,
        "video_files_size_in_mb": video_chunk_mb,
        "fps": fps,
        "splits": {"train": f"0:{n_eps}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": _build_features_dict(cameras, state_names, width, height, fps),
    }
    (out_dir / "meta" / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    # Final ffprobe verification on merged MP4s
    cam_totals = {}
    for cname in cameras:
        mp4s = sorted((out_dir / "videos" / f"observation.images.{cname}" / "chunk-000").glob("*.mp4"))
        tot_f = sum(int(probe_mp4(m)["nb_frames"]) for m in mp4s)
        if tot_f != global_frame_idx:
            raise RuntimeError(f"Merged MP4 frame mismatch for {cname}: {tot_f} != {global_frame_idx}")
        cam_totals[cname] = {"files": len(mp4s), "frames": tot_f}

    summary = {
        "episodes_merged": n_eps,
        "duplicates_skipped": dup_count,
        "total_frames": global_frame_idx,
        "sim_hours": round(global_frame_idx / fps / 3600.0, 4),
        "total_camera_hours": round((global_frame_idx / fps * len(cameras)) / 3600.0, 4),
        "cameras": cam_totals,
        "output_dir": str(out_dir),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes-root", type=Path, required=True, help="Root folder containing ep_*_DONE dirs")
    parser.add_argument("--out-dir", type=Path, required=True, help="Destination LeRobot v3.0 dataset folder")
    parser.add_argument("--video-chunk-mb", type=int, default=200)
    parser.add_argument("--data-chunk-mb", type=int, default=100)
    args = parser.parse_args()
    assemble_dataset(args.episodes_root, args.out_dir, args.video_chunk_mb, args.data_chunk_mb)


if __name__ == "__main__":
    main()
