#!/usr/bin/env python3
"""Zero-dependency CLI tool to tally exact recorded single-video duration across
LeRobot v3.0 packs (supports both new machine-free 3-cam packs and legacy 6-cam packs).

Usage:
  python count_total_duration.py [dir1 dir2 ...] [--verify-ffprobe] [--out-json summary.json]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


def _discover_packs(roots: list[Path]) -> list[Path]:
    found: set[Path] = set()
    for root in roots:
        if not root.exists():
            continue
        if (root / "READY.ok").exists() or (root / "meta" / "info.json").exists():
            found.add(root.resolve())
            continue
        for rok in root.rglob("READY.ok"):
            found.add(rok.parent.resolve())
        for info_f in root.rglob("meta/info.json"):
            found.add(info_f.parent.parent.resolve())
    # Exclude staging/temp dirs
    return sorted(
        p for p in found
        if "_incoming" not in p.parts and not p.name.startswith("_stage_") and not p.name.endswith("_tmp")
    )


def _dir_size_bytes(path: Path) -> int:
    total = 0
    for fp in path.rglob("*"):
        if fp.is_file():
            try:
                total += fp.stat().st_size
            except OSError:
                pass
    return total


def _probe_mp4_duration_and_frames(mp4: Path) -> tuple[float, int]:
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    try:
        out = subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0",
                "-show_entries", "stream=nb_frames,duration",
                "-of", "json", str(mp4),
            ],
            text=True,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )
    except FileNotFoundError as e:
        raise RuntimeError(
            "ffprobe not found in PATH. Install FFmpeg (including ffprobe) and ensure it is on PATH."
        ) from e
    streams = json.loads(out).get("streams", [])
    if not streams:
        raise RuntimeError(f"No video stream in {mp4}")
    s0 = streams[0]
    return float(s0.get("duration") or 0.0), int(s0.get("nb_frames") or 0)


def _fmt_hms(sec: float) -> str:
    s = max(0, int(round(sec)))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h} 小时 {m} 分钟 {s} 秒"


def _inspect_pack(pack_dir: Path, verify_ffprobe: bool = False) -> dict:
    info_f = pack_dir / "meta" / "info.json"
    ready_f = pack_dir / "READY.ok"
    meta_f = pack_dir / "episode_meta.json"

    info = json.loads(info_f.read_text(encoding="utf-8")) if info_f.exists() else {}
    ready = json.loads(ready_f.read_text(encoding="utf-8")) if ready_f.exists() else {}
    ep_meta = json.loads(meta_f.read_text(encoding="utf-8")) if meta_f.exists() else {}

    fps = float(info.get("fps") or ready.get("fps") or ep_meta.get("fps") or 30.0)
    num_frames = int(info.get("total_frames") or ready.get("num_frames") or ep_meta.get("num_frames") or 0)
    if num_frames > 0:
        dur_sec = num_frames / fps
    elif ready.get("duration_sec") is not None:
        dur_sec = float(ready["duration_sec"])
    elif ep_meta.get("duration_sec") is not None:
        dur_sec = float(ep_meta["duration_sec"])
    else:
        dur_sec = 0.0

    # Camera count
    if info.get("features"):
        n_cams = sum(1 for k in info["features"] if k.startswith("observation.images."))
    elif ready.get("num_cameras"):
        n_cams = int(ready["num_cameras"])
    elif ep_meta.get("cameras"):
        n_cams = len(ep_meta["cameras"])
    else:
        n_cams = 0

    sha = str(ready.get("state_sha256") or ep_meta.get("state_sha256") or "")
    station_id = str(ready.get("station_id") or ep_meta.get("station_id") or "")

    ffprobe_issues: list[str] = []
    if verify_ffprobe:
        vdir = pack_dir / "videos"
        mp4s = sorted(vdir.rglob("*.mp4")) if vdir.exists() else []
        if not mp4s:
            ffprobe_issues.append("missing mp4 files")
        for mp4 in mp4s:
            try:
                p_dur, p_frames = _probe_mp4_duration_and_frames(mp4)
                if num_frames > 0 and p_frames != num_frames:
                    ffprobe_issues.append(f"{mp4.parent.parent.name}: frames {p_frames} != {num_frames}")
                elif abs(p_dur - dur_sec) > 0.2:
                    ffprobe_issues.append(f"{mp4.parent.parent.name}: dur {p_dur:.2f}s != {dur_sec:.2f}s")
            except Exception as e:
                ffprobe_issues.append(f"{mp4.name}: ffprobe error {e}")

    return {
        "pack_name": pack_dir.name,
        "path": str(pack_dir),
        "station_id": station_id,
        "num_cameras": n_cams,
        "num_frames": num_frames,
        "fps": fps,
        "duration_sec": round(dur_sec, 3),
        "state_sha256": sha,
        "size_bytes": _dir_size_bytes(pack_dir),
        "ffprobe_issues": ffprobe_issues,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="统计 LeRobot v3.0 成品包的真实单视频总录制时长")
    parser.add_argument("paths", nargs="*", type=Path, help="要统计的目录（可传多个或拖入文件夹）")
    parser.add_argument("--verify-ffprobe", action="store_true", help="用 ffprobe 逐路复核真实 MP4 帧数与时长")
    parser.add_argument("--out-json", type=Path, default=None, help="可选：将汇总结果导出为 JSON")
    args = parser.parse_args()

    if args.paths:
        roots = [p.resolve() for p in args.paths]
    else:
        script_root = Path(__file__).resolve().parents[2]
        candidates = [script_root / "collected_packs", script_root / "output_data" / "ready_to_copy"]
        roots = [p for p in candidates if p.exists()]
        if not roots:
            roots = [Path.cwd()]

    pack_dirs = _discover_packs(roots)
    if not pack_dirs:
        print("未在以下目录中找到 LeRobot v3.0 成品包：")
        for r in roots:
            print(f"  - {r}")
        sys.exit(0)

    seen_sha: set[str] = set()
    unique_packs: list[dict] = []
    dup_count = 0
    by_cams: dict[str, dict] = {}
    issues_total = 0

    for pd in pack_dirs:
        item = _inspect_pack(pd, verify_ffprobe=args.verify_ffprobe)
        if item["ffprobe_issues"]:
            issues_total += len(item["ffprobe_issues"])
        sha = item["state_sha256"]
        if sha and sha in seen_sha:
            dup_count += 1
            continue
        if sha:
            seen_sha.add(sha)
        unique_packs.append(item)
        ck = f"{item['num_cameras']}视角" if item["num_cameras"] > 0 else "未知视角"
        b = by_cams.setdefault(ck, {"packs": 0, "frames": 0, "duration_sec": 0.0, "size_bytes": 0})
        b["packs"] += 1
        b["frames"] += item["num_frames"]
        b["duration_sec"] += item["duration_sec"]
        b["size_bytes"] += item["size_bytes"]

    tot_frames = sum(x["num_frames"] for x in unique_packs)
    tot_sec = sum(x["duration_sec"] for x in unique_packs)
    tot_min = tot_sec / 60.0
    tot_hrs = tot_sec / 3600.0
    tot_gb = sum(x["size_bytes"] for x in unique_packs) / (1024 ** 3)

    summary = {
        "scanned_roots": [str(r) for r in roots],
        "unique_packs": len(unique_packs),
        "duplicates_skipped": dup_count,
        "total_frames": tot_frames,
        "total_duration_sec": round(tot_sec, 3),
        "total_duration_min": round(tot_min, 3),
        "total_duration_hours": round(tot_hrs, 5),
        "total_size_gb": round(tot_gb, 3),
        "by_cameras": {
            k: {
                "packs": v["packs"],
                "frames": v["frames"],
                "duration_sec": round(v["duration_sec"], 3),
                "duration_hours": round(v["duration_sec"] / 3600.0, 5),
                "size_gb": round(v["size_bytes"] / (1024 ** 3), 3),
            }
            for k, v in sorted(by_cams.items())
        },
        "ffprobe_verified": bool(args.verify_ffprobe),
        "ffprobe_issues": issues_total,
    }

    print("=" * 64)
    print("  墙面交付 单视频总录制时长统计（1× 真实时长，不含多视角重复累计）")
    print("=" * 64)
    print(f"  扫描目录:     {', '.join(summary['scanned_roots'])}")
    print(f"  唯一成品包:   {summary['unique_packs']} 包  (跳过重复包: {dup_count})")
    print(f"  累计总帧数:   {tot_frames:,} 帧")
    print(f"  总录制时长:   {tot_hrs:.4f} 小时  ({tot_min:.2f} 分钟  /  {tot_sec:.1f} 秒)")
    print(f"  直观时长:     {_fmt_hms(tot_sec)}")
    print(f"  磁盘总占用:   {tot_gb:.2f} GB")
    if by_cams:
        print("  按视角分类:")
        for ck, v in sorted(summary["by_cameras"].items()):
            print(f"    - {ck}: {v['packs']} 包 | {v['duration_hours']:.4f} h | {v['frames']:,} 帧 | {v['size_gb']:.2f} GB")
    if args.verify_ffprobe:
        if issues_total == 0:
            print("  ffprobe 复核: 全部通过（0 异常）")
        else:
            print(f"  ffprobe 复核: 发现 {issues_total} 项异常！")
            for item in unique_packs:
                for iss in item["ffprobe_issues"]:
                    print(f"    [WARN] {item['pack_name']}: {iss}")
    print("=" * 64)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"已导出 JSON 汇总: {args.out_json.resolve()}")
    if args.verify_ffprobe and issues_total > 0:
        sys.exit(2)


if __name__ == "__main__":
    main()
