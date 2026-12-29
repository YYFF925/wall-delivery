#!/usr/bin/env python3
"""Resilient multi-process hybrid NVENC + x264 production worker daemon.

Features:
  - Auto-detects GPU, NVENC availability/safe session cap, and CPU core count
  - First 1-2 workers use h264_nvenc; extra workers use CPU libx264 ultrafast
  - Deterministic non-overlapping episode IDs & seeds per PC ID (PC-01..PC-08)
  - Supports approved station whitelist (`--approved-stations`)
  - Atomic `_tmp -> _DONE` commit per episode (crash-safe & resumable!)
  - Per-episode `qc_report.json` + 4-panel `qc_preview.png` (and 6-cam sheet in smoke test)
  - Non-blocking HTTP heartbeat every 10s to LAN monitor_server.py
  - Produces 6 INDEPENDENT 1280x720 @ 30fps RGB MP4 streams (NO depth maps!)
"""

from __future__ import annotations

import argparse
import base64
import errno
import hashlib
import http.client
import ipaddress
import json
import os
import random
import re
import shutil
import signal
import socket
import ssl
import struct
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

PROD_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = PROD_DIR.parent
ROOT = SCRIPTS_DIR.parent
for _p in (str(PROD_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gl_backend
import platform_hw
import video_encoder


def _pre_parse_gl_args(argv: list[str]) -> tuple[str, int | None, bool]:
    """Stdlib-only pre-parse of --gl-backend / --gpu-ids / --_child-config BEFORE `import mujoco`."""
    child_cfg_raw = ""
    cli_gl = ""
    cli_gpu_ids = ""
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--_child-config" and i + 1 < len(argv):
            child_cfg_raw = argv[i + 1]
            i += 2
            continue
        if arg.startswith("--_child-config="):
            child_cfg_raw = arg.split("=", 1)[1]
        elif arg == "--gl-backend" and i + 1 < len(argv):
            cli_gl = argv[i + 1]
            i += 2
            continue
        elif arg.startswith("--gl-backend="):
            cli_gl = arg.split("=", 1)[1]
        elif arg == "--gpu-ids" and i + 1 < len(argv):
            cli_gpu_ids = argv[i + 1]
            i += 2
            continue
        elif arg.startswith("--gpu-ids="):
            cli_gpu_ids = arg.split("=", 1)[1]
        i += 1

    if child_cfg_raw:
        try:
            cc = json.loads(child_cfg_raw)
        except Exception:
            cc = {}
        pre_gl = os.environ.get("MUJOCO_GL") or str(cc.get("gl_backend") or "auto")
        gpu_idx = cc.get("gpu_index")
        try:
            dev_id = int(gpu_idx) if gpu_idx is not None else None
        except (TypeError, ValueError):
            dev_id = None
        return pre_gl, dev_id, True

    mcfg_pre: dict = {}
    cfg_file = ROOT / "machine_config.json"
    if cfg_file.exists():
        try:
            mcfg_pre = json.loads(cfg_file.read_text(encoding="utf-8"))
        except Exception:
            mcfg_pre = {}

    pre_gl = cli_gl.strip() or str(mcfg_pre.get("gl_backend") or "auto")
    raw_gpu_ids = cli_gpu_ids.strip()
    if not raw_gpu_ids:
        cfg_g = mcfg_pre.get("gpu_ids")
        if isinstance(cfg_g, list):
            raw_gpu_ids = ",".join(str(x) for x in cfg_g)
        elif cfg_g:
            raw_gpu_ids = str(cfg_g)
    dev_id = None
    if raw_gpu_ids:
        first_tok = raw_gpu_ids.split(",", 1)[0].strip()
        if first_tok.isdigit():
            dev_id = int(first_tok)
    return pre_gl, dev_id, False


_PRE_GL, _PRE_GPU_ID, _IS_CHILD_PROC = _pre_parse_gl_args(sys.argv[1:])
gl_backend.configure_mujoco_gl_env(
    preferred=_PRE_GL,
    device_id=_PRE_GPU_ID,
    probe=not _IS_CHILD_PROC,
)

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw

from assemble_lerobot_v3 import assemble_dataset
from fast_rgbd_renderer import FFmpegPipeWriter
from lerobot_v3_writer import RunningImageStats, verify_episode_outputs, write_episode_parquet
from vertical_spray_planner import (
    FPS,
    DynamicPaintWall3D,
    WallFrame,
    inject_horizontal_spray_mist,
    load_robot_profile,
    load_wall_stations,
    make_6_cameras_and_poses,
    plan_safe_vertical_episode,
)
from wall_process_planners import DynamicSurfaceWall3D, plan_safe_process_episode


def _detect_cpu_name() -> str:
    return platform_hw.detect_cpu_name()


def _get_memory_info() -> tuple[float, float, float]:
    """Return (used_gb, total_gb, pct) delegating to platform_hw."""
    return platform_hw.get_memory_info()


class _SystemMetricsSampler(platform_hw.SystemMetricsSampler):
    """Backward-compatible wrapper delegating to platform_hw.SystemMetricsSampler."""

    def sample(self, has_gpu: bool | None = None, gpus=None) -> dict:
        return super().sample(gpus=gpus, has_gpu=has_gpu)


def _detect_hardware(
    encoder_pref: str = "auto",
    gl_backend_pref: str = "auto",
    gpu_ids: list[int] | None = None,
    skip_probe: bool = False,
) -> dict:
    hw = dict(
        platform_hw.detect_hardware(
            encoder_pref=encoder_pref,
            gl_backend_pref=gl_backend_pref,
            gpu_ids=gpu_ids,
            skip_probe=skip_probe,
        )
    )
    if "ram_total_gb" not in hw:
        hw["ram_total_gb"] = round(float(hw.get("ram_gb", 0.0)), 1)
    return hw


def _episode_seed(pc_id: str, ep_local_idx: int) -> int:
    digest = hashlib.sha256(
        f"wall_delivery_v3::{pc_id}::{ep_local_idx:06d}::{time.time_ns()}::{os.getpid()}::{os.urandom(8).hex()}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:4], "little") % 2_000_000_000


def _pc_shard_offset(pc_id: str) -> int:
    # Extract trailing integer if PC-01..PC-08, else hash deterministically
    digits = "".join(ch for ch in pc_id if ch.isdigit())
    if digits:
        return int(digits) * 100_000
    return (int.from_bytes(hashlib.sha256(pc_id.encode("utf-8")).digest()[:2], "little") % 80 + 1) * 100_000


def _compose_2x2(tiles: list[tuple[str, np.ndarray]], out_path: Path) -> None:
    tw, th, hh = 640, 360, 28
    canvas = Image.new("RGB", (tw * 2 + 12, (th + hh) * 2 + 12), (22, 24, 28))
    draw = ImageDraw.Draw(canvas)
    font = platform_hw.find_system_font(16)
    for idx, (label, img) in enumerate(tiles[:4]):
        r, c = divmod(idx, 2)
        x0 = 4 + c * (tw + 4)
        y0 = 4 + r * (th + hh + 4)
        draw.text((x0 + 8, y0 + 5), label, fill=(242, 245, 248), font=font)
        canvas.paste(Image.fromarray(img).resize((tw, th), Image.Resampling.LANCZOS), (x0, y0 + hh))
    canvas.save(out_path, optimize=True)


def _compose_cam_grid(tiles: list[tuple[str, np.ndarray]], out_path: Path) -> None:
    tw, th = 640, 360
    labeled = []
    for cname, img in tiles[:6]:
        im = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.rectangle(im, (8, 8), (18 + len(cname) * 11, 36), (15, 18, 22), -1)
        cv2.putText(im, cname, (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (245, 248, 252), 2, cv2.LINE_AA)
        labeled.append(im)
    if len(labeled) <= 3:
        grid = np.concatenate(labeled, axis=1)
    else:
        grid = np.concatenate([np.concatenate(labeled[:3], axis=1), np.concatenate(labeled[3:6], axis=1)], axis=0)
    Image.fromarray(grid).save(out_path)


def _true_sim_hours(obj: dict, default_fps: float = 30.0) -> float:
    """Return true 1x single-video duration in hours (normalizing legacy 6-cam packs via num_frames)."""
    if obj.get("duration_hours") is not None:
        return float(obj["duration_hours"])
    if obj.get("duration_sec") is not None:
        return float(obj["duration_sec"]) / 3600.0
    if obj.get("sim_hours") is not None:
        return float(obj["sim_hours"])
    nf = int(obj.get("num_frames") or 0)
    if nf > 0:
        fps = float(obj.get("fps") or default_fps)
        return float(nf) / max(fps, 1.0) / 3600.0
    return float(obj.get("camera_hours", 0.0))


def _check_paint_coverage(paint_wall: DynamicPaintWall3D, pmode: str = "vertical_spray") -> dict:
    cov = paint_wall.coverage
    mask = cov > 0.05
    if not mask.any():
        return {"min_p05": 0.0, "p50": 0.0, "passed": False}
    ys, xs = np.where(mask)
    # Trim 10px outer feather margin vertically & horizontally to inspect interior smoothness
    y0, y1 = min(cov.shape[0] - 1, ys.min() + 10), max(ys.min() + 1, ys.max() - 10)
    x0, x1 = min(cov.shape[1] - 1, xs.min() + 10), max(xs.min() + 1, xs.max() - 10)
    inner = cov[y0:y1, x0:x1]
    if inner.size == 0:
        return {"min_p05": 0.0, "p50": 0.0, "passed": False}
    p05 = float(np.quantile(inner, 0.05))
    p50 = float(np.quantile(inner, 0.50))
    active_p50 = float(np.quantile(cov[mask], 0.50))
    active_frac = float(mask.mean())
    if pmode == "vertical_spray":
        ok = p05 >= 0.85
    else:
        # Contact tools (circular disc / wide dual blade) have rounded/banded edges in short smoke tests
        ok = (active_p50 >= 0.80) and (active_frac >= 0.02)
    return {
        "min_p05": round(p05, 4),
        "p50": round(p50, 4),
        "active_p50": round(active_p50, 4),
        "active_frac": round(active_frac, 4),
        "row_std": round(float(inner.mean(axis=1).std()), 4),
        "passed": ok,
    }


def _atomic_write_text(
    path: Path,
    text: str,
    retries: int = 6,
    ignore_errors: bool = False,
) -> bool:
    """Atomically write UTF-8 text via temp file + os.replace with retries for Windows reader locks."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = path.with_name(path.name + ".tmp")
    last_err: Exception | None = None
    try:
        tmp_p.write_text(text, encoding="utf-8")
    except OSError as e:
        if ignore_errors:
            return False
        raise e
    for _ in range(max(1, retries)):
        try:
            os.replace(tmp_p, path)
            return True
        except (PermissionError, OSError) as e:
            last_err = e
            time.sleep(0.04)
    try:
        tmp_p.unlink(missing_ok=True)
    except OSError:
        pass
    if ignore_errors:
        return False
    raise last_err if last_err else OSError(f"Atomic write failed: {path}")


def _write_completed_receipt(
    out_root: Path,
    pc_id: str,
    ep_global_id: int,
    ep_meta: dict,
    pack_name: str = "",
) -> Path:
    """Write a tiny (~300 B) crash-safe completion receipt so resume still works after moving packs out of ready_to_copy/."""
    ledger_dir = out_root / "completed_ledger"
    ledger_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = ledger_dir / f"{pc_id}_ep_{ep_global_id:06d}.json"
    dur_h = _true_sim_hours(ep_meta)
    dur_s = float(ep_meta["duration_sec"]) if ep_meta.get("duration_sec") is not None else (dur_h * 3600.0)
    receipt = {
        "global_episode_id": int(ep_global_id),
        "pc_id": pc_id,
        "station_id": ep_meta.get("station_id", ""),
        "num_frames": int(ep_meta.get("num_frames", 0)),
        "fps": float(ep_meta.get("fps") or 30.0),
        "duration_sec": round(dur_s, 3),
        "duration_hours": round(dur_h, 5),
        "sim_hours": round(dur_h, 5),
        "camera_hours": round(dur_h, 5),
        "state_sha256": ep_meta.get("state_sha256", ""),
        "pack_name": pack_name or ep_meta.get("pack_name", ""),
        "ready_ts": float(ep_meta.get("ready_ts") or time.time()),
    }
    _atomic_write_text(receipt_path, json.dumps(receipt, indent=2, ensure_ascii=False), ignore_errors=False)
    return receipt_path


def _file_sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _http_open(parsed: urllib.parse.SplitResult, timeout: float = 60.0) -> http.client.HTTPConnection:
    host = parsed.hostname or "127.0.0.1"
    if parsed.scheme.lower() == "https":
        port = parsed.port or 443
        return http.client.HTTPSConnection(host, port, timeout=timeout)
    port = parsed.port or 80
    return http.client.HTTPConnection(host, port, timeout=timeout)


def _upload_pack_http(
    pack_dir: Path,
    base_url: str,
    user: str = "",
    password: str = "",
    state_cb=None,
) -> int:
    """Stream a single v3 pack to collector_server.py with file-level resume & SHA-256 verification.
    Returns the number of files uploaded (0 if already complete on collector).
    """
    pack_name = pack_dir.name
    parsed = urllib.parse.urlsplit(base_url.rstrip("/"))
    base_path = parsed.path.rstrip("/")
    headers_base: dict[str, str] = {}
    if user:
        tok = base64.b64encode(f"{user}:{password}".encode("utf-8")).decode("ascii")
        headers_base["Authorization"] = f"Basic {tok}"

    # 1. Check collector status for idempotency & file-level resume
    check_path = f"{base_path}/api/check?pack={urllib.parse.quote(pack_name)}"
    conn = _http_open(parsed, timeout=15.0)
    try:
        conn.request("GET", check_path, headers=headers_base)
        resp = conn.getresponse()
        body = resp.read()
        if resp.status != 200:
            raise RuntimeError(f"Collector /api/check HTTP {resp.status}: {body.decode('utf-8', errors='replace')[:200]}")
        chk = json.loads(body.decode("utf-8"))
    finally:
        conn.close()

    if chk.get("complete"):
        return 0
    existing: dict[str, int] = dict(chk.get("existing") or {})

    # 2. Build sorted manifest (excluding UPLOADED.ok; upload READY.ok last)
    all_files = sorted(
        (p for p in pack_dir.rglob("*") if p.is_file() and p.name != "UPLOADED.ok"),
        key=lambda p: (1 if p.name == "READY.ok" else 0, p.relative_to(pack_dir).as_posix()),
    )
    manifest: list[dict] = []
    to_upload: list[tuple[Path, str, int, str]] = []
    for fp in all_files:
        rel = fp.relative_to(pack_dir).as_posix()
        sz = fp.stat().st_size
        sha = _file_sha256(fp)
        manifest.append({"rel_path": rel, "size": sz, "sha256": sha})
        if rel in existing and int(existing[rel]) == sz and rel != "READY.ok":
            continue
        to_upload.append((fp, rel, sz, sha))

    # 3. Stream missing/mismatched files in 1 MB chunks
    uploaded_n = 0
    total_up = len(to_upload)
    for i, (fp, rel, sz, sha) in enumerate(to_upload, 1):
        if state_cb:
            state_cb(f"上传中 {pack_name} ({i}/{total_up})")
        put_path = f"{base_path}/api/upload/{urllib.parse.quote(pack_name)}/{urllib.parse.quote(rel, safe='/')}"
        conn = _http_open(parsed, timeout=120.0)
        try:
            conn.putrequest("PUT", put_path)
            for hk, hv in headers_base.items():
                conn.putheader(hk, hv)
            conn.putheader("Content-Type", "application/octet-stream")
            conn.putheader("Content-Length", str(sz))
            conn.putheader("X-File-SHA256", sha)
            conn.endheaders()
            with fp.open("rb") as f:
                while True:
                    chunk = f.read(1024 * 1024)
                    if not chunk:
                        break
                    conn.send(chunk)
            resp = conn.getresponse()
            body = resp.read()
            if resp.status != 200:
                raise RuntimeError(f"Upload PUT {rel} HTTP {resp.status}: {body.decode('utf-8', errors='replace')[:200]}")
            res_obj = json.loads(body.decode("utf-8"))
            if not res_obj.get("ok"):
                raise RuntimeError(f"Upload PUT {rel} rejected: {res_obj}")
            uploaded_n += 1
        finally:
            conn.close()

    # 4. Atomic commit on collector
    commit_path = f"{base_path}/api/commit/{urllib.parse.quote(pack_name)}"
    commit_body = json.dumps({"files": manifest}, ensure_ascii=False).encode("utf-8")
    conn = _http_open(parsed, timeout=60.0)
    try:
        hdrs = dict(headers_base)
        hdrs["Content-Type"] = "application/json; charset=utf-8"
        hdrs["Content-Length"] = str(len(commit_body))
        conn.request("POST", commit_path, body=commit_body, headers=hdrs)
        resp = conn.getresponse()
        body = resp.read()
        if resp.status != 200:
            raise RuntimeError(f"Commit HTTP {resp.status}: {body.decode('utf-8', errors='replace')[:200]}")
        res_obj = json.loads(body.decode("utf-8"))
        if not res_obj.get("ok"):
            raise RuntimeError(f"Commit rejected: {res_obj}")
    finally:
        conn.close()
    return uploaded_n


def _upload_pack_smb(pack_dir: Path, target_dir: Path, state_cb=None) -> int:
    """Copy a single v3 pack into an SMB/NAS/local folder atomically via _incoming/<pack>_tmp.
    Returns the number of files copied (0 if already complete at target).
    """
    pack_name = pack_dir.name
    target_dir.mkdir(parents=True, exist_ok=True)
    final_dir = target_dir / pack_name
    if (final_dir / "READY.ok").exists():
        return 0
    tmp_dir = target_dir / "_incoming" / f"{pack_name}_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    all_files = sorted(
        (p for p in pack_dir.rglob("*") if p.is_file() and p.name != "UPLOADED.ok"),
        key=lambda p: (1 if p.name == "READY.ok" else 0, p.relative_to(pack_dir).as_posix()),
    )
    copied_n = 0
    total_f = len(all_files)
    for i, fp in enumerate(all_files, 1):
        rel = fp.relative_to(pack_dir)
        dst_fp = tmp_dir / rel
        src_sz = fp.stat().st_size
        if dst_fp.exists() and dst_fp.stat().st_size == src_sz and fp.name != "READY.ok":
            continue
        if state_cb:
            state_cb(f"拷贝中 {pack_name} ({i}/{total_f})")
        dst_fp.parent.mkdir(parents=True, exist_ok=True)
        part_fp = dst_fp.with_name(dst_fp.name + ".part")
        shutil.copy2(fp, part_fp)
        last_rep_err: Exception | None = None
        replaced = False
        for _ in range(6):
            try:
                os.replace(part_fp, dst_fp)
                replaced = True
                break
            except (PermissionError, OSError) as e:
                last_rep_err = e
                time.sleep(0.05)
        if not replaced:
            try:
                shutil.copy2(part_fp, dst_fp)
                part_fp.unlink(missing_ok=True)
            except Exception as e:
                raise RuntimeError(f"SMB replace failed for {dst_fp}: {last_rep_err} / {e}")
        copied_n += 1

    # Verify all sizes + READY.ok before atomic commit
    if not (tmp_dir / "READY.ok").exists():
        raise RuntimeError(f"Missing READY.ok in staging dir: {tmp_dir}")
    for fp in all_files:
        dst_fp = tmp_dir / fp.relative_to(pack_dir)
        if not dst_fp.exists() or dst_fp.stat().st_size != fp.stat().st_size:
            raise RuntimeError(f"Size mismatch after SMB copy: {dst_fp}")
    _safe_commit_dir(tmp_dir, final_dir)
    return copied_n


def _is_server_unreachable_error(exc: BaseException) -> bool:
    """Return True for transient network / server-not-running errors (infinite wait, yellow warning)."""
    if isinstance(
        exc,
        (
            ConnectionRefusedError,
            ConnectionResetError,
            ConnectionAbortedError,
            BrokenPipeError,
            TimeoutError,
            socket.timeout,
            socket.gaierror,
            http.client.RemoteDisconnected,
            urllib.error.URLError,
        ),
    ):
        return True
    if isinstance(exc, OSError):
        winerr = getattr(exc, "winerror", None)
        if winerr in (10061, 10060, 10051, 10065, 10054, 10053, 53, 67, 64, 59):
            return True
        if exc.errno in (errno.ECONNREFUSED, errno.ETIMEDOUT, errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ECONNRESET, errno.EPIPE):
            return True
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "connection refused",
            "actively refused",
            "timed out",
            "unreachable",
            "remotedisconnected",
            "failed to establish",
            "name or service not known",
            "getaddrinfo failed",
            "network path was not found",
            "找不到网络路径",
            "由于目标计算机积极拒绝",
        )
    )


def _is_disk_full_error(exc: BaseException) -> bool:
    if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
        return True
    msg = str(exc).lower()
    return ("507" in msg) or ("no space" in msg) or ("disk full" in msg) or ("insufficient storage" in msg)


def _list_ready_roots(out_root: Path) -> list[Path]:
    """Return all unique existing ready_to_copy directories (active robot + legacy root + sibling robots)."""
    candidates: list[Path] = [out_root / "ready_to_copy"]
    # Also scan legacy single-robot output_data/ready_to_copy so copied legacy packs auto-upload!
    shared_out = (ROOT / "output_data").resolve()
    candidates.append(shared_out / "ready_to_copy")
    if shared_out.exists():
        for sib in sorted(shared_out.glob("*/ready_to_copy")):
            candidates.append(sib)
    if out_root.parent.name == "output_data" and out_root.parent.exists():
        candidates.append(out_root.parent / "ready_to_copy")
        for sib in sorted(out_root.parent.glob("*/ready_to_copy")):
            candidates.append(sib)
    seen: set[str] = set()
    roots: list[Path] = []
    for c in candidates:
        try:
            key = str(c.resolve()).lower() if os.name == "nt" else str(c.resolve())
        except OSError:
            continue
        if key in seen or not c.exists():
            continue
        seen.add(key)
        roots.append(c)
    return roots


def _scan_pending_upload_packs(out_root: Path) -> tuple[list[Path], int]:
    """Scan ready_to_copy (plus legacy output_data/ready_to_copy & sibling robot dirs) for pending packs."""
    ready_roots = _list_ready_roots(out_root)
    pending: list[Path] = []
    uploaded_local = 0
    seen_packs: set[str] = set()
    for rr in ready_roots:
        for rok in list(rr.glob("*_v3/READY.ok")):
            pdir = rok.parent
            if not rok.exists():
                continue
            pkey = str(pdir.resolve()).lower() if os.name == "nt" else str(pdir.resolve())
            if pkey in seen_packs:
                continue
            seen_packs.add(pkey)
            if (pdir / "UPLOADED.ok").exists():
                uploaded_local += 1
            else:
                pending.append(pdir)

    def _safe_mtime(p: Path) -> float:
        try:
            return (p / "READY.ok").stat().st_mtime
        except OSError:
            return 0.0

    pending.sort(key=_safe_mtime)
    return pending, uploaded_local


def _count_uploaded_local_stats(out_root: Path) -> tuple[int, float]:
    """Return (count, total_gb) of local *_v3 packs that have BOTH READY.ok and UPLOADED.ok."""
    cnt = 0
    total_bytes = 0
    seen_packs: set[str] = set()
    for rr in _list_ready_roots(out_root):
        for rok in list(rr.glob("*_v3/READY.ok")):
            pdir = rok.parent
            if not pdir.is_dir() or not rok.is_file() or not (pdir / "UPLOADED.ok").is_file():
                continue
            pkey = str(pdir.resolve()).lower() if os.name == "nt" else str(pdir.resolve())
            if pkey in seen_packs:
                continue
            seen_packs.add(pkey)
            cnt += 1
            for fp in pdir.rglob("*"):
                if fp.is_file():
                    try:
                        total_bytes += fp.stat().st_size
                    except OSError:
                        pass
    return cnt, round(total_bytes / (1024 ** 3), 2)


def _purge_uploaded_local_packs(out_root: Path) -> dict:
    """STRICTLY delete ONLY local *_v3 packs containing BOTH READY.ok AND UPLOADED.ok.
    Never touches pending packs, completed_ledger/, episodes/, or temp folders.
    """
    deleted_packs = 0
    freed_bytes = 0
    seen_packs: set[str] = set()
    for rr in _list_ready_roots(out_root):
        for rok in list(rr.glob("*_v3/READY.ok")):
            pdir = rok.parent
            if not pdir.is_dir() or not pdir.name.endswith("_v3"):
                continue
            if not rok.is_file() or not (pdir / "UPLOADED.ok").is_file():
                continue
            pkey = str(pdir.resolve()).lower() if os.name == "nt" else str(pdir.resolve())
            if pkey in seen_packs:
                continue
            seen_packs.add(pkey)
            sz = 0
            for fp in pdir.rglob("*"):
                if fp.is_file():
                    try:
                        sz += fp.stat().st_size
                    except OSError:
                        pass
            shutil.rmtree(pdir, ignore_errors=True)
            if not pdir.exists():
                deleted_packs += 1
                freed_bytes += sz
    return {"deleted_packs": deleted_packs, "freed_gb": round(freed_bytes / (1024 ** 3), 3)}


def _upload_worker_loop(
    out_root: Path,
    upload_cfg: dict,
    upload_cfg_lock: threading.Lock,
    wake_event: threading.Event,
    upload_state: dict,
    stop_event: threading.Event,
) -> None:
    """Single-threaded background daemon uploader supporting hot target switch & infinite non-alarming waiting."""
    wait_s = 10.0
    last_ver = -1
    last_wait_log_ts = 0.0

    def _set(status: str, state_txt: str, notice: str = "", last_err: str = "") -> None:
        upload_state["status"] = status
        upload_state["state"] = state_txt
        upload_state["notice"] = notice
        upload_state["last_error"] = last_err

    while not stop_event.is_set():
        wake_event.clear()
        with upload_cfg_lock:
            cur_ver = int(upload_cfg.get("version", 0))
            target_str = str(upload_cfg.get("target") or "").strip()
            upload_user = str(upload_cfg.get("user") or "")
            upload_pass = str(upload_cfg.get("pass") or "")
            delete_after_upload = bool(upload_cfg.get("delete_after_upload", False))
            paused = bool(upload_cfg.get("paused", False))
            pending_update = bool(upload_cfg.get("pending_update", False))

        if cur_ver != last_ver:
            last_ver = cur_ver
            wait_s = 10.0
            last_wait_log_ts = 0.0

        pending, uploaded_local = _scan_pending_upload_packs(out_root)
        upload_state["uploaded_local"] = uploaded_local
        upload_state["pending_count"] = len(pending)

        if not target_str:
            _set("disabled", "未启用上传", "", "")
            wake_event.wait(10.0)
            continue

        if paused or pending_update:
            reason = "准备更新，上传暂停" if pending_update else "已暂停上传"
            _set("paused", reason, "", "")
            wake_event.wait(5.0)
            continue

        if not pending:
            _set("idle", "空闲（全部已上传）", "", "")
            wait_s = 10.0
            wake_event.wait(10.0)
            continue

        is_http = target_str.lower().startswith(("http://", "https://"))
        pack_dir = pending[0]
        try:
            if not is_http:
                tgt_path = Path(target_str)
                if not tgt_path.exists():
                    raise FileNotFoundError(f"共享目录不可达: {target_str}")
                upload_state["status"] = "uploading"
                upload_state["notice"] = ""
                upload_state["last_error"] = ""
                n_sent = _upload_pack_smb(
                    pack_dir,
                    tgt_path,
                    state_cb=lambda txt: upload_state.update({"status": "uploading", "state": txt}),
                )
            else:
                upload_state["status"] = "uploading"
                upload_state["notice"] = ""
                upload_state["last_error"] = ""
                n_sent = _upload_pack_http(
                    pack_dir,
                    target_str,
                    user=upload_user,
                    password=upload_pass,
                    state_cb=lambda txt: upload_state.update({"status": "uploading", "state": txt}),
                )

            # Check if target changed mid-flight; receipt accurately records the target we finished uploading to
            receipt = {
                "pack_name": pack_dir.name,
                "target": target_str,
                "files_transferred": n_sent,
                "uploaded_ts": time.time(),
            }
            _atomic_write_text(pack_dir / "UPLOADED.ok", json.dumps(receipt, indent=2, ensure_ascii=False), ignore_errors=False)
            if delete_after_upload:
                shutil.rmtree(pack_dir, ignore_errors=True)
                upload_state["uploaded_deleted"] = int(upload_state.get("uploaded_deleted", 0)) + 1
            else:
                upload_state["uploaded_local"] = uploaded_local + 1
            upload_state["pending_count"] = max(0, len(pending) - 1)
            wait_s = 10.0
            last_wait_log_ts = 0.0
            _set("idle", f"已上传 {pack_dir.name}", "", "")
            print(f"[UPLOAD] DONE {pack_dir.name} -> {target_str} (transferred={n_sent}, delete_local={delete_after_upload})", flush=True)
        except Exception as e:
            if stop_event.is_set() or wake_event.is_set():
                continue
            now_t = time.time()
            if _is_server_unreachable_error(e) or (not is_http and isinstance(e, FileNotFoundError)):
                notice = f"上传服务未运行，等待连接 {target_str}（待传 {len(pending)} 包）"
                _set("waiting_server", f"等待上传服务 ({int(wait_s)}s重试)", notice, "")
                if (now_t - last_wait_log_ts) >= 120.0:
                    last_wait_log_ts = now_t
                    print(f"[UPLOAD] WAIT {notice}", flush=True)
                wake_event.wait(wait_s)
                wait_s = min(30.0, wait_s + 5.0)
            elif _is_disk_full_error(e):
                notice = f"接收盘空间不足，等待清理后重试：{target_str}（待传 {len(pending)} 包）"
                _set("warning", "接收盘空间不足", notice, "")
                if (now_t - last_wait_log_ts) >= 120.0:
                    last_wait_log_ts = now_t
                    print(f"[UPLOAD] WARN {notice}", flush=True)
                wake_event.wait(30.0)
            else:
                err_msg = f"[{time.strftime('%H:%M:%S')} {pack_dir.name}] {type(e).__name__}: {e}"
                _set("error", f"上传异常 ({int(wait_s)}s重试)", "", err_msg[:220])
                print(f"[UPLOAD] FAIL {err_msg}", flush=True)
                try:
                    log_f = out_root / "upload_errors.log"
                    with log_f.open("a", encoding="utf-8") as lf:
                        lf.write(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} {err_msg} ===\n")
                except OSError:
                    pass
                wake_event.wait(wait_s)
                wait_s = min(60.0, wait_s * 1.5)


def _safe_commit_dir(src: Path, dst: Path, retries: int = 6) -> None:
    """Windows-safe directory commit: retries rename, then falls back to copytree if Explorer/AV holds a handle."""
    if dst.exists():
        shutil.rmtree(dst, ignore_errors=True)
    last_err: Exception | None = None
    for _ in range(max(1, retries)):
        try:
            src.rename(dst)
            return
        except (PermissionError, OSError) as e:
            last_err = e
            time.sleep(0.5)
    # Fallback when another Windows process (Explorer preview, video player, Defender) locks src
    shutil.copytree(src, dst, dirs_exist_ok=True)
    if not dst.exists():
        raise RuntimeError(f"Failed to commit {src} -> {dst}: {last_err}")
    shutil.rmtree(src, ignore_errors=True)


def _create_renderer_with_retry(
    model: mujoco.MjModel,
    height: int,
    width: int,
    max_geom: int = 12000,
    max_attempts: int = 4,
    lock_file: Path | str | None = None,
) -> mujoco.Renderer:
    """Create MuJoCo offscreen renderer with cross-process lock & backoff retries via gl_backend."""
    return gl_backend.create_renderer_with_retry(
        model,
        height=height,
        width=width,
        max_geom=max_geom,
        max_attempts=max_attempts,
        lock_file=lock_file,
    )


def run_single_episode(
    ep_global_id: int,
    pc_id: str,
    profile: dict,
    wall: WallFrame,
    seed: int,
    out_root: Path,
    use_nvenc: bool | None = None,
    smoke_mode: bool = False,
    progress_cb=None,
    encoder: str | None = None,
    vaapi_device: str | None = None,
) -> dict:
    """Plan, safety-gate, render independent 720p RGB MP4s, write LeRobot v3 parquet, QC & atomically commit."""
    if encoder is not None:
        resolved_encoder = video_encoder.normalize_encoder_name(encoder)
        eff_use_nvenc = resolved_encoder != "libx264"
    elif use_nvenc is False:
        resolved_encoder = "libx264"
        eff_use_nvenc = False
    else:
        resolved_encoder = "auto"
        eff_use_nvenc = True if use_nvenc is None else bool(use_nvenc)

    ep_name = f"ep_{ep_global_id:06d}"
    done_dir = out_root / "episodes" / pc_id / f"{ep_name}_DONE"
    tmp_dir = out_root / "episodes" / pc_id / f"{ep_name}_tmp"
    if done_dir.exists():
        return {"status": "SKIPPED_EXISTS", "ep_dir": str(done_dir)}
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    (tmp_dir / "videos").mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    # 1. Plan & layered zero-collision gate BEFORE rendering a single frame
    pmode = str(profile.get("process_mode") or "vertical_spray")
    full_wall = bool(profile.get("full_wall_mode", True)) and (not smoke_mode)
    if pmode == "vertical_spray":
        model, plan, safety = plan_safe_vertical_episode(profile, wall, base_seed=seed, work_dir=tmp_dir, smoke_mode=smoke_mode, full_wall=full_wall)
    else:
        model, plan, safety = plan_safe_process_episode(profile, wall, base_seed=seed, work_dir=tmp_dir, smoke_mode=smoke_mode, full_wall=full_wall)
    n_frames = int(plan["num_frames"])
    cameras: list[str] = list(profile["cameras"])
    w = int(profile["video_width"])
    h = int(profile["video_height"])
    fps = int(profile["fps"])

    data = mujoco.MjData(model)
    if pmode == "vertical_spray":
        paint_wall = DynamicPaintWall3D(model, wall.width_m, float(profile["wall_height"]), float(plan["sweep_speed"]), seed=plan["seed"])
    else:
        paint_wall = DynamicSurfaceWall3D(model, wall.width_m, float(profile["wall_height"]), float(plan["sweep_speed"]), seed=plan["seed"], process_mode=pmode)
    renderer = _create_renderer_with_retry(
        model,
        height=h,
        width=w,
        max_geom=12000,
        max_attempts=4,
        lock_file=out_root / "status" / ".gl_init.lock",
    )
    gl_backend.make_context_current(renderer)
    paint_wall.upload_if_dirty(renderer._mjr_context)

    opt = mujoco.MjvOption()
    opt.geomgroup[0] = 1
    opt.geomgroup[1] = 1
    opt.geomgroup[2] = 1
    opt.geomgroup[3] = 0

    # Open independent RGB H.264 writers (NO depth maps!)
    cam_set = set(cameras)
    lo_cam = "WristCamera" if "WristCamera" in cam_set else ("LeftCamera" if "LeftCamera" in cam_set else cameras[0])
    mid_cam = "WristCamera" if "WristCamera" in cam_set else ("RightCamera" if "RightCamera" in cam_set else cameras[min(1, len(cameras) - 1)])
    hi_cam = "WristCamera" if "WristCamera" in cam_set else ("TopCamera" if "TopCamera" in cam_set else cameras[-1])
    end_cam = "FollowCamera" if "FollowCamera" in cam_set else ("LeftCamera" if "LeftCamera" in cam_set else cameras[0])

    writers = {
        cname: FFmpegPipeWriter(
            tmp_dir / "videos" / f"{cname}.mp4",
            w,
            h,
            fps=fps,
            is_depth=False,
            use_nvenc=eff_use_nvenc,
            crf_or_cq=23,
            encoder=resolved_encoder,
            vaapi_device=vaapi_device,
        )
        for cname in cameras
    }
    cam_poses_rec = {cname: np.empty((n_frames, 7), dtype=np.float32) for cname in cameras}
    img_stats = RunningImageStats(cameras)

    qpos_arr = plan["qpos"]
    obs_state = plan["obs_state"]
    action = plan["action"]
    tcp_arr = plan["tcp_pose"]
    dir_arr = plan["nozzle_dir"]
    npos_arr = plan.get("nozzle_pos")
    hit_arr = plan["hit_uzr"]
    active_arr = plan["active"]
    mode_arr = plan.get("active_mode")
    phases = plan["phases"]

    # Pick 4 preview checkpoints (low pass, mid pass, top pass, finished wide view)
    lo_act = [i for i, p in enumerate(phases) if "_lower" in p and active_arr[i]]
    hi_act = [i for i, p in enumerate(phases) if "_upper" in p and active_arr[i]]
    fi_lo = lo_act[min(len(lo_act) - 1, len(lo_act) // 4)] if lo_act else 0
    fi_mid = lo_act[len(lo_act) // 2] if lo_act else n_frames // 3
    fi_hi = hi_act[max(0, (len(hi_act) * 3) // 4)] if hi_act else (n_frames * 2) // 3
    fi_end = n_frames - 1
    qc_tiles: list[tuple[str, np.ndarray]] = []
    sheet_cams: list[tuple[str, np.ndarray]] = []

    spray_alpha = 0.0
    try:
        for fi in range(n_frames):
            active = bool(active_arr[fi])
            amode = int(mode_arr[fi]) if mode_arr is not None else (1 if active else 0)
            emit_mist = (pmode == "vertical_spray" and active) or (pmode == "dual_blade_putty_spray" and amode == 1)
            spray_alpha = 1.0 if emit_mist else max(0.0, spray_alpha - 0.50)
            hu, hz, reach = float(hit_arr[fi, 0]), float(hit_arr[fi, 1]), float(hit_arr[fi, 2])
            if pmode == "vertical_spray":
                if active:
                    paint_wall.apply_spray(hu, hz, intensity=1.0)
                else:
                    paint_wall.reset_stroke()
            else:
                if amode > 0:
                    paint_wall.apply_action(hu, hz, amode, intensity=1.0)
                else:
                    paint_wall.reset_stroke()

            data.qpos[:] = qpos_arr[fi]
            mujoco.mj_forward(model, data)
            bp = obs_state[fi, :3]
            base_u = float(np.dot(bp - wall.origin, wall.tangent))
            lv = float(obs_state[fi, 3])
            tcp_pos = tcp_arr[fi, :3]
            mist_pos = npos_arr[fi, :3] if npos_arr is not None else tcp_pos
            ndir = dir_arr[fi]

            cams, poses = make_6_cameras_and_poses(
                wall, base_u, lv, tcp_pos, plan["cam_jitter"], plan["standoff"], plan["work_u_center"], smoke_mode=smoke_mode
            )
            if paint_wall.dirty:
                gl_backend.make_context_current(renderer)
                paint_wall.upload_if_dirty(renderer._mjr_context)

            t_s = fi / float(fps)
            sample_img = (fi % 30 == 0)
            for cname, cam in cams:
                if cname not in cam_set:
                    continue
                cam_poses_rec[cname][fi] = poses[cname]
                renderer.update_scene(data, camera=cam, scene_option=opt)
                if spray_alpha > 0.01:
                    inject_horizontal_spray_mist(renderer._scene, mist_pos, ndir, wall.tangent, reach - 0.008, spray_alpha, t_s)
                rgb = renderer.render()
                writers[cname].write(rgb)
                if sample_img:
                    img_stats.observe(cname, rgb)

                if fi == fi_lo and cname == lo_cam:
                    qc_tiles.append((f"1. Low Pass ({cname}) [f={fi}]", rgb.copy()))
                elif fi == fi_mid and cname == mid_cam:
                    qc_tiles.append((f"2. Mid Pass ({cname}) [f={fi}]", rgb.copy()))
                elif fi == fi_hi and cname == hi_cam:
                    qc_tiles.append((f"3. Top Pass ({cname}) [f={fi}]", rgb.copy()))
                elif fi == fi_end and cname == end_cam:
                    qc_tiles.append((f"4. Finished ({wall.station_id}/{cname}) [f={fi}]", rgb.copy()))

                if fi == fi_hi:
                    sheet_cams.append((cname, rgb.copy()))

            if progress_cb and (fi % 150 == 0 or fi == n_frames - 1):
                progress_cb(fi + 1, n_frames)
    finally:
        for wr in writers.values():
            wr.close()
        renderer.close()

    actual_encoder = (
        next(iter(writers.values())).encoder_name
        if writers
        else resolved_encoder
    )

    # Write LeRobot v3 parquet
    write_episode_parquet(
        tmp_dir / "data.parquet",
        obs_state, action, cam_poses_rec, cameras,
        fps=fps, episode_index=0, start_global_index=0, task_index=0,
    )

    # Save QC preview thumbnails
    if qc_tiles:
        _compose_2x2(qc_tiles, tmp_dir / "qc_preview.png")
    if len(sheet_cams) == len(cameras):
        _compose_cam_grid(sheet_cams, tmp_dir / "qc_cam_check.png")

    # Verify parquet + all independent MP4s + coverage
    io_qc = verify_episode_outputs(tmp_dir, cameras, n_frames, w, h, fps)
    cov_qc = _check_paint_coverage(paint_wall, pmode=pmode)

    # Remove temporary canvas OBJ before committing
    for f in tmp_dir.glob("_canvas_*.obj"):
        f.unlink(missing_ok=True)

    dt = time.perf_counter() - t0
    sim_hours = round((n_frames / fps) / 3600.0, 5)
    ep_meta = {
        "episode_name": ep_name,
        "global_episode_id": ep_global_id,
        "pc_id": pc_id,
        "robot_type": profile["robot_type"],
        "robot_id": profile["robot_id"],
        "task": profile["task_description"],
        "station_id": wall.station_id,
        "seed": plan["seed"],
        "state_sha256": plan["state_sha256"],
        "fps": fps,
        "video_width": w,
        "video_height": h,
        "cameras": cameras,
        "state_names": profile["state_names"],
        "num_frames": n_frames,
        "duration_sec": round(n_frames / fps, 3),
        "duration_min": round(n_frames / fps / 60.0, 3),
        "duration_hours": sim_hours,
        "sim_hours": sim_hours,
        "camera_hours": sim_hours,
        "hours_mode": "sim_1x",
        "render_wall_sec": round(dt, 2),
        "encoder": actual_encoder,
        "perturb": {
            "palette_id": plan.get("palette_id", ""),
            "standoff_m": round(plan["standoff"], 4),
            "base_yaw_deg": round(float(np.degrees(plan["base_yaw"])), 3),
            "sweep_speed_mps": round(plan["sweep_speed"], 4),
            "n_bays": plan["n_bays"],
            "n_cols": plan["n_cols"],
            "left_to_right": plan["left_to_right"],
        },
        "image_stats": img_stats.finalize(),
    }
    (tmp_dir / "episode_meta.json").write_text(json.dumps(ep_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    qc_report = {
        "passed": bool(safety["passed"] and io_qc["passed"] and cov_qc["passed"]),
        "safety": safety,
        "coverage": cov_qc,
        "io": io_qc,
        "render_wall_sec": round(dt, 2),
        "cam_fps": round((n_frames * len(cameras)) / max(dt, 1e-6), 2),
    }
    (tmp_dir / "qc_report.json").write_text(json.dumps(qc_report, indent=2, ensure_ascii=False), encoding="utf-8")

    if not qc_report["passed"]:
        fail_dir = out_root / "episodes" / pc_id / f"{ep_name}_FAILED"
        _safe_commit_dir(tmp_dir, fail_dir)
        raise RuntimeError(f"Episode QC FAILED ({ep_name}): safety={safety}, cov={cov_qc}")

    # Atomic commit (Windows-lock resilient)
    _safe_commit_dir(tmp_dir, done_dir)
    ready_dir = None
    preview_path = str(done_dir / "qc_preview.png")
    if not smoke_mode:
        ready_dir = _export_ready_v3_pack(done_dir, ep_meta, out_root)
        if not (ready_dir / "READY.ok").exists():
            raise RuntimeError(f"Export missing READY.ok: {ready_dir}")
        _write_completed_receipt(out_root, pc_id, ep_global_id, ep_meta, pack_name=ready_dir.name)
        preview_path = str(ready_dir / "qc_preview.png")
        shutil.rmtree(done_dir, ignore_errors=True)
    return {
        "status": "DONE",
        "ep_dir": str(done_dir),
        "ready_v3_dir": str(ready_dir) if ready_dir else "",
        "num_frames": n_frames,
        "encoder": actual_encoder,
        "camera_hours": ep_meta["camera_hours"],
        "render_wall_sec": ep_meta["render_wall_sec"],
        "cam_fps": qc_report["cam_fps"],
        "min_self_mm": safety["min_self_clearance_mm"],
        "min_wall_mm": safety["min_wall_clearance_mm"],
        "preview_path": preview_path,
    }


_FAKE_IP_NETS = (
    ipaddress.ip_network("198.18.0.0/15"),
    ipaddress.ip_network("2001:2::/48"),
)
_PUBLIC_DNS_CACHE: dict[str, tuple[str, float]] = {}
_HB_STATE: dict[str, object] = {"ok_logged": False, "last_warn_ts": 0.0}


def _is_fake_ip(ip: str) -> bool:
    """Return True if ip falls inside common proxy Fake-IP ranges (198.18.0.0/15, 2001:2::/48)."""
    try:
        addr = ipaddress.ip_address(ip.strip())
    except ValueError:
        return False
    return any(addr in net for net in _FAKE_IP_NETS)


def _resolve_public_ipv4(
    hostname: str,
    dns_servers: tuple[str, ...] = ("223.5.5.5", "119.29.29.29"),
    timeout: float = 2.5,
) -> str:
    """Minimal stdlib UDP DNS A-record lookup bypassing local Fake-IP stub resolvers."""
    now = time.time()
    cached = _PUBLIC_DNS_CACHE.get(hostname)
    if cached and (now - cached[1]) < 600.0:
        return cached[0]

    labels = [part.encode("ascii", errors="ignore") for part in hostname.strip(".").split(".") if part]
    if not labels:
        return ""
    txid = os.urandom(2)
    header = txid + struct.pack("!HHHHH", 0x0100, 1, 0, 0, 0)
    qname = b"".join(bytes([len(lb)]) + lb for lb in labels) + b"\x00"
    packet = header + qname + struct.pack("!HH", 1, 1)  # QTYPE=A, QCLASS=IN

    def _skip_name(buf: bytes, pos: int) -> int:
        while pos < len(buf):
            length = buf[pos]
            if length == 0:
                return pos + 1
            if (length & 0xC0) == 0xC0:
                return pos + 2
            pos += 1 + length
        return len(buf)

    for server in dns_servers:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(timeout)
        try:
            sock.sendto(packet, (server, 53))
            resp, _ = sock.recvfrom(1500)
            if len(resp) < 12 or resp[:2] != txid:
                continue
            ancount = struct.unpack("!H", resp[6:8])[0]
            offset = _skip_name(resp, 12) + 4
            for _ in range(ancount):
                offset = _skip_name(resp, offset)
                if offset + 10 > len(resp):
                    break
                rtype, rclass, _ttl, rdlen = struct.unpack("!HHIH", resp[offset:offset + 10])
                offset += 10
                rdata = resp[offset:offset + rdlen]
                offset += rdlen
                if rtype == 1 and rclass == 1 and rdlen == 4:
                    cand = socket.inet_ntoa(rdata)
                    if not _is_fake_ip(cand):
                        _PUBLIC_DNS_CACHE[hostname] = (cand, now)
                        return cand
        except Exception:
            continue
        finally:
            sock.close()
    return ""


class _DirectIPHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection that connects TCP to a pinned IP while keeping TLS SNI/cert validation on host."""

    def __init__(self, host: str, connect_ip: str, port: int = 443, timeout: float = 5.0) -> None:
        self._connect_ip = connect_ip
        super().__init__(host=host, port=port, timeout=timeout, context=ssl.create_default_context())

    def connect(self) -> None:
        raw_sock = socket.create_connection((self._connect_ip, self.port), self.timeout, self.source_address)
        if self._tunnel_host:
            self.sock = raw_sock
            self._tunnel()
        self.sock = self._context.wrap_socket(raw_sock, server_hostname=self.host)


def _post_heartbeat_direct(
    base_url: str,
    data: bytes,
    headers: dict[str, str],
    connect_ip: str,
    timeout: float = 5.0,
    out_response: dict | None = None,
) -> bool:
    parsed = urllib.parse.urlsplit(base_url)
    host = parsed.hostname or ""
    if not host or not connect_ip:
        return False
    is_https = parsed.scheme.lower() == "https"
    port = parsed.port or (443 if is_https else 80)
    path = (parsed.path.rstrip("/") + "/api/heartbeat") or "/api/heartbeat"
    req_headers = dict(headers)
    req_headers["Host"] = parsed.netloc
    conn = (
        _DirectIPHTTPSConnection(host=host, connect_ip=connect_ip, port=port, timeout=timeout)
        if is_https
        else http.client.HTTPConnection(host=connect_ip, port=port, timeout=timeout)
    )
    try:
        conn.request("POST", path, body=data, headers=req_headers)
        resp = conn.getresponse()
        body = resp.read()
        if 200 <= resp.status < 300:
            if out_response is not None and body:
                try:
                    parsed_obj = json.loads(body.decode("utf-8"))
                    if isinstance(parsed_obj, dict):
                        out_response.clear()
                        out_response.update(parsed_obj)
                except Exception:
                    pass
            return True
        return False
    finally:
        conn.close()


def _read_code_version() -> str:
    for cand in (ROOT / "VERSION.json", PROD_DIR / "VERSION.json"):
        if cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                ver = str(data.get("version") or "").strip()
                if ver:
                    return ver
            except Exception:
                pass
    return "dev"


def _download_vps_file(
    url: str,
    rel_path: str,
    dst_path: Path,
    expected_sha256: str = "",
    user: str = "",
    password: str = "",
    resolve_ip: str = "",
    timeout: float = 60.0,
) -> tuple[bool, str]:
    """Authenticated GET download from VPS with https->http fallback, Fake-IP bypass & SHA-256 verification."""
    if not url:
        return False, "empty monitor_url"
    headers: dict[str, str] = {}
    if user:
        tok = base64.b64encode(f"{user}:{password}".encode("utf-8")).decode("ascii")
        headers["Authorization"] = f"Basic {tok}"
    candidates = [url]
    if url.lower().startswith("https://"):
        candidates.append("http://" + url[8:])

    pinned_ip = resolve_ip.strip()
    if not pinned_ip:
        parsed = urllib.parse.urlsplit(url)
        host = parsed.hostname or ""
        if host:
            try:
                for info in socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM):
                    if _is_fake_ip(str(info[4][0])):
                        pinned_ip = _resolve_public_ipv4(host)
                        break
            except Exception:
                pass

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dst_path.with_name(dst_path.name + ".part")
    last_err = ""
    for base in candidates:
        parsed = urllib.parse.urlsplit(base)
        host = parsed.hostname or ""
        is_https = parsed.scheme.lower() == "https"
        port = parsed.port or (443 if is_https else 80)
        req_path = (parsed.path.rstrip("/") + "/" + rel_path.lstrip("/"))
        req_headers = dict(headers)
        req_headers["Host"] = parsed.netloc
        conn = None
        try:
            if pinned_ip:
                conn = (
                    _DirectIPHTTPSConnection(host=host, connect_ip=pinned_ip, port=port, timeout=timeout)
                    if is_https
                    else http.client.HTTPConnection(host=pinned_ip, port=port, timeout=timeout)
                )
            else:
                conn = _http_open(parsed, timeout=timeout)
            conn.request("GET", req_path, headers=req_headers)
            resp = conn.getresponse()
            if resp.status != 200:
                resp.read()
                last_err = f"HTTP {resp.status}"
                continue
            hasher = hashlib.sha256()
            with part_path.open("wb") as out_f:
                while True:
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    hasher.update(chunk)
            actual_sha = hasher.hexdigest().lower()
            if expected_sha256 and actual_sha != expected_sha256.strip().lower():
                part_path.unlink(missing_ok=True)
                return False, f"SHA-256 mismatch ({actual_sha[:12]} != {expected_sha256[:12]})"
            os.replace(part_path, dst_path)
            return True, actual_sha
        except Exception as exc:
            part_path.unlink(missing_ok=True)
            last_err = f"{type(exc).__name__}: {exc}"
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass
    return False, last_err or "download failed"


def _send_heartbeat(
    url: str,
    payload: dict,
    user: str = "",
    password: str = "",
    resolve_ip: str = "",
    out_response: dict | None = None,
) -> bool:
    if not url:
        return False
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if user:
        tok = base64.b64encode(f"{user}:{password}".encode("utf-8")).decode("ascii")
        headers["Authorization"] = f"Basic {tok}"
    candidates = [url]
    if url.lower().startswith("https://"):
        candidates.append("http://" + url[8:])

    pinned_ip = resolve_ip.strip()
    last_err = ""

    def _mark_ok(via: str) -> None:
        if not _HB_STATE["ok_logged"]:
            _HB_STATE["ok_logged"] = True
            print(f"[MONITOR] Heartbeat OK -> {via}", flush=True)

    # 1. Explicit pinned IP: try SNI direct-IP first to avoid Fake-IP timeouts.
    if pinned_ip:
        for base in candidates:
            try:
                if _post_heartbeat_direct(base, data, headers, pinned_ip, timeout=5.0, out_response=out_response):
                    _mark_ok(f"{base} (direct {pinned_ip})")
                    return True
            except Exception as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                continue

    # 2. Normal system DNS / urllib path.
    for base in candidates:
        try:
            endpoint = base.rstrip("/") + "/api/heartbeat"
            req = urllib.request.Request(endpoint, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                if 200 <= getattr(resp, "status", 200) < 300:
                    if out_response is not None:
                        try:
                            raw_b = resp.read()
                            if raw_b:
                                parsed_obj = json.loads(raw_b.decode("utf-8"))
                                if isinstance(parsed_obj, dict):
                                    out_response.clear()
                                    out_response.update(parsed_obj)
                        except Exception:
                            pass
                    _mark_ok(base)
                    return True
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            continue

    # 3. Auto-fallback if system DNS resolved hostname to a proxy Fake-IP.
    if not pinned_ip:
        parsed = urllib.parse.urlsplit(url)
        host = parsed.hostname or ""
        has_fake_ip = False
        if host:
            try:
                for info in socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM):
                    if _is_fake_ip(str(info[4][0])):
                        has_fake_ip = True
                        break
            except Exception:
                pass
        if has_fake_ip:
            real_ip = _resolve_public_ipv4(host)
            if real_ip:
                for base in candidates:
                    try:
                        if _post_heartbeat_direct(base, data, headers, real_ip, timeout=5.0, out_response=out_response):
                            _mark_ok(f"{base} (auto-direct {real_ip}, bypassed Fake-IP)")
                            return True
                    except Exception as exc:
                        last_err = f"{type(exc).__name__}: {exc}"
                        continue

    now = time.time()
    if (now - float(_HB_STATE["last_warn_ts"] or 0.0)) >= 60.0:
        _HB_STATE["last_warn_ts"] = now
        print(f"[MONITOR] Heartbeat failed for {url}: {last_err or 'unknown error'}", flush=True)
    return False


def _default_pc_id() -> str:
    host = "".join(ch for ch in socket.gethostname() if ch.isalnum() or ch in "-_") or "AUTO"
    mac4 = f"{uuid.getnode() & 0xFFFF:04X}"
    return f"PC-{host}-{mac4}"


def _is_valid_lan_ip(ip: str) -> bool:
    return platform_hw.is_valid_lan_ip(ip)


def _parse_ipconfig_text(text: str) -> dict[str, dict]:
    """Backward-compatible wrapper delegating to platform_hw.parse_ipconfig_text."""
    return platform_hw.parse_ipconfig_text(text)


def _select_primary_lan_ip(
    ips: set[str],
    outbound_ip: str = "",
    adapter_info: dict[str, dict] | None = None,
) -> tuple[str, list[str]]:
    """Backward-compatible wrapper delegating to platform_hw.select_primary_lan_ip."""
    return platform_hw.select_primary_lan_ip(ips, outbound_ip=outbound_ip, adapter_info=adapter_info)


def _detect_lan_ips() -> tuple[str, list[str]]:
    """Backward-compatible wrapper delegating to platform_hw.detect_lan_ips."""
    return platform_hw.detect_lan_ips()


def _vdc_base2(n: int) -> float:
    """Base-2 Van der Corput radical inverse: 0, 1/2, 1/4, 3/4, 1/8, 5/8, 3/8, 7/8, ..."""
    v = 0.0
    denom = 1.0
    while n > 0:
        denom *= 2.0
        n, rem = divmod(n, 2)
        if rem:
            v += 1.0 / denom
    return v


def _shuffle_stations_for_pc(stations: list[WallFrame], pc_id: str) -> list[WallFrame]:
    """Fixed global deterministic shuffle + Base-2 Van der Corput ring start offset.
    Maximizes non-overlapping wall coverage across 2..8 PCs without risking skipped walls.
    """
    ordered = list(stations)
    random.Random(20261227).shuffle(ordered)
    if not ordered:
        return ordered
    m = re.fullmatch(r"PC-0*(\d{1,3})", pc_id.strip(), flags=re.IGNORECASE)
    if m:
        rank = max(0, int(m.group(1)) - 1)
    else:
        rank = int.from_bytes(hashlib.sha256(f"vdc::{pc_id}".encode("utf-8")).digest()[:2], "little") % len(ordered)
    offset = int(round(_vdc_base2(rank) * len(ordered))) % len(ordered)
    return ordered[offset:] + ordered[:offset]


def _export_ready_v3_pack(done_dir: Path, ep_meta: dict, out_root: Path) -> Path:
    """Atomically wrap a completed single-wall episode into a standalone machine-free LeRobot v3.0 pack."""
    ready_root = out_root / "ready_to_copy"
    ready_root.mkdir(parents=True, exist_ok=True)
    rtype = str(ep_meta.get("robot_type", "")).lower()
    rid = str(ep_meta.get("robot_id", "")).lower()
    rtag = f"{rtype} {rid}"
    if "putty" in rtag:
        prefix = "putty"
    elif "sand" in rtag:
        prefix = "sand"
    elif "spray" in rtag:
        prefix = "spray"
    else:
        prefix = re.sub(r"[^A-Za-z0-9]+", "_", str(ep_meta.get("robot_id", "wall"))).strip("_") or "wall"
    ts_tag = time.strftime("%Y%m%d_%H%M%S", time.localtime())
    sha8 = str(ep_meta.get("state_sha256") or uuid.uuid4().hex)[:8]
    pack_name = f"{prefix}_{ep_meta['station_id']}_{ts_tag}_{sha8}_v3"
    final_dir = ready_root / pack_name
    tmp_dir = ready_root / f"{pack_name}_tmp"
    if final_dir.exists() and (final_dir / "READY.ok").exists():
        return final_dir
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    # Single-episode staging folder for assemble_dataset
    stage_root = ready_root / f"_stage_{pack_name}"
    if stage_root.exists():
        shutil.rmtree(stage_root, ignore_errors=True)
    stage_ep = stage_root / done_dir.name
    stage_root.mkdir(parents=True, exist_ok=True)
    shutil.copytree(done_dir, stage_ep)
    try:
        assemble_dataset(stage_root, tmp_dir)
    finally:
        shutil.rmtree(stage_root, ignore_errors=True)
    for fn in ("qc_preview.png", "qc_cam_check.png", "qc_6cam_check.png", "qc_report.json"):
        src = done_dir / fn
        if src.exists():
            shutil.copy2(src, tmp_dir / fn)
    fps = float(ep_meta.get("fps") or 30.0)
    nf = int(ep_meta.get("num_frames") or 0)
    dur_h = round(nf / max(fps, 1.0) / 3600.0, 5) if nf > 0 else round(_true_sim_hours(ep_meta, fps), 5)
    dur_sec = round(nf / max(fps, 1.0), 3) if nf > 0 else round(dur_h * 3600.0, 3)
    dur_min = round(dur_sec / 60.0, 3)
    # Export sanitized episode_meta.json with NO machine identifiers & clear single-video duration
    clean_meta = {
        k: v for k, v in ep_meta.items()
        if k not in ("pc_id", "global_episode_id", "camera_hours", "sim_hours", "hours_mode")
    }
    clean_meta["episode_name"] = pack_name
    clean_meta["duration_sec"] = dur_sec
    clean_meta["duration_min"] = dur_min
    clean_meta["duration_hours"] = dur_h
    (tmp_dir / "episode_meta.json").write_text(json.dumps(clean_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (tmp_dir / "READY.ok").write_text(
        json.dumps(
            {
                "pack_name": pack_name,
                "robot_type": ep_meta.get("robot_type", ""),
                "station_id": ep_meta["station_id"],
                "num_frames": nf,
                "fps": int(fps) if fps.is_integer() else fps,
                "num_cameras": len(ep_meta.get("cameras") or []),
                "duration_sec": dur_sec,
                "duration_min": dur_min,
                "duration_hours": dur_h,
                "state_sha256": ep_meta.get("state_sha256", ""),
                "ready_ts": time.time(),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    _safe_commit_dir(tmp_dir, final_dir)
    return final_dir


def _fmt_duration(sec: float) -> str:
    s = max(0, int(sec))
    if s < 60:
        return f"{s}s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m}m {s}s"
    h, m = divmod(m, 60)
    if h < 24:
        return f"{h}h {m}m"
    d, h = divmod(h, 24)
    return f"{d}d {h}h {m}m"


def _write_local_status_html(out_root: Path, hb: dict, ready_packs: list[str]) -> None:
    uptime_str = _fmt_duration(time.time() - float(hb.get("started_ts") or time.time()))
    prev_html = f'<img style="max-width:640px;border-radius:6px;margin-top:10px" src="data:image/jpeg;base64,{hb["preview_b64"]}"/>' if hb.get("preview_b64") else "<p style='color:#8b949e'>等待首面墙体完成后显示质检缩略图...</p>"
    items = "".join(f"<li><code>{p}</code></li>" for p in reversed(ready_packs[-30:])) or "<li>暂无已交付包</li>"
    up_line = ""
    if hb.get("upload_target"):
        ust = str(hb.get("upload_status") or "")
        if ust in ("waiting_server", "warning"):
            up_note = f" &nbsp;|&nbsp; <span style='color:#f2cc60'>⚠ {hb.get('upload_notice') or hb.get('upload_state', '')}</span>"
        elif hb.get("upload_error"):
            up_note = f" &nbsp;|&nbsp; <span style='color:#f85149'>{hb['upload_error']}</span>"
        else:
            up_note = ""
        up_line = f"<p><b>自动汇总上传：</b>已传 {hb.get('uploaded_packs', 0)} / 待传 {hb.get('pending_uploads', 0)} &nbsp;|&nbsp; <b>目标：</b><code>{hb.get('upload_target')}</code> &nbsp;|&nbsp; <b>状态：</b>{hb.get('upload_state', '-')}{up_note}</p>"
    perf_parts = []
    if hb.get("cpu_pct") is not None:
        perf_parts.append(f"CPU {hb['cpu_pct']:.1f}%")
    if hb.get("ram_total_gb"):
        perf_parts.append(f"内存 {hb.get('ram_used_gb', 0):.1f}/{hb['ram_total_gb']:.1f}G ({hb.get('ram_pct', 0):.0f}%)")
    if hb.get("gpu_util_pct") is not None:
        v_str = f" · 显存 {hb['vram_used_mb']/1024:.1f}/{hb['vram_total_mb']/1024:.1f}G" if hb.get("vram_total_mb") else ""
        t_str = f" · {hb['gpu_temp_c']}°C" if hb.get("gpu_temp_c") is not None else ""
        perf_parts.append(f"GPU {hb['gpu_util_pct']}%{v_str}{t_str}")
    perf_line = f"<p><b>实时硬件占用：</b>{' &nbsp;|&nbsp; '.join(perf_parts)}</p>" if perf_parts else ""
    ready_display = "ready_to_copy\\" if os.name == "nt" else "ready_to_copy/"
    gl_tag = f" · GL={hb['gl_backend']}" if hb.get("gl_backend") else ""
    enc_tag = f" · 编码={hb['encoder_summary']}" if hb.get("encoder_summary") else ""
    html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta http-equiv="refresh" content="5">
<title>{hb['pc_id']} 实时生产状态</title>
<style>body{{font-family:'Microsoft YaHei','PingFang SC','Noto Sans CJK SC',system-ui,sans-serif;background:#0f1419;color:#e6edf3;margin:22px}}
.box{{background:#161d26;border:1px solid #263241;border-radius:8px;padding:14px 18px;margin-bottom:14px}}
b{{color:#3fb950}} code{{color:#79c0ff}}</style></head><body>
<h2>本机实时生产状态 — {hb['pc_id']}（每 5 秒自动刷新）</h2>
<div class="box">
  <p><b>已完成交付包：</b>{len(ready_packs)} 面墙 &nbsp;|&nbsp; <b>累计实录时长：</b>{hb['camera_hours']:.2f} / {hb['target_hours']:.0f} h &nbsp;|&nbsp; <b>已运行时长：</b>{uptime_str} &nbsp;|&nbsp; <b>失败重试：</b>{hb['failed_episodes']}</p>
  <p><b>实录速度：</b>{hb['vid_min_per_hr']:.0f} min/h &nbsp;|&nbsp; <b>GPU：</b>{hb['gpu_name']} ({hb['workers']} 路 · {hb.get('num_cameras', 3)}视角{gl_tag}{enc_tag}) &nbsp;|&nbsp; <b>磁盘剩余：</b>{hb['free_disk_gb']:.1f} GB</p>
  {perf_line}
  <p><b>当前任务：</b>{hb['current']}</p>
  {up_line}
  <p><b>随时拷贝目录：</b><code>{ready_display}</code>（含 <code>READY.ok</code> 即表示已完成、可立刻拷走）</p>
  {prev_html}
</div>
<div class="box"><h3>最近已完成可拷贝的 LeRobot v3.0 墙面交付包</h3><ul>{items}</ul></div>
</body></html>"""
    _atomic_write_text(out_root / "live_status.html", html, ignore_errors=True)


def _worker_entry(args_dict: dict) -> None:
    """Standalone child worker loop."""
    wid = args_dict["worker_id"]
    n_workers = args_dict["n_workers"]
    slot_stride = max(1, int(args_dict.get("slot_stride") or n_workers))
    pc_id = args_dict["pc_id"]
    encoder_pref = str(
        args_dict.get("encoder")
        or ("auto" if args_dict.get("use_nvenc", True) else "libx264")
    )
    vaapi_device = args_dict.get("vaapi_device") or None
    use_nvenc = bool(
        args_dict.get(
            "use_nvenc",
            video_encoder.normalize_encoder_name(encoder_pref) != "libx264",
        )
    )
    profile = load_robot_profile(Path(args_dict["profile"]))
    stations = _shuffle_stations_for_pc(load_wall_stations(Path(args_dict["stations"])), pc_id)
    out_root = Path(args_dict["out_dir"])
    target_hours = float(args_dict["target_hours"])
    status_file = out_root / "status" / f"{pc_id}_w{wid}.json"
    control_cmd_file = out_root / "status" / "control_cmd.json"
    status_file.parent.mkdir(parents=True, exist_ok=True)
    base_offset = _pc_shard_offset(pc_id)

    def _read_control_cmd() -> dict:
        if not control_cmd_file.exists():
            return {}
        try:
            obj = json.loads(control_cmd_file.read_text(encoding="utf-8"))
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}

    last_preview_b64 = ""
    last_err_sticky = ""

    def _write_st(state: str, cur_ep: str, done_cnt: int, fail_cnt: int, cam_hrs: float, speed_min_h: float, last_err: str = "", preview_b64: str = "", clear_err: bool = False):
        nonlocal last_preview_b64, last_err_sticky
        if preview_b64:
            last_preview_b64 = preview_b64
        if clear_err:
            last_err_sticky = ""
        elif last_err:
            last_err_sticky = last_err
        payload = {
            "worker_id": wid,
            "state": state,
            "encoder": video_encoder.normalize_encoder_name(encoder_pref),
            "current_ep": cur_ep,
            "done_episodes": done_cnt,
            "failed_episodes": fail_cnt,
            "camera_hours": round(cam_hrs, 4),
            "vid_min_per_hr": round(speed_min_h, 1),
            "last_error": last_err_sticky,
            "updated_ts": time.time(),
        }
        if last_preview_b64:
            payload["preview_b64"] = last_preview_b64
        _atomic_write_text(status_file, json.dumps(payload), ignore_errors=True)

    # Resume scan for this worker's shard
    done_cnt = 0
    cam_hrs = 0.0
    fail_cnt = 0
    idx = wid
    t_start = time.perf_counter()
    session_hrs = 0.0
    while True:
        ep_global_id = base_offset + idx
        ep_done = out_root / "episodes" / pc_id / f"ep_{ep_global_id:06d}_DONE"
        ledger_f = out_root / "completed_ledger" / f"{pc_id}_ep_{ep_global_id:06d}.json"
        ready_matches = list((out_root / "ready_to_copy").glob(f"{pc_id}_ep{ep_global_id:06d}_*_v3/READY.ok")) if (out_root / "ready_to_copy").exists() else []
        if ledger_f.exists():
            try:
                rec_obj = json.loads(ledger_f.read_text(encoding="utf-8"))
                done_cnt += 1
                cam_hrs += _true_sim_hours(rec_obj)
                if ep_done.exists():
                    shutil.rmtree(ep_done, ignore_errors=True)
                idx += slot_stride
                continue
            except Exception:
                pass
        if ep_done.exists() or ready_matches:
            meta_f = ep_done / "episode_meta.json"
            if ready_matches:
                ready_obj = json.loads(ready_matches[0].read_text(encoding="utf-8"))
                _write_completed_receipt(
                    out_root, pc_id, ep_global_id, ready_obj,
                    pack_name=ready_obj.get("pack_name") or ready_matches[0].parent.name,
                )
                if ep_done.exists():
                    shutil.rmtree(ep_done, ignore_errors=True)
                done_cnt += 1
                cam_hrs += _true_sim_hours(ready_obj)
            elif meta_f.exists():
                done_cnt += 1
                ep_meta_obj = json.loads(meta_f.read_text(encoding="utf-8"))
                cam_hrs += _true_sim_hours(ep_meta_obj)
                try:
                    ready_dir = _export_ready_v3_pack(ep_done, ep_meta_obj, out_root)
                    if (ready_dir / "READY.ok").exists():
                        _write_completed_receipt(out_root, pc_id, ep_global_id, ep_meta_obj, pack_name=ready_dir.name)
                        shutil.rmtree(ep_done, ignore_errors=True)
                except Exception:
                    pass
            idx += slot_stride
            continue

        # Safe control checkpoints between episodes (never interrupts an active render or commit)
        ctrl_cmd = _read_control_cmd()
        if ctrl_cmd.get("pending_update"):
            _write_st("UPDATE_DRAINED", "-", done_cnt, fail_cnt, cam_hrs, 0.0)
            break
        if ctrl_cmd.get("pending_switch"):
            _write_st("SWITCH_DRAINED", "-", done_cnt, fail_cnt, cam_hrs, 0.0)
            break
        ctrl_mode = str(ctrl_cmd.get("run_mode") or "produce_and_upload")
        if ctrl_mode == "upload_only":
            _write_st("UPLOAD_ONLY", "-", done_cnt, fail_cnt, cam_hrs, 0.0)
            break
        if ctrl_mode == "paused":
            _write_st("PAUSED", "-", done_cnt, fail_cnt, cam_hrs, 0.0)
            break
        if wid >= int(ctrl_cmd.get("target_workers", n_workers)):
            _write_st("SCALED_DOWN", "-", done_cnt, fail_cnt, cam_hrs, 0.0)
            break
        if ctrl_cmd.get("target_reached") is True:
            _write_st("TARGET_REACHED", "-", done_cnt, fail_cnt, cam_hrs, 0.0)
            break
        if "target_reached" not in ctrl_cmd and cam_hrs >= target_hours / max(1, n_workers):
            _write_st("TARGET_REACHED", "-", done_cnt, fail_cnt, cam_hrs, 0.0)
            break

        st_wall = stations[idx % len(stations)]
        seed = _episode_seed(pc_id, ep_global_id)
        ep_name = f"ep_{ep_global_id:06d}"
        n_cams = len(profile["cameras"])
        fps_f = float(profile["fps"])
        _write_st(
            "RUNNING",
            f"{st_wall.station_id} planning...",
            done_cnt,
            fail_cnt,
            cam_hrs,
            (session_hrs * 60.0) / max((time.perf_counter() - t_start) / 3600.0, 1e-4),
        )
        last_cb_ts = [0.0]

        def _on_progress(fi_done: int, total_f: int) -> None:
            now_p = time.perf_counter()
            if (now_p - last_cb_ts[0]) < 5.0 and fi_done < total_f and fi_done > 1:
                return
            last_cb_ts[0] = now_p
            pct = int(100.0 * fi_done / max(total_f, 1))
            cur_sim_h = (fi_done / fps_f) / 3600.0
            elapsed_h = max((now_p - t_start) / 3600.0, 1e-4)
            live_spd = ((session_hrs + cur_sim_h) * 60.0) / elapsed_h
            _write_st(
                "RUNNING",
                f"{st_wall.station_id} {pct}% ({fi_done}/{total_f})",
                done_cnt,
                fail_cnt,
                cam_hrs,
                live_spd,
            )

        try:
            res = run_single_episode(
                ep_global_id, pc_id, profile, st_wall, seed, out_root,
                use_nvenc=use_nvenc, smoke_mode=False, progress_cb=_on_progress,
                encoder=encoder_pref, vaapi_device=vaapi_device,
            )
            done_cnt += 1
            ep_h = float(res.get("camera_hours", 0.0))
            cam_hrs += ep_h
            session_hrs += ep_h
            prev_b64 = ""
            pp = res.get("preview_path")
            if pp and Path(pp).exists():
                # Keep heartbeat thumbnail tiny (~35KB JPEG)
                im = Image.open(pp).resize((480, 270), Image.Resampling.LANCZOS)
                import io
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=62)
                prev_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            spd = (session_hrs * 60.0) / max((time.perf_counter() - t_start) / 3600.0, 1e-4)
            _write_st("RUNNING", ep_name, done_cnt, fail_cnt, cam_hrs, spd, preview_b64=prev_b64, clear_err=True)
            print(f"[{pc_id} W{wid}] DONE {ep_name} ({st_wall.station_id}) | {res['cam_fps']} cam-fps | self={res['min_self_mm']}mm wall={res['min_wall_mm']}mm | total={cam_hrs:.3f}h", flush=True)
        except Exception as e:
            fail_cnt += 1
            raw_err = f"{type(e).__name__}: {e}"
            is_gl_err = ("gladloadgl" in raw_err.lower()) or ("glcontext" in raw_err.lower())
            if is_gl_err:
                err_msg = f"[{time.strftime('%H:%M:%S')} {ep_name}] gladLoadGL error（Windows 远程桌面断开或锁屏会丢失显卡上下文，请用向日葵/ToDesk 或 tscon 切回本地桌面）"
            else:
                err_msg = f"[{time.strftime('%H:%M:%S')} {ep_name}] {raw_err}"
            print(f"[{pc_id} W{wid}] FAIL {ep_name}: {err_msg}", flush=True)
            try:
                err_log = out_root / "worker_errors.log"
                with err_log.open("a", encoding="utf-8") as ef:
                    ef.write(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} [{pc_id} W{wid}] {err_msg} ===\n")
                    ef.write(traceback.format_exc() + "\n")
            except OSError:
                pass
            _write_st("RETRYING", ep_name, done_cnt, fail_cnt, cam_hrs, 0.0, last_err=err_msg[:220])
            if is_gl_err:
                # Exit child with rc=2 so supervisor respawns a FRESH process with clean WGL/GLFW state!
                time.sleep(10.0)
                raise SystemExit(2)
            time.sleep(1.0)
        idx += slot_stride


def _parse_gpu_ids(raw: str | list | None) -> list[int] | None:
    if raw is None:
        return None
    if isinstance(raw, list):
        vals = [int(x) for x in raw if str(x).strip() != ""]
        return vals or None
    s = str(raw).strip()
    if not s:
        return None
    vals = [int(tok.strip()) for tok in s.split(",") if tok.strip() != ""]
    return vals or None


def main() -> None:
    cfg_file = ROOT / "machine_config.json"
    mcfg = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.exists() else {}

    cfg_gpu_ids = mcfg.get("gpu_ids")
    default_gpu_ids = (
        ",".join(str(x) for x in cfg_gpu_ids)
        if isinstance(cfg_gpu_ids, list)
        else str(cfg_gpu_ids or "")
    )
    encoder_choices = sorted(
        {
            "auto",
            "nvenc",
            "amf",
            "qsv",
            "vaapi",
            "mf",
            "x264",
            "h264_nvenc",
            "h264_amf",
            "h264_qsv",
            "h264_vaapi",
            "h264_mf",
            "libx264",
        }
        | set(getattr(video_encoder, "ENCODER_ALIASES", {}).keys())
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--pc-id", type=str, default=str(mcfg.get("pc_id") or _default_pc_id()))
    parser.add_argument("--pc-label", type=str, default=str(mcfg.get("pc_label") or ""))
    parser.add_argument("--profile", type=Path, default=ROOT / str(mcfg.get("profile") or "configs/robots/p320_max_spray.yaml"))
    parser.add_argument("--approved-stations", type=Path, default=ROOT / str(mcfg.get("approved_stations") or "configs/wall_stations_3m2.json"))
    parser.add_argument("--out-dir", type=Path, default=ROOT / str(mcfg.get("out_dir") or "output_data"))
    parser.add_argument("--workers", type=str, default=str(mcfg.get("workers") or "auto"))
    parser.add_argument("--encoder", type=str, choices=encoder_choices, default=str(mcfg.get("encoder") or "auto"))
    parser.add_argument("--gl-backend", type=str, choices=list(gl_backend.GL_BACKENDS), default=str(mcfg.get("gl_backend") or "auto"))
    parser.add_argument("--gpu-ids", type=str, default=default_gpu_ids, help="Optional comma-separated GPU indices, e.g. 0,1")
    parser.add_argument("--target-hours", type=float, default=float(mcfg.get("target_hours", 250.0)), help="Target total camera-hours for this PC")
    parser.add_argument("--monitor-url", type=str, default=str(mcfg.get("monitor_url") or ""))
    parser.add_argument("--monitor-user", type=str, default=str(mcfg.get("monitor_user") or ""))
    parser.add_argument("--monitor-pass", type=str, default=str(mcfg.get("monitor_pass") or ""))
    parser.add_argument("--monitor-resolve-ip", type=str, default=str(mcfg.get("monitor_resolve_ip") or ""), help="Optional pinned public IP for monitor SNI direct-IP connect (bypasses Fake-IP TUN proxies)")
    parser.add_argument("--upload-target", type=str, default=str(mcfg.get("upload_target") or ""))
    parser.add_argument("--upload-user", type=str, default=str(mcfg.get("upload_user") or mcfg.get("monitor_user") or "kelan"))
    parser.add_argument("--upload-pass", type=str, default=str(mcfg.get("upload_pass") or mcfg.get("monitor_pass") or "kelan@123"))
    parser.add_argument("--delete-after-upload", action="store_true", default=bool(mcfg.get("delete_after_upload", False)))
    parser.add_argument("--smoke-test", action="store_true", help="Run 2 short vertical-spray episodes + LeRobot v3 merge")
    parser.add_argument("--_child-config", type=str, default="", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._child_config:
        _worker_entry(json.loads(args._child_config))
        return

    gpu_ids = _parse_gpu_ids(args.gpu_ids)
    hw = _detect_hardware(
        encoder_pref=args.encoder,
        gl_backend_pref=args.gl_backend,
        gpu_ids=gpu_ids,
    )
    raw_gpus = platform_hw.detect_gpus()
    if gpu_ids:
        id_set = set(gpu_ids)
        raw_gpus = [g for g in raw_gpus if g.index in id_set] or raw_gpus
    lan_ip, lan_ips = _detect_lan_ips()
    ready_hint = "output_data\\ready_to_copy\\" if os.name == "nt" else "output_data/ready_to_copy/"
    print("=" * 64)
    print("  墙面交付一键全自动生产（零输入、断电自动续跑、外网可上报）")
    if lan_ip:
        print(f"  本机局域网IP: {lan_ip}" + (f"  (备注: {args.pc_label.strip()})" if args.pc_label.strip() else ""))
    if args.monitor_url:
        print(f"  总控监控地址: {args.monitor_url}  (账号: {args.monitor_user or '-'})")
    if args.upload_target.strip():
        keep_mode = "校验后自动删本地包" if args.delete_after_upload else "保留本地副本"
        print(f"  自动汇总目标: {args.upload_target.strip()}  ({keep_mode})")
    print(f"  每完成一整面墙，自动导出独立 LeRobot v3.0 包至 {ready_hint}")
    print("  可随时双击“查看实时进度.bat”打开本机进度页")
    print("=" * 64)
    print(f"=== Wall Delivery Worker | PC={args.pc_id} ===")
    print(f"  OS: {hw.get('os_name', '')} | GL: {hw.get('gl_backend', '')} | Vendor: {hw.get('gpu_vendor', '')}")
    print(
        f"  GPU: {hw['gpu_name']} ({hw['vram_mb']} MB, count={hw.get('gpu_count', 0)}) | "
        f"NVENC={hw['has_nvenc']} | Encoder={hw.get('selected_encoder', '')} ({hw.get('encoder_summary', '')})"
    )
    print(f"  CPU: {hw['cpu_name'] or '-'} ({hw['cpu_logical']} threads) | RAM: {hw['ram_total_gb']} GB")
    hw_enc_w = int(hw.get("hw_enc_workers", hw.get("nvenc_workers", 0)))
    print(
        f"  Recommended: {hw['recommended_workers']} workers "
        f"({hw_enc_w} {hw.get('selected_encoder', 'HW')} + {max(0, hw['recommended_workers'] - hw_enc_w)} x264 -threads 2) "
        f"[caps: cpu={hw['cpu_cap']}, vram={hw['vram_cap'] or '-'}, ram={hw['ram_cap']}]"
    )

    out_root = args.out_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    profile = load_robot_profile(args.profile)
    stations = load_wall_stations(args.approved_stations)

    if args.smoke_test:
        print(f"\n[SMOKE TEST] Running 2 short unique vertical-spray episodes (independent 720p RGB MP4s each) ...")
        smoke_dir = out_root / f"smoke_{args.pc_id}"
        if smoke_dir.exists():
            shutil.rmtree(smoke_dir)
        ep_ids = [900001, 900002]
        results = []
        for i, eid in enumerate(ep_ids):
            st_wall = stations[i % min(2, len(stations))]
            seed = _episode_seed(args.pc_id, eid)
            res = run_single_episode(
                eid, args.pc_id, profile, st_wall, seed, smoke_dir,
                use_nvenc=(hw.get("selected_encoder") == "h264_nvenc"),
                smoke_mode=True,
                encoder=hw.get("selected_encoder", args.encoder),
                vaapi_device=hw.get("vaapi_device"),
            )
            results.append(res)
            print(
                f"  Episode {eid} ({st_wall.station_id}): {res['status']} | {res['num_frames']}f | "
                f"enc={res.get('encoder', '-')} | {res['cam_fps']} cam-fps | "
                f"self={res['min_self_mm']}mm wall={res['min_wall_mm']}mm | wall_time={res['render_wall_sec']}s"
            )
        merged_dir = smoke_dir / "lerobot_v3_smoke"
        print("\n[SMOKE TEST] Merging into LeRobot v3.0 dataset ...")
        summary = assemble_dataset(smoke_dir / "episodes", merged_dir)
        # Verify state uniqueness between the 2 smoke episodes
        m0 = json.loads((Path(results[0]["ep_dir"]) / "episode_meta.json").read_text(encoding="utf-8"))
        m1 = json.loads((Path(results[1]["ep_dir"]) / "episode_meta.json").read_text(encoding="utf-8"))
        assert m0["state_sha256"] != m1["state_sha256"], "DUPLICATE TRAJECTORIES!"
        print(f"\n=== SMOKE TEST PASS! ===")
        print(f"  Unique trajectories confirmed: {m0['state_sha256'][:12]} != {m1['state_sha256'][:12]}")
        print(f"  Merged LeRobot v3.0 dataset: {merged_dir}")
        print(f"  QC previews: {Path(results[0]['ep_dir']) / 'qc_preview.png'}")
        print(f"               {Path(results[0]['ep_dir']) / 'qc_6cam_check.png'}")
        return

    n_workers = hw["recommended_workers"] if args.workers == "auto" else max(1, int(args.workers))
    worker_encoders = video_encoder.plan_worker_encoders(
        n_workers,
        hw["selected_encoder"],
        max(1, int(hw.get("gpu_count", 1) or 1)),
    )
    hw_gpus: list[dict] = list(hw.get("gpus") or [])

    # Clean leftover staging / temp dirs in ready_to_copy from interrupted exports
    ready_root = out_root / "ready_to_copy"
    if ready_root.exists():
        for stale in list(ready_root.glob("_stage_*")) + list(ready_root.glob("*_v3_tmp")):
            if stale.is_dir():
                shutil.rmtree(stale, ignore_errors=True)

    # Recover complete QC-passed _tmp folders, export & clean _DONE intermediates to prevent 2x disk usage
    ep_pc_dir = out_root / "episodes" / args.pc_id
    if ep_pc_dir.exists():
        for done_d in sorted(ep_pc_dir.glob("ep_*_DONE")):
            meta_f = done_d / "episode_meta.json"
            if not meta_f.exists():
                continue
            try:
                ep_meta_obj = json.loads(meta_f.read_text(encoding="utf-8"))
                ep_gid = int(ep_meta_obj.get("global_episode_id", 0))
                ledger_f = out_root / "completed_ledger" / f"{args.pc_id}_ep_{ep_gid:06d}.json"
                ready_matches = list(ready_root.glob(f"{args.pc_id}_ep{ep_gid:06d}_*_v3/READY.ok")) if ready_root.exists() else []
                if ledger_f.exists():
                    shutil.rmtree(done_d, ignore_errors=True)
                    print(f"[CLEANUP] Cleaned already-exported intermediate dir {done_d.name}", flush=True)
                elif ready_matches:
                    ready_obj = json.loads(ready_matches[0].read_text(encoding="utf-8"))
                    _write_completed_receipt(
                        out_root, args.pc_id, ep_gid, ready_obj,
                        pack_name=ready_obj.get("pack_name") or ready_matches[0].parent.name,
                    )
                    shutil.rmtree(done_d, ignore_errors=True)
                    print(f"[CLEANUP] Cleaned already-exported intermediate dir {done_d.name}", flush=True)
                else:
                    ready_dir = _export_ready_v3_pack(done_d, ep_meta_obj, out_root)
                    if (ready_dir / "READY.ok").exists():
                        _write_completed_receipt(out_root, args.pc_id, ep_gid, ep_meta_obj, pack_name=ready_dir.name)
                        shutil.rmtree(done_d, ignore_errors=True)
                        print(f"[CLEANUP] Exported & cleaned intermediate dir {done_d.name} -> {ready_dir.name}", flush=True)
            except Exception as cln_e:
                print(f"[CLEANUP] Could not export/clean {done_d.name}: {cln_e}", flush=True)

        for tmp in sorted(ep_pc_dir.glob("ep_*_tmp")):
            qc_f = tmp / "qc_report.json"
            meta_f = tmp / "episode_meta.json"
            pq_f = tmp / "data.parquet"
            recovered = False
            if qc_f.exists() and meta_f.exists() and pq_f.exists():
                try:
                    qc_obj = json.loads(qc_f.read_text(encoding="utf-8"))
                    ep_meta_obj = json.loads(meta_f.read_text(encoding="utf-8"))
                    if qc_obj.get("passed", False):
                        done_dir = tmp.with_name(tmp.name[:-4] + "_DONE")
                        _safe_commit_dir(tmp, done_dir)
                        ready_dir = _export_ready_v3_pack(done_dir, ep_meta_obj, out_root)
                        if (ready_dir / "READY.ok").exists():
                            ep_gid = int(ep_meta_obj.get("global_episode_id", 0))
                            _write_completed_receipt(out_root, args.pc_id, ep_gid, ep_meta_obj, pack_name=ready_dir.name)
                            shutil.rmtree(done_dir, ignore_errors=True)
                        print(f"[RECOVER] Recovered completed episode {done_dir.name} -> {ready_dir}", flush=True)
                        recovered = True
                except Exception as rec_e:
                    print(f"[RECOVER] Could not recover {tmp.name}: {rec_e}", flush=True)
            if not recovered:
                shutil.rmtree(tmp, ignore_errors=True)

    # Always start background auto-upload daemon thread (supports hot-switching target from VPS monitor)
    local_upload_target = args.upload_target.strip()
    local_upload_user = args.upload_user
    local_upload_pass = args.upload_pass
    local_delete_after = bool(args.delete_after_upload)
    upload_cfg_lock = threading.Lock()
    upload_wake = threading.Event()
    upload_cfg = {
        "version": 0,
        "target": local_upload_target,
        "user": local_upload_user,
        "pass": local_upload_pass,
        "delete_after_upload": local_delete_after,
        "paused": False,
        "pending_update": False,
    }
    upload_stats_file = out_root / "status" / "upload_stats.json"
    upload_stats_file.parent.mkdir(parents=True, exist_ok=True)
    persisted_up_stats = {"uploaded_deleted": 0, "purged_nonces": [], "last_purge_result": ""}
    if upload_stats_file.is_file():
        try:
            loaded_us = json.loads(upload_stats_file.read_text(encoding="utf-8"))
            if isinstance(loaded_us, dict):
                persisted_up_stats["uploaded_deleted"] = int(loaded_us.get("uploaded_deleted", 0))
                persisted_up_stats["purged_nonces"] = list(loaded_us.get("purged_nonces") or [])[-50:]
                persisted_up_stats["last_purge_result"] = str(loaded_us.get("last_purge_result") or "")
        except Exception:
            pass

    def _save_upload_stats() -> None:
        persisted_up_stats["uploaded_deleted"] = int(upload_state.get("uploaded_deleted", 0))
        _atomic_write_text(upload_stats_file, json.dumps(persisted_up_stats, indent=2, ensure_ascii=False), ignore_errors=True)

    upload_state = {
        "status": "idle" if local_upload_target else "disabled",
        "state": "启动中..." if local_upload_target else "未启用上传",
        "notice": "",
        "last_error": "",
        "uploaded_deleted": int(persisted_up_stats["uploaded_deleted"]),
        "uploaded_local": 0,
        "pending_count": 0,
    }
    upload_stop = threading.Event()
    ut = threading.Thread(
        target=_upload_worker_loop,
        args=(out_root, upload_cfg, upload_cfg_lock, upload_wake, upload_state, upload_stop),
        daemon=True,
    )
    ut.start()

    # Spawn supervised child processes + heartbeat loop with hot remote control
    daemon_start_ts = time.time()
    shutdown_event = threading.Event()
    EXIT_APPLY_UPDATE = 75
    EXIT_RESTART = 76
    SLOT_STRIDE = 16
    code_version = _read_code_version()
    can_self_update = (os.environ.get("KELAN_LAUNCHER") == "1")
    pack_root = Path(os.environ.get("KELAN_PACK_ROOT") or str(ROOT)).resolve()
    control_cmd_file = out_root / "status" / "control_cmd.json"
    control_cmd_file.parent.mkdir(parents=True, exist_ok=True)

    r_blob = f"{profile.get('robot_type', '')} {profile.get('robot_id', '')}".lower()
    if "putty" in r_blob:
        cur_robot_key = "putty"
    elif "sand" in r_blob:
        cur_robot_key = "sander"
    else:
        cur_robot_key = "spray"
    is_all_in_one = bool(
        mcfg.get("all_in_one")
        or sum(
            1
            for rel in (
                "assets/robots/P320_Max_mjcf",
                "assets/robots/Robot_01_TripleDisc_mjcf",
                "assets/robots/Robot_03_DualBlade_mjcf",
            )
            if (pack_root / rel).is_dir()
        )
        >= 2
    )

    run_mode = "produce_and_upload"
    desired_workers = max(1, min(SLOT_STRIDE, n_workers))
    apply_mode = "graceful"
    control_rev = 0
    pending_update = False
    pending_robot_switch = ""
    switch_apply_mode = "graceful"
    update_apply_mode = "graceful"
    update_state = ""
    update_lock = threading.Lock()
    update_dl_active = {"busy": False, "version": ""}

    def _write_control_cmd(target_reached: bool) -> None:
        cmd_obj = {
            "run_mode": run_mode,
            "target_workers": desired_workers if run_mode == "produce_and_upload" else 0,
            "pending_update": pending_update,
            "pending_switch": bool(pending_robot_switch),
            "target_reached": target_reached,
            "revision": control_rev,
            "updated_ts": time.time(),
        }
        _atomic_write_text(control_cmd_file, json.dumps(cmd_obj), ignore_errors=True)

    def _handle_stop_signal(signum, frame) -> None:
        shutdown_event.set()
        upload_stop.set()
        upload_wake.set()

    try:
        signal.signal(signal.SIGTERM, _handle_stop_signal)
    except (AttributeError, OSError, ValueError):
        pass

    procs: dict[int, tuple[subprocess.Popen, dict, dict[str, str]]] = {}

    def _refresh_encoder_plan(count: int) -> list[str]:
        return video_encoder.plan_worker_encoders(
            max(1, count),
            hw["selected_encoder"],
            max(1, int(hw.get("gpu_count", 1) or 1)),
        )

    def _spawn_worker(wid: int, total_for_enc: int) -> None:
        plan_encs = _refresh_encoder_plan(total_for_enc)
        w_enc = plan_encs[wid] if wid < len(plan_encs) else "libx264"
        gpu = hw_gpus[wid % len(hw_gpus)] if hw_gpus else None
        gpu_vaapi = (gpu.get("render_node") if isinstance(gpu, dict) else None) or hw.get("vaapi_device")
        cfg = {
            "worker_id": wid,
            "n_workers": total_for_enc,
            "slot_stride": SLOT_STRIDE,
            "pc_id": args.pc_id,
            "use_nvenc": (w_enc == "h264_nvenc"),
            "encoder": w_enc,
            "vaapi_device": gpu_vaapi,
            "gl_backend": hw["gl_backend"],
            "gpu_index": gpu.get("index") if isinstance(gpu, dict) else None,
            "profile": str(args.profile.resolve()),
            "stations": str(args.approved_stations.resolve()),
            "out_dir": str(out_root),
            "target_hours": args.target_hours,
        }
        child_env = gl_backend.child_gl_env(dict(os.environ), hw["gl_backend"], gpu, wid)
        p = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "--_child-config", json.dumps(cfg)],
            env=child_env,
        )
        procs[wid] = (p, cfg, child_env)

    def _clean_incomplete_tmp_dirs() -> None:
        ep_dir = out_root / "episodes" / args.pc_id
        if not ep_dir.exists():
            return
        for td in list(ep_dir.glob("ep_*_tmp")):
            if td.is_dir():
                shutil.rmtree(td, ignore_errors=True)

    def _stop_worker_proc(wid: int) -> None:
        item = procs.pop(wid, None)
        if item is None:
            return
        p, _, _ = item
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                p.kill()

    def _start_update_download(manifest: dict) -> None:
        nonlocal update_state
        ver = str(manifest.get("version") or "").strip()
        sha = str(manifest.get("sha256") or "").strip().lower()
        if not ver or not sha:
            return
        with update_lock:
            if update_dl_active["busy"] and update_dl_active["version"] == ver:
                return
            pending_meta = pack_root / "_updates" / "pending_update.json"
            if pending_meta.is_file():
                try:
                    pm = json.loads(pending_meta.read_text(encoding="utf-8"))
                    if str(pm.get("version") or "") == ver and str(pm.get("sha256") or "").lower() == sha:
                        return
                except Exception:
                    pass
            update_dl_active["busy"] = True
            update_dl_active["version"] = ver
            update_state = f"正在下载 v{ver}..."

        def _dl_job() -> None:
            nonlocal pending_update, update_state
            try:
                bundle_dst = pack_root / "_updates" / "pending_bundle.zip"
                ok, info = _download_vps_file(
                    args.monitor_url,
                    "/api/updates/download",
                    bundle_dst,
                    expected_sha256=sha,
                    user=args.monitor_user,
                    password=args.monitor_pass,
                    resolve_ip=args.monitor_resolve_ip,
                    timeout=120.0,
                )
                if not ok:
                    with update_lock:
                        update_state = f"下载失败: {info}"
                        update_dl_active["busy"] = False
                    print(f"[UPDATER] Download failed for v{ver}: {info}", flush=True)
                    return
                meta_obj = {
                    "version": ver,
                    "sha256": info,
                    "bundle_path": str(bundle_dst),
                    "built_at": str(manifest.get("built_at") or ""),
                    "notes": str(manifest.get("notes") or ""),
                    "downloaded_ts": time.time(),
                }
                _atomic_write_text(pack_root / "_updates" / "pending_update.json", json.dumps(meta_obj, indent=2, ensure_ascii=False), ignore_errors=False)
                with update_lock:
                    pending_update = True
                    update_state = f"v{ver} 已校验，等待安全切换"
                    update_dl_active["busy"] = False
                with upload_cfg_lock:
                    upload_cfg["pending_update"] = True
                    upload_cfg["version"] = int(upload_cfg.get("version", 0)) + 1
                upload_wake.set()
                print(f"[UPDATER] Bundle v{ver} verified (sha256={info[:12]}). Draining for safe restart ...", flush=True)
            except Exception as exc:
                with update_lock:
                    update_state = f"更新准备失败: {exc}"
                    update_dl_active["busy"] = False

        threading.Thread(target=_dl_job, daemon=True).start()

    _write_control_cmd(target_reached=False)
    for wid in range(desired_workers):
        if wid > 0:
            time.sleep(1.5)
        _spawn_worker(wid, desired_workers)

    enc_counts: dict[str, int] = {}
    for _we in _refresh_encoder_plan(desired_workers):
        enc_counts[_we] = enc_counts.get(_we, 0) + 1
    enc_plan_str = " + ".join(f"{cnt} {name}" for name, cnt in enc_counts.items())
    actual_encoder_summary = " + ".join(f"{cnt}x{name}" for name, cnt in enc_counts.items())
    print(f"Started {desired_workers} workers ({enc_plan_str}; GL={hw['gl_backend']}; ver={code_version}). Press Ctrl+C to stop gracefully.")
    metrics_sampler = platform_hw.SystemMetricsSampler()
    ledger_cache: dict[str, float] = {}
    worker_fail_counts: dict[int, int] = {}
    worker_err_map: dict[int, str] = {}
    last_preview_b64 = ""
    exit_code = 0

    def _scan_ledger_totals() -> tuple[int, float]:
        ldir = out_root / "completed_ledger"
        if ldir.exists():
            for fp in ldir.glob(f"{args.pc_id}_ep_*.json"):
                if fp.name in ledger_cache:
                    continue
                try:
                    rec = json.loads(fp.read_text(encoding="utf-8"))
                    ledger_cache[fp.name] = _true_sim_hours(rec)
                except Exception:
                    continue
        return len(ledger_cache), sum(ledger_cache.values())

    try:
        while not shutdown_event.is_set():
            tot_done, tot_hrs = _scan_ledger_totals()
            target_reached = (tot_hrs >= args.target_hours)
            _write_control_cmd(target_reached=target_reached)

            # Reap exited workers cleanly
            stopped_states = {"SCALED_DOWN", "UPLOAD_ONLY", "PAUSED", "UPDATE_DRAINED", "SWITCH_DRAINED", "TARGET_REACHED"}
            effective_desired = 0 if (pending_update or pending_robot_switch or run_mode != "produce_and_upload" or target_reached) else desired_workers
            for wid in list(procs.keys()):
                p, cfg, child_env = procs[wid]
                rc = p.poll()
                if rc is None:
                    continue
                st_f = out_root / "status" / f"{args.pc_id}_w{wid}.json"
                st_obj = {}
                if st_f.exists():
                    try:
                        st_obj = json.loads(st_f.read_text(encoding="utf-8"))
                    except (json.JSONDecodeError, OSError):
                        st_obj = {}
                w_st = str(st_obj.get("state") or "")
                if w_st in stopped_states or wid >= effective_desired:
                    procs.pop(wid, None)
                    print(f"[SUPERVISOR] Worker {wid} exited cleanly ({w_st or f'rc={rc}'}).", flush=True)
                else:
                    delay_s = 8.0 if rc == 2 else 2.0
                    print(f"[SUPERVISOR] Worker {wid} exited rc={rc}; restarting in {delay_s:.0f}s ...", flush=True)
                    if shutdown_event.wait(delay_s):
                        break
                    np_ = subprocess.Popen(
                        [sys.executable, str(Path(__file__).resolve()), "--_child-config", json.dumps(cfg)],
                        env=child_env,
                    )
                    procs[wid] = (np_, cfg, child_env)

            if shutdown_event.is_set():
                break

            # Immediate stop/scale-down when explicitly requested by monitor
            if ((pending_update and update_apply_mode == "immediate") or (pending_robot_switch and switch_apply_mode == "immediate")) and procs:
                for wid in list(procs.keys()):
                    _stop_worker_proc(wid)
                _clean_incomplete_tmp_dirs()
            elif apply_mode == "immediate":
                to_stop = [wid for wid in sorted(procs.keys()) if wid >= effective_desired]
                if to_stop:
                    for wid in to_stop:
                        _stop_worker_proc(wid)
                    _clean_incomplete_tmp_dirs()

            # Scale up missing slots when running normally
            if effective_desired > 0:
                spawned_any = False
                for wid in range(effective_desired):
                    if wid not in procs:
                        if spawned_any:
                            time.sleep(1.5)
                        _spawn_worker(wid, effective_desired)
                        spawned_any = True
                enc_counts = {}
                for _we in _refresh_encoder_plan(effective_desired):
                    enc_counts[_we] = enc_counts.get(_we, 0) + 1
                actual_encoder_summary = " + ".join(f"{cnt}x{name}" for name, cnt in enc_counts.items())

            # Aggregate local worker status files & ledger totals
            tot_spd = 0.0
            cur_eps = []
            for wid in sorted(procs.keys()):
                st_f = out_root / "status" / f"{args.pc_id}_w{wid}.json"
                if st_f.exists():
                    try:
                        s = json.loads(st_f.read_text(encoding="utf-8"))
                    except (json.JSONDecodeError, OSError):
                        continue
                    worker_fail_counts[wid] = int(s.get("failed_episodes", 0))
                    tot_spd += float(s.get("vid_min_per_hr", 0.0))
                    cur_eps.append(f"W{wid}:{s.get('current_ep','-')}")
                    if s.get("preview_b64"):
                        last_preview_b64 = s["preview_b64"]
                    if s.get("last_error"):
                        worker_err_map[wid] = str(s["last_error"])
                    else:
                        worker_err_map.pop(wid, None)
            tot_fail = sum(worker_fail_counts.values())
            last_err_str = next(iter(worker_err_map.values()), "")
            tot_done, tot_hrs = _scan_ledger_totals()

            if pending_update:
                current_txt = f"更新准备中：{update_state}（等待 {len(procs)} 路完成收尾）"
            elif pending_robot_switch:
                current_txt = f"正在切换机型 -> {pending_robot_switch}（等待 {len(procs)} 路完成收尾）"
            elif run_mode == "upload_only":
                current_txt = f"仅上传模式（停产收尾中：{len(procs)} 路）" if procs else "仅上传模式（已停产，专注上传）"
            elif run_mode == "paused":
                current_txt = f"已暂停（等待 {len(procs)} 路收尾）" if procs else "已暂停（生产与上传均暂停）"
            else:
                current_txt = " | ".join(cur_eps) if cur_eps else ("等待目标达成" if target_reached else "启动中...")

            free_gb = shutil.disk_usage(out_root).free / (1024 ** 3)
            pending_list, uploaded_local = _scan_pending_upload_packs(out_root)
            local_up_cnt, local_up_gb = _count_uploaded_local_stats(out_root)
            ready_packs = sorted(p.parent.name for p in (out_root / "ready_to_copy").glob("*_v3/READY.ok")) if (out_root / "ready_to_copy").exists() else []
            with upload_cfg_lock:
                eff_upload_target = str(upload_cfg.get("target") or "")
                eff_delete_after = bool(upload_cfg.get("delete_after_upload", False))
            if int(upload_state.get("uploaded_deleted", 0)) != int(persisted_up_stats["uploaded_deleted"]):
                _save_upload_stats()
            uploaded_packs = uploaded_local + int(upload_state.get("uploaded_deleted", 0))
            pending_uploads = len(pending_list) if eff_upload_target else 0
            sys_m = metrics_sampler.sample(
                gpus=raw_gpus,
                has_gpu=(hw["vram_mb"] > 0 or hw.get("gpu_count", 0) > 0),
            )
            up_status = str(upload_state.get("status") or ("idle" if eff_upload_target else "disabled"))
            up_err_for_hb = str(upload_state.get("last_error") or "") if up_status == "error" else ""
            hb = {
                "pc_id": args.pc_id,
                "pc_label": args.pc_label.strip(),
                "lan_ip": lan_ip,
                "lan_ips": lan_ips,
                "os_name": hw.get("os_name", ""),
                "gpu_name": hw["gpu_name"],
                "gpu_vendor": hw.get("gpu_vendor", ""),
                "gpu_count": hw.get("gpu_count", 0),
                "gl_backend": hw.get("gl_backend", ""),
                "encoder_summary": actual_encoder_summary,
                "cpu_name": hw.get("cpu_name", ""),
                "cpu_threads": hw["cpu_logical"],
                **sys_m,
                "robot_type": profile["robot_type"],
                "robot_id": profile.get("robot_id", ""),
                "robot_name": profile.get("robot_name", ""),
                "robot_choice": cur_robot_key,
                "all_in_one": is_all_in_one,
                "workers": len(procs),
                "active_workers": len(procs),
                "desired_workers": desired_workers,
                "run_mode": run_mode,
                "control_revision": control_rev,
                "code_version": code_version,
                "can_self_update": can_self_update,
                "update_state": update_state,
                "done_episodes": tot_done,
                "failed_episodes": tot_fail,
                "ready_packs": len(ready_packs),
                "upload_target": eff_upload_target,
                "uploaded_packs": uploaded_packs,
                "pending_uploads": pending_uploads,
                "upload_status": up_status,
                "upload_state": upload_state.get("state", ""),
                "upload_notice": upload_state.get("notice", ""),
                "upload_error": up_err_for_hb,
                "local_uploaded_packs": local_up_cnt,
                "local_uploaded_gb": local_up_gb,
                "last_purge_result": str(persisted_up_stats.get("last_purge_result") or ""),
                "delete_after_upload": eff_delete_after,
                "camera_hours": round(tot_hrs, 4),
                "hours_mode": "sim_1x",
                "num_cameras": len(profile["cameras"]),
                "target_hours": args.target_hours,
                "vid_min_per_hr": round(tot_spd, 1),
                "free_disk_gb": round(free_gb, 1),
                "current": current_txt,
                "last_error": last_err_str,
                "preview_b64": last_preview_b64,
                "started_ts": daemon_start_ts,
                "ts": time.time(),
            }
            st_pc = out_root / f"status_{args.pc_id}.json"
            _atomic_write_text(st_pc, json.dumps({k: v for k, v in hb.items() if k != "preview_b64"}, indent=2), ignore_errors=True)
            _write_local_status_html(out_root, hb, ready_packs)
            shared_status_dir = (ROOT / "output_data").resolve()
            if out_root != shared_status_dir and shared_status_dir.exists():
                _write_local_status_html(shared_status_dir, hb, ready_packs)

            hb_resp: dict = {}
            _send_heartbeat(
                args.monitor_url,
                hb,
                user=args.monitor_user,
                password=args.monitor_pass,
                resolve_ip=args.monitor_resolve_ip,
                out_response=hb_resp,
            )

            # Apply remote control policy returned by VPS monitor
            ctrl = hb_resp.get("control") if isinstance(hb_resp, dict) else None
            if isinstance(ctrl, dict):
                new_rev = int(ctrl.get("revision") or 0)
                new_mode = str(ctrl.get("run_mode") or "produce_and_upload")
                if new_mode not in ("produce_and_upload", "upload_only", "paused"):
                    new_mode = "produce_and_upload"
                raw_w = ctrl.get("workers", "auto")
                if str(raw_w).strip().lower() in ("", "auto", "none"):
                    new_desired = max(1, min(SLOT_STRIDE, hw["recommended_workers"] if args.workers == "auto" else int(args.workers)))
                else:
                    try:
                        new_desired = max(1, min(SLOT_STRIDE, int(raw_w)))
                    except Exception:
                        new_desired = desired_workers
                new_apply = "immediate" if str(ctrl.get("apply_mode") or "graceful") == "immediate" else "graceful"
                t_mode = str(ctrl.get("upload_target_mode") or "local")
                if t_mode == "disabled":
                    new_target = ""
                elif t_mode == "custom":
                    new_target = str(ctrl.get("upload_target") or "").strip()
                else:
                    new_target = local_upload_target
                new_user = str(ctrl.get("upload_user") or local_upload_user)
                new_pass = str(ctrl.get("upload_pass") or local_upload_pass)
                raw_del = ctrl.get("delete_after_upload")
                new_del = local_delete_after if raw_del is None else bool(raw_del)
                new_up_paused = (new_mode == "paused")

                if (new_mode != run_mode or new_desired != desired_workers or new_apply != apply_mode or new_rev != control_rev):
                    print(f"[CONTROL] rev={new_rev} mode={new_mode} workers={new_desired} apply={new_apply}", flush=True)
                    run_mode = new_mode
                    desired_workers = new_desired
                    apply_mode = new_apply
                    control_rev = new_rev
                    _write_control_cmd(target_reached=target_reached)

                with upload_cfg_lock:
                    changed_up = (
                        new_target != upload_cfg["target"]
                        or new_user != upload_cfg["user"]
                        or new_pass != upload_cfg["pass"]
                        or new_del != upload_cfg["delete_after_upload"]
                        or new_up_paused != upload_cfg["paused"]
                    )
                    if changed_up:
                        upload_cfg["target"] = new_target
                        upload_cfg["user"] = new_user
                        upload_cfg["pass"] = new_pass
                        upload_cfg["delete_after_upload"] = new_del
                        upload_cfg["paused"] = new_up_paused
                        upload_cfg["version"] = int(upload_cfg.get("version", 0)) + 1
                        print(f"[CONTROL] Upload config updated -> target={new_target or '(disabled)'} paused={new_up_paused}", flush=True)
                if changed_up:
                    upload_wake.set()

                # Safe one-click remote purge of local packs that already have BOTH READY.ok AND UPLOADED.ok
                purge_nonces = ctrl.get("purge_uploaded_nonces") or []
                if isinstance(purge_nonces, list):
                    for nonce in purge_nonces:
                        n_str = str(nonce or "").strip()
                        if not n_str or n_str in persisted_up_stats["purged_nonces"]:
                            continue
                        p_res = _purge_uploaded_local_packs(out_root)
                        upload_state["uploaded_deleted"] = int(upload_state.get("uploaded_deleted", 0)) + int(p_res["deleted_packs"])
                        persisted_up_stats["purged_nonces"] = (list(persisted_up_stats["purged_nonces"]) + [n_str])[-50:]
                        persisted_up_stats["last_purge_result"] = f"已清理 {p_res['deleted_packs']} 包，释放 {p_res['freed_gb']:.2f} GB ({time.strftime('%H:%M:%S')})"
                        _save_upload_stats()
                        print(f"[PURGE] {persisted_up_stats['last_purge_result']} (nonce={n_str})", flush=True)

                # Check remote robot switch request (All-in-One launcher only)
                des_robot = str(ctrl.get("robot_choice") or "keep").strip().lower()
                if des_robot in ("spray", "sander", "putty") and des_robot != cur_robot_key:
                    if can_self_update and is_all_in_one:
                        if pending_robot_switch != des_robot:
                            pending_robot_switch = des_robot
                            switch_apply_mode = new_apply
                            _write_control_cmd(target_reached=target_reached)
                            print(f"[CONTROL] Remote robot switch requested: {cur_robot_key} -> {des_robot} (apply={switch_apply_mode})", flush=True)
                    else:
                        update_state = f"切机型需三合一包（当前 {cur_robot_key} -> {des_robot}）"
                elif des_robot in ("keep", cur_robot_key) and pending_robot_switch:
                    pending_robot_switch = ""
                    _write_control_cmd(target_reached=target_reached)

                # Check remote update push (only when running under worker_launcher.py)
                des_ver = str(ctrl.get("desired_version") or "").strip()
                update_apply_mode = "immediate" if str(ctrl.get("update_apply_mode") or "graceful") == "immediate" else "graceful"
                u_manifest = ctrl.get("update_manifest")
                if des_ver and des_ver != code_version and isinstance(u_manifest, dict):
                    if str(u_manifest.get("version") or "").strip() == des_ver:
                        if can_self_update:
                            _start_update_download(u_manifest)
                        else:
                            update_state = f"待更新 v{des_ver}（旧启动方式需重下三合一包）"

            # Apply verified update only once ALL workers are drained and uploader is idle
            if pending_update and len(procs) == 0 and upload_state.get("status") != "uploading":
                print("[UPDATER] All workers drained & upload idle. Exiting with code 75 to apply update ...", flush=True)
                upload_stop.set()
                upload_wake.set()
                ut.join(timeout=3.0)
                exit_code = EXIT_APPLY_UPDATE
                break

            # Execute remote robot switch once ALL workers are drained and uploader is idle
            if pending_robot_switch and (not pending_update) and len(procs) == 0 and upload_state.get("status") != "uploading":
                sw_file = pack_root / "_updates" / "pending_robot_switch.json"
                _atomic_write_text(sw_file, json.dumps({"robot_choice": pending_robot_switch, "ts": time.time()}), ignore_errors=False)
                print(f"[CONTROL] All workers drained & upload idle. Switching robot -> {pending_robot_switch} (exit 76) ...", flush=True)
                upload_stop.set()
                upload_wake.set()
                ut.join(timeout=3.0)
                exit_code = EXIT_RESTART
                break

            # Exit only when truly target-reached, in normal produce mode, with NO pending uploads
            if target_reached and run_mode == "produce_and_upload" and len(procs) == 0 and not pending_update and not pending_robot_switch:
                if not eff_upload_target or pending_uploads == 0:
                    upload_stop.set()
                    upload_wake.set()
                    print(f"[{args.pc_id}] All workers reached target ({tot_hrs:.2f} h). Exiting cleanly.")
                    break

            if shutdown_event.wait(10.0):
                break
    except KeyboardInterrupt:
        shutdown_event.set()
    finally:
        if shutdown_event.is_set():
            upload_stop.set()
            upload_wake.set()
            print("\nStopping workers ...", flush=True)
            for _, (p, _, _) in list(procs.items()):
                if p.poll() is None:
                    p.terminate()
            for _, (p, _, _) in list(procs.items()):
                if p.poll() is None:
                    try:
                        p.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        p.kill()
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
