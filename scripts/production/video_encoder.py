#!/usr/bin/env python3
"""Cross-platform H.264 FFmpeg encoder discovery, probing, and command builder.

Pure standard library module (zero third-party imports).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

ENCODER_ALIASES: dict[str, str] = {
    "auto": "auto",
    "nvenc": "h264_nvenc",
    "h264_nvenc": "h264_nvenc",
    "amf": "h264_amf",
    "h264_amf": "h264_amf",
    "qsv": "h264_qsv",
    "h264_qsv": "h264_qsv",
    "vaapi": "h264_vaapi",
    "h264_vaapi": "h264_vaapi",
    "mf": "h264_mf",
    "h264_mf": "h264_mf",
    "x264": "libx264",
    "cpu": "libx264",
    "software": "libx264",
    "libx264": "libx264",
}

ENCODER_MAX_WORKERS_PER_GPU: dict[str, int] = {
    "h264_nvenc": 2,
    "h264_amf": 2,
    "h264_qsv": 3,
    "h264_vaapi": 2,
    "h264_mf": 2,
    "libx264": 999,
}

_PROBE_CACHE: dict[tuple[str, str, str], tuple[bool, str]] = {}


def _creationflags() -> int:
    return subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def normalize_encoder_name(name: str) -> str:
    """Normalize user-facing encoder alias to canonical FFmpeg codec name."""
    raw = (name or "auto").strip().lower()
    return ENCODER_ALIASES.get(raw, raw)


def find_vaapi_device(preferred: str | None = None) -> str | None:
    """Locate a readable Linux DRM render node for VAAPI encoding."""
    if os.name == "nt":
        return None

    for cand in (preferred, os.environ.get("WALL_DELIVERY_VAAPI_DEVICE")):
        path_str = str(cand or "").strip()
        if path_str and os.path.exists(path_str) and os.access(path_str, os.R_OK):
            return path_str

    dri_dir = Path("/dev/dri")
    if dri_dir.is_dir():
        for node in sorted(dri_dir.glob("renderD*")):
            if os.access(node, os.R_OK):
                return str(node)
    return None


def encoder_candidates_for_platform(os_name: str, gpu_vendor: str = "unknown") -> list[str]:
    """Return ordered H.264 encoder candidates for the given OS and GPU vendor."""
    norm_os = (os_name or os.name).strip().lower()
    is_win = norm_os in ("nt", "windows", "win32")
    vendor = (gpu_vendor or "unknown").strip().lower()

    if is_win:
        mapping = {
            "nvidia": ["h264_nvenc", "h264_mf", "libx264"],
            "amd": ["h264_amf", "h264_mf", "libx264"],
            "intel": ["h264_qsv", "h264_mf", "libx264"],
            "cpu": ["libx264"],
            "unknown": ["h264_nvenc", "h264_amf", "h264_qsv", "h264_mf", "libx264"],
        }
        return list(mapping.get(vendor, mapping["unknown"]))

    mapping = {
        "nvidia": ["h264_nvenc", "h264_vaapi", "libx264"],
        "amd": ["h264_vaapi", "libx264"],
        "intel": ["h264_qsv", "h264_vaapi", "libx264"],
        "cpu": ["libx264"],
        "unknown": ["h264_nvenc", "h264_vaapi", "h264_qsv", "libx264"],
    }
    return list(mapping.get(vendor, mapping["unknown"]))


def build_ffmpeg_cmd(
    out_path: Path,
    width: int,
    height: int,
    fps: int = 30,
    encoder: str = "libx264",
    is_depth: bool = False,
    crf_or_cq: int = 23,
    vaapi_device: str | None = None,
    ffmpeg_bin: str = "ffmpeg",
) -> tuple[list[str], str]:
    """Build an FFmpeg rawvideo stdin-pipe command and human-readable encoder label."""
    enc = "libx264" if is_depth else normalize_encoder_name(encoder)
    if enc == "auto":
        enc = "libx264"

    cmd: list[str] = [ffmpeg_bin, "-y", "-loglevel", "error"]
    if enc == "h264_vaapi":
        dev = vaapi_device or find_vaapi_device() or "/dev/dri/renderD128"
        cmd.extend(["-vaapi_device", dev])

    cmd.extend([
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "gray" if is_depth else "rgb24",
        "-s", f"{width}x{height}",
        "-r", str(fps),
        "-i", "-",
        "-an",
    ])

    if enc == "h264_nvenc":
        vcodec_args = [
            "-c:v", "h264_nvenc",
            "-preset", "p2",
            "-rc", "vbr",
            "-cq", str(crf_or_cq),
            "-b:v", "0",
            "-profile:v", "main",
            "-pix_fmt", "yuv420p",
        ]
        label = "h264_nvenc"
    elif enc == "h264_amf":
        vcodec_args = [
            "-c:v", "h264_amf",
            "-quality", "speed",
            "-rc", "cqp",
            "-qp_i", str(crf_or_cq),
            "-qp_p", str(crf_or_cq),
            "-profile:v", "main",
            "-pix_fmt", "yuv420p",
        ]
        label = "h264_amf"
    elif enc == "h264_qsv":
        # QSV expects nv12; do NOT force -pix_fmt yuv420p after the nv12 pipeline.
        vcodec_args = [
            "-vf", "format=nv12",
            "-c:v", "h264_qsv",
            "-preset", "veryfast",
            "-global_quality", str(crf_or_cq),
            "-profile:v", "main",
        ]
        label = "h264_qsv"
    elif enc == "h264_vaapi":
        # VAAPI requires upload to hardware surface in nv12; do NOT pass -pix_fmt yuv420p.
        vcodec_args = [
            "-vf", "format=nv12,hwupload",
            "-c:v", "h264_vaapi",
            "-qp", str(crf_or_cq),
            "-profile:v", "main",
        ]
        label = "h264_vaapi"
    elif enc == "h264_mf":
        # Omit -profile:v main because some Windows MediaFoundation builds reject it.
        mf_quality = max(1, min(100, 100 - crf_or_cq * 2))
        vcodec_args = [
            "-c:v", "h264_mf",
            "-rate_control", "quality",
            "-quality", str(mf_quality),
            "-pix_fmt", "yuv420p",
        ]
        label = "h264_mf"
    elif enc == "libx264" and is_depth:
        vcodec_args = [
            "-c:v", "libx264",
            "-preset", "ultrafast",
            "-crf", str(crf_or_cq),
            "-profile:v", "main",
            "-pix_fmt", "yuv420p",
        ]
        label = "libx264_ultrafast_depth"
    elif enc == "libx264":
        vcodec_args = [
            "-c:v", "libx264",
            "-preset", "superfast",
            "-threads", "2",
            "-crf", str(crf_or_cq),
            "-profile:v", "main",
            "-pix_fmt", "yuv420p",
        ]
        label = "libx264_superfast"
    else:
        raise ValueError(f"Unsupported encoder: {encoder!r}")

    cmd.extend(vcodec_args)
    cmd.extend([
        "-r", str(fps),
        "-fps_mode", "cfr",
        "-g", str(fps),
        "-video_track_timescale", "15360",
        "-movflags", "+faststart",
        str(out_path),
    ])
    return cmd, label


def clear_probe_cache() -> None:
    """Clear the in-process encoder probe cache."""
    _PROBE_CACHE.clear()


def probe_encoder(
    encoder: str,
    vaapi_device: str | None = None,
    timeout: float = 8.0,
) -> tuple[bool, str]:
    """Verify an encoder is listed in FFmpeg and can actually encode 2 synthetic frames."""
    enc = normalize_encoder_name(encoder)
    if enc == "auto":
        return False, "auto is not a concrete encoder"
    if enc not in ENCODER_MAX_WORKERS_PER_GPU:
        return False, f"unsupported encoder: {enc}"

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return False, "ffmpeg not found in PATH"

    dev = ""
    if enc == "h264_vaapi":
        dev = vaapi_device or find_vaapi_device() or ""
        if not dev:
            return False, "no readable VAAPI render node (/dev/dri/renderD*)"

    cache_key = (enc, dev, ffmpeg_bin)
    if cache_key in _PROBE_CACHE:
        return _PROBE_CACHE[cache_key]

    try:
        listing = subprocess.run(
            [ffmpeg_bin, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=_creationflags(),
        )
    except Exception as exc:
        res = (False, f"encoder listing failed: {exc}")
        _PROBE_CACHE[cache_key] = res
        return res

    if listing.returncode != 0 or enc not in (listing.stdout or ""):
        res = (False, f"{enc} not listed in ffmpeg -encoders")
        _PROBE_CACHE[cache_key] = res
        return res

    frame_bytes = b"\x80" * (256 * 144 * 3)
    try:
        with tempfile.TemporaryDirectory(prefix="wd_enc_probe_") as tmpdir:
            out_path = Path(tmpdir) / "probe.mp4"
            cmd, _ = build_ffmpeg_cmd(
                out_path=out_path,
                width=256,
                height=144,
                fps=30,
                encoder=enc,
                is_depth=False,
                crf_or_cq=28,
                vaapi_device=dev or None,
                ffmpeg_bin=ffmpeg_bin,
            )
            proc = subprocess.run(
                cmd,
                input=frame_bytes * 2,
                capture_output=True,
                timeout=timeout,
                creationflags=_creationflags(),
            )
            if proc.returncode != 0:
                stderr_text = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
                last_line = stderr_text.splitlines()[-1] if stderr_text else f"rc={proc.returncode}"
                res = (False, last_line[:240])
            elif not out_path.exists() or out_path.stat().st_size <= 0:
                res = (False, "probe produced empty output file")
            else:
                res = (True, "ok")
    except subprocess.TimeoutExpired:
        res = (False, f"probe timed out after {timeout}s")
    except Exception as exc:
        res = (False, str(exc))

    _PROBE_CACHE[cache_key] = res
    return res


def detect_available_encoders(
    preferred: str = "auto",
    gpu_vendor: str = "unknown",
    vaapi_device: str | None = None,
) -> dict[str, Any]:
    """Probe platform encoder candidates and select the best available encoder."""
    pref = normalize_encoder_name(preferred)
    dev = find_vaapi_device(vaapi_device)
    candidates = encoder_candidates_for_platform(os.name, gpu_vendor=gpu_vendor)
    if pref != "auto" and pref not in candidates:
        candidates = [pref, *candidates]
    elif pref != "auto" and candidates[0] != pref:
        candidates = [pref, *[c for c in candidates if c != pref]]

    available: list[str] = []
    probe_log: dict[str, str] = {}
    for cand in candidates:
        ok, detail = probe_encoder(cand, vaapi_device=dev)
        probe_log[cand] = detail
        if ok:
            available.append(cand)

    if pref != "auto" and pref in available:
        selected = pref
    elif available:
        selected = available[0]
    else:
        selected = "libx264"

    return {
        "selected": selected,
        "available": available,
        "probe_log": probe_log,
        "vaapi_device": dev,
        "is_hardware": selected != "libx264",
    }


def plan_worker_encoders(
    n_workers: int,
    selected_encoder: str,
    gpu_count: int = 1,
) -> list[str]:
    """Assign encoders across N workers respecting per-GPU hardware session caps."""
    if n_workers <= 0:
        return []
    enc = normalize_encoder_name(selected_encoder)
    if enc == "auto" or enc == "libx264":
        return ["libx264"] * n_workers
    per_gpu = ENCODER_MAX_WORKERS_PER_GPU.get(enc, 1)
    hw_slots = max(0, max(1, int(gpu_count)) * per_gpu)
    return [enc if idx < hw_slots else "libx264" for idx in range(n_workers)]
