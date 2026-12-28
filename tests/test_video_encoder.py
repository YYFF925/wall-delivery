"""Cross-platform mock and contract tests for scripts/production/video_encoder.py."""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PROD_DIR = REPO_ROOT / "scripts" / "production"
if str(PROD_DIR) not in sys.path:
    sys.path.insert(0, str(PROD_DIR))

import video_encoder  # noqa: E402


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("auto", "auto"),
        ("AUTO", "auto"),
        ("nvenc", "h264_nvenc"),
        ("h264_nvenc", "h264_nvenc"),
        ("amf", "h264_amf"),
        ("h264_amf", "h264_amf"),
        ("qsv", "h264_qsv"),
        ("h264_qsv", "h264_qsv"),
        ("vaapi", "h264_vaapi"),
        ("h264_vaapi", "h264_vaapi"),
        ("mf", "h264_mf"),
        ("h264_mf", "h264_mf"),
        ("x264", "libx264"),
        ("cpu", "libx264"),
        ("software", "libx264"),
        ("libx264", "libx264"),
    ],
)
def test_normalize_encoder_name(raw: str, expected: str) -> None:
    assert video_encoder.normalize_encoder_name(raw) == expected


@pytest.mark.parametrize(
    "os_name,vendor,expected",
    [
        ("nt", "nvidia", ["h264_nvenc", "h264_mf", "libx264"]),
        ("nt", "amd", ["h264_amf", "h264_mf", "libx264"]),
        ("nt", "intel", ["h264_qsv", "h264_mf", "libx264"]),
        ("nt", "cpu", ["libx264"]),
        ("nt", "unknown", ["h264_nvenc", "h264_amf", "h264_qsv", "h264_mf", "libx264"]),
        ("posix", "nvidia", ["h264_nvenc", "h264_vaapi", "libx264"]),
        ("posix", "amd", ["h264_vaapi", "libx264"]),
        ("posix", "intel", ["h264_qsv", "h264_vaapi", "libx264"]),
        ("posix", "cpu", ["libx264"]),
        ("posix", "unknown", ["h264_nvenc", "h264_vaapi", "h264_qsv", "libx264"]),
    ],
)
def test_encoder_candidates_for_platform(os_name: str, vendor: str, expected: list[str]) -> None:
    assert video_encoder.encoder_candidates_for_platform(os_name, vendor) == expected


def _assert_common_output_flags(cmd: list[str], fps: int) -> None:
    for flag, val in (
        ("-fps_mode", "cfr"),
        ("-g", str(fps)),
        ("-video_track_timescale", "15360"),
        ("-movflags", "+faststart"),
    ):
        assert flag in cmd, f"Missing {flag} in {cmd}"
        assert cmd[cmd.index(flag) + 1] == val, f"Wrong value for {flag} in {cmd}"


def _has_pix_fmt_value(cmd: list[str], value: str) -> bool:
    for i, tok in enumerate(cmd[:-1]):
        if tok == "-pix_fmt" and cmd[i + 1] == value:
            return True
    return False


@pytest.mark.parametrize(
    "encoder,is_depth",
    [
        ("h264_nvenc", False),
        ("h264_amf", False),
        ("h264_qsv", False),
        ("h264_vaapi", False),
        ("h264_mf", False),
        ("libx264", False),
        ("libx264", True),
    ],
)
def test_build_ffmpeg_cmd_all_encoders(encoder: str, is_depth: bool) -> None:
    cmd, label = video_encoder.build_ffmpeg_cmd(
        Path("/tmp/out.mp4"),
        width=640,
        height=360,
        fps=30,
        encoder=encoder,
        is_depth=is_depth,
        crf_or_cq=23,
        vaapi_device="/dev/dri/renderD128",
    )
    assert isinstance(cmd, list) and cmd[0] == "ffmpeg"
    assert isinstance(label, str) and len(label) > 0
    _assert_common_output_flags(cmd, fps=30)

    if encoder == "h264_vaapi":
        assert "-vaapi_device" in cmd
        vaapi_idx = cmd.index("-vaapi_device")
        input_idx = cmd.index("-i")
        assert vaapi_idx < input_idx, "-vaapi_device must appear BEFORE -i -"
        assert cmd[vaapi_idx + 1] == "/dev/dri/renderD128"
        assert "-vf" in cmd
        vf = cmd[cmd.index("-vf") + 1]
        assert "format=nv12,hwupload" in vf
        assert not _has_pix_fmt_value(cmd, "yuv420p"), "h264_vaapi must NOT pass -pix_fmt yuv420p"
    elif encoder == "h264_qsv":
        assert "-vf" in cmd
        vf = cmd[cmd.index("-vf") + 1]
        assert "nv12" in vf
        assert not _has_pix_fmt_value(cmd, "yuv420p"), "h264_qsv must NOT force -pix_fmt yuv420p"
    elif encoder == "h264_nvenc":
        assert "h264_nvenc" in cmd
        assert _has_pix_fmt_value(cmd, "yuv420p")
    elif encoder == "h264_amf":
        assert "h264_amf" in cmd
        assert _has_pix_fmt_value(cmd, "yuv420p")
    elif encoder == "h264_mf":
        assert "h264_mf" in cmd
        assert "-profile:v" not in cmd
        assert _has_pix_fmt_value(cmd, "yuv420p")
    elif encoder == "libx264" and is_depth:
        assert "ultrafast" in cmd
        assert _has_pix_fmt_value(cmd, "gray")  # rawvideo stdin pix_fmt
        assert _has_pix_fmt_value(cmd, "yuv420p")
        assert "depth" in label
    elif encoder == "libx264" and not is_depth:
        assert "superfast" in cmd
        assert _has_pix_fmt_value(cmd, "rgb24")
        assert _has_pix_fmt_value(cmd, "yuv420p")


def test_probe_encoder_listed_but_dry_run_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    ve = importlib.reload(video_encoder)
    monkeypatch.setattr(ve.shutil, "which", lambda cmd: "/usr/bin/ffmpeg" if cmd == "ffmpeg" else None)

    def _fake_run(cmd, *args, **kwargs):
        if "-encoders" in cmd:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=" V..... h264_vaapi           H.264/AVC (VAAPI)\n",
                stderr="",
            )
        # Simulate driver failure on actual 2-frame encode
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="Device creation failed: -5")

    monkeypatch.setattr(ve.subprocess, "run", _fake_run)
    ok, msg = ve.probe_encoder("h264_vaapi", vaapi_device="/dev/dri/renderD128")
    assert ok is False
    assert isinstance(msg, str) and len(msg) > 0


def test_probe_encoder_dry_run_succeeds_with_nonempty_output(monkeypatch: pytest.MonkeyPatch) -> None:
    ve = importlib.reload(video_encoder)
    monkeypatch.setattr(ve.shutil, "which", lambda cmd: "/usr/bin/ffmpeg" if cmd == "ffmpeg" else None)

    def _fake_run(cmd, *args, **kwargs):
        if "-encoders" in cmd:
            return subprocess.CompletedProcess(
                cmd,
                0,
                stdout=" V..... h264_nvenc           NVIDIA NVENC H.264 encoder\n",
                stderr="",
            )
        # Write non-empty bytes to the temp mp4 output path (last arg)
        Path(cmd[-1]).write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(ve.subprocess, "run", _fake_run)
    ok, _msg = ve.probe_encoder("h264_nvenc")
    assert ok is True


def test_plan_worker_encoders_hybrid_scheduling() -> None:
    # Single GPU NVENC (cap 2/GPU) with 5 workers -> 2 NVENC + 3 CPU
    p_nv1 = video_encoder.plan_worker_encoders(5, "h264_nvenc", gpu_count=1)
    assert len(p_nv1) == 5
    assert p_nv1.count("h264_nvenc") == 2
    assert p_nv1.count("libx264") == 3

    # Dual GPU NVENC (cap 2/GPU) with 6 workers -> 4 NVENC + 2 CPU
    p_nv2 = video_encoder.plan_worker_encoders(6, "h264_nvenc", gpu_count=2)
    assert len(p_nv2) == 6
    assert p_nv2.count("h264_nvenc") == 4
    assert p_nv2.count("libx264") == 2

    # Single GPU QSV (cap 3/GPU) with 5 workers -> 3 QSV + 2 CPU
    p_qsv = video_encoder.plan_worker_encoders(5, "h264_qsv", gpu_count=1)
    assert len(p_qsv) == 5
    assert p_qsv.count("h264_qsv") == 3
    assert p_qsv.count("libx264") == 2

    # CPU encoder -> all libx264
    p_cpu = video_encoder.plan_worker_encoders(4, "libx264", gpu_count=2)
    assert p_cpu == ["libx264"] * 4
