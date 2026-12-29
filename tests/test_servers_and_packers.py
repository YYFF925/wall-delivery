"""Tests for cluster servers (stdlib-only, dual-format heartbeats), packers, and launchers."""

from __future__ import annotations

import ast
import importlib
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PROD_DIR = REPO_ROOT / "scripts" / "production"
if str(PROD_DIR) not in sys.path:
    sys.path.insert(0, str(PROD_DIR))


def _top_level_imports(py_path: Path) -> set[str]:
    source = py_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(py_path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                names.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


@pytest.mark.parametrize(
    "filename",
    ["monitor_server.py", "storage_hub_server.py", "collector_server.py"],
)
def test_servers_parse_cleanly_and_are_stdlib_only(filename: str) -> None:
    path = PROD_DIR / filename
    assert path.exists()
    imports = _top_level_imports(path)
    stdlib = sys.stdlib_module_names | {"__future__"}
    non_stdlib = sorted(m for m in imports if m not in stdlib)
    assert not non_stdlib, f"{filename} imports non-stdlib modules: {non_stdlib}"


def test_monitor_server_preserves_defaults_and_renders_legacy_and_linux_heartbeats() -> None:
    import monitor_server

    src = (PROD_DIR / "monitor_server.py").read_text(encoding="utf-8")
    assert '"kelan"' in src
    assert '"kelan@123"' in src

    importlib.reload(monitor_server)
    now = time.time()
    legacy_win = {
        "pc_id": "win-rtx4090d-01",
        "ts": now,
        "ip": "192.168.1.101",
        "ips": ["192.168.1.101"],
        "cpu_name": "Intel Core i9-14900K",
        "cpu_logical": 32,
        "ram_gb": 64.0,
        "gpu_name": "NVIDIA GeForce RTX 4090 D",
        "vram_mb": 24576,
        "workers": 4,
        "camera_hours": 1.25,
        "vid_min_per_hr": 18.5,
        "done_episodes": 12,
        "ready_packs": 12,
        "hours_mode": "sim_1x",
        "num_cameras": 3,
        "cpu_pct": 52.0,
        "ram_pct": 40.0,
        "gpu_util_pct": 85.0,
        "vram_used_mb": 6000,
        "vram_total_mb": 24576,
        "gpu_temp_c": 66.0,
        "robot_type": "spray",
    }
    linux_amd = {
        "pc_id": "linux-amd-01",
        "ts": now,
        "ip": "192.168.1.202",
        "ips": ["192.168.1.202"],
        "cpu_name": "AMD Ryzen 9 7950X",
        "cpu_logical": 32,
        "ram_gb": 64.0,
        "gpu_name": "AMD Radeon RX 7900 XTX",
        "vram_mb": 24576,
        "workers": 4,
        "camera_hours": 0.75,
        "vid_min_per_hr": 14.0,
        "done_episodes": 6,
        "ready_packs": 6,
        "hours_mode": "sim_1x",
        "num_cameras": 3,
        "cpu_pct": 48.0,
        "ram_pct": 33.0,
        "gpu_util_pct": 78.0,
        "vram_used_mb": 4500,
        "vram_total_mb": 24576,
        "gpu_temp_c": 61.5,
        "robot_type": "sanding",
        "os_name": "linux",
        "gpu_vendor": "amd",
        "gpu_count": 1,
        "gl_backend": "egl",
        "encoder_summary": "h264_vaapi x2 + libx264 x2",
    }

    try:
        with monitor_server._LOCK:
            monitor_server._NODES.clear()
            monitor_server._NODES[legacy_win["pc_id"]] = legacy_win
            monitor_server._NODES[linux_amd["pc_id"]] = linux_amd

        html_bytes = monitor_server._render_dashboard_html(live_mode=True)
        html_text = html_bytes.decode("utf-8")
        assert "win-rtx4090d-01" in html_text
        assert "linux-amd-01" in html_text
        assert "RTX 4090 D" in html_text
        assert "RX 7900 XTX" in html_text
    finally:
        with monitor_server._LOCK:
            monitor_server._NODES.clear()


def test_packers_preserve_production_defaults() -> None:
    bp_src = (PROD_DIR / "build_portable_pack.py").read_text(encoding="utf-8")
    bh_src = (PROD_DIR / "build_storage_hub_pack.py").read_text(encoding="utf-8")

    for src in (bp_src, bh_src):
        assert "https://qiangmian.feiron.top" in src
        assert "kelan" in src
        assert "kelan@123" in src

    assert r"F:\数据\仿真" in bh_src


def test_packers_linux_flag_and_shell_helper_syntax() -> None:
    bp_src = (PROD_DIR / "build_portable_pack.py").read_text(encoding="utf-8")
    bh_src = (PROD_DIR / "build_storage_hub_pack.py").read_text(encoding="utf-8")
    assert "--target-os" in bp_src
    assert "--target-os" in bh_src
    assert "tar.gz" in bp_src
    assert "tar.gz" in bh_src


@pytest.mark.parametrize(
    "rel_path",
    [
        "run_worker.sh",
        "run_smoke_test.sh",
        "docker/entrypoint.sh",
    ],
)
def test_shell_scripts_exist_lf_and_valid_syntax(rel_path: str) -> None:
    path = REPO_ROOT / rel_path
    assert path.exists(), f"Missing {rel_path}"
    raw = path.read_bytes()
    assert b"\r\n" not in raw, f"{rel_path} must use LF line endings, not CRLF"
    text = raw.decode("utf-8")
    assert text.startswith("#!/"), f"{rel_path} must have a shebang"

    bash = shutil.which("bash")
    if bash and "system32" not in bash.lower() and "windowsapps" not in bash.lower():
        proc = subprocess.run([bash, "-n", str(path)], capture_output=True, text=True, timeout=10)
        assert proc.returncode == 0, f"bash -n failed for {rel_path}: {proc.stderr}"


@pytest.mark.parametrize(
    "rel_path",
    [
        "run_worker.bat",
        "run_smoke_test.bat",
    ],
)
def test_batch_scripts_exist_ascii_and_crlf(rel_path: str) -> None:
    path = REPO_ROOT / rel_path
    assert path.exists(), f"Missing {rel_path}"
    raw = path.read_bytes()
    raw.decode("ascii")  # raises UnicodeDecodeError if non-ASCII
    assert b"\r\n" in raw, f"{rel_path} must use CRLF line endings"
    without_crlf = raw.replace(b"\r\n", b"")
    assert b"\n" not in without_crlf, f"{rel_path} contains bare LF line endings"


def test_docker_files_exist() -> None:
    dockerfile = REPO_ROOT / "Dockerfile"
    compose = REPO_ROOT / "docker-compose.yml"
    entrypoint = REPO_ROOT / "docker" / "entrypoint.sh"
    assert dockerfile.exists()
    assert compose.exists()
    assert entrypoint.exists()

    df_text = dockerfile.read_text(encoding="utf-8")
    assert "python:3.11-slim" in df_text
    assert "ffmpeg" in df_text
    assert "libegl1" in df_text
    assert "libosmesa6" in df_text

    dc_text = compose.read_text(encoding="utf-8")
    for profile in ("amd-intel", "nvidia", "cpu"):
        assert profile in dc_text


def test_storage_hub_fast_register_and_corrupt_pack_resilience(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    import storage_hub_server

    root = tmp_path / "sim"
    p1 = root / "乳胶漆喷涂" / "spray_S000_20261229_000001_aaaa1111_v3"
    p1.mkdir(parents=True)
    (p1 / "READY.ok").write_text(
        json.dumps({"station_id": "S000", "num_frames": 10800, "fps": 30, "num_cameras": 3, "state_sha256": "sha_one"}),
        encoding="utf-8",
    )
    bad = root / "腻子打磨" / "sand_S001_bad_v3"
    bad.mkdir(parents=True)
    (bad / "READY.ok").write_text("{corrupt", encoding="utf-8")

    scanner = storage_hub_server.StorageScanner({"root_dir": str(root)}, tmp_path / "cache.json")
    s0 = scanner.scan_once()
    assert s0["total_packs"] == 2  # corrupt JSON still safe or skipped without crashing loop
    assert s0["total_hours_1x"] == pytest.approx(0.1, abs=1e-4)

    # Simulate _parse_pack_entry raising OSError on corrupt dir -> scan_once must survive
    orig_parse = storage_hub_server._parse_pack_entry

    def _boom_on_bad(pack_dir, *args, **kwargs):
        if "bad_v3" in pack_dir.name:
            raise OSError("simulated USB HDD lock")
        return orig_parse(pack_dir, *args, **kwargs)

    monkeypatch.setattr(storage_hub_server, "_parse_pack_entry", _boom_on_bad)
    s1 = scanner.scan_once()
    assert s1["total_packs"] >= 1
    assert s1["total_hours_1x"] == pytest.approx(0.1, abs=1e-4)

    # Fast O(1) register of newly arrived pack increments hours immediately
    p2 = root / "腻子喷涂收刮" / "putty_S002_20261229_000002_bbbb2222_v3"
    p2.mkdir(parents=True)
    (p2 / "READY.ok").write_text(
        json.dumps({"station_id": "S002", "num_frames": 21600, "fps": 30, "num_cameras": 3, "state_sha256": "sha_two"}),
        encoding="utf-8",
    )
    assert scanner.register_pack_fast(p2) is True
    s2 = scanner.get_summary()
    assert s2["total_hours_1x"] == pytest.approx(0.3, abs=1e-4)

    # Duplicate SHA pack must not double-count
    p_dup = root / "腻子喷涂收刮" / "putty_S002_dup_v3"
    p_dup.mkdir(parents=True)
    (p_dup / "READY.ok").write_text(
        json.dumps({"station_id": "S002", "num_frames": 21600, "fps": 30, "num_cameras": 3, "state_sha256": "sha_two"}),
        encoding="utf-8",
    )
    assert scanner.register_pack_fast(p_dup) is True
    s3 = scanner.get_summary()
    assert s3["total_hours_1x"] == pytest.approx(0.3, abs=1e-4)
    assert s3["duplicates_skipped"] >= 1
