"""Repository-wide integration and contract verification tests."""

from __future__ import annotations

import inspect
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PROD_DIR = REPO_ROOT / "scripts" / "production"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(PROD_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def test_pyproject_toml_cross_platform_deps() -> None:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = data["project"]
    assert project["requires-python"] == ">=3.11,<3.14"

    core_deps = [d.lower() for d in project.get("dependencies", [])]
    assert not any(d.startswith("sapien") for d in core_deps), f"sapien in core deps: {core_deps}"
    assert not any(d.startswith("usd-core") for d in core_deps), f"usd-core in core deps: {core_deps}"

    extras = project.get("optional-dependencies", {})
    for key in ("usd", "sapien", "dev", "all"):
        assert key in extras, f"Missing optional-dependencies.{key}"


def _assert_gl_configured_before_mujoco_import(py_path: Path) -> None:
    lines = py_path.read_text(encoding="utf-8").splitlines()
    gl_line = None
    mj_line = None
    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        if (
            gl_line is None
            and "configure_mujoco_gl_env(" in stripped
            and not stripped.startswith(("from ", "import ", "def "))
        ):
            gl_line = idx
        if mj_line is None and (stripped == "import mujoco" or stripped.startswith("import mujoco ")):
            mj_line = idx
    assert gl_line is not None, f"{py_path.name} never calls configure_mujoco_gl_env()"
    assert mj_line is not None, f"{py_path.name} does not import mujoco"
    assert gl_line < mj_line, (
        f"{py_path.name}: configure_mujoco_gl_env() on line {gl_line} "
        f"must appear BEFORE 'import mujoco' on line {mj_line}"
    )


def test_worker_daemon_configures_gl_before_mujoco_import() -> None:
    _assert_gl_configured_before_mujoco_import(PROD_DIR / "worker_daemon.py")


def test_fast_rgbd_renderer_configures_gl_before_mujoco_import() -> None:
    _assert_gl_configured_before_mujoco_import(SCRIPTS_DIR / "fast_rgbd_renderer.py")


def test_benchmark_renderers_has_no_personal_path() -> None:
    text = (SCRIPTS_DIR / "benchmark_renderers.py").read_text(encoding="utf-8")
    assert r"C:\Users\fei" not in text
    assert "C:/Users/fei" not in text


def test_assemble_lerobot_v3_concat_mp4s_supports_fps_and_fallback() -> None:
    src = (PROD_DIR / "assemble_lerobot_v3.py").read_text(encoding="utf-8")
    assert "def _concat_mp4s(" in src
    assert "libx264" in src

    try:
        import assemble_lerobot_v3
    except ImportError as exc:
        pytest.skip(f"Optional runtime dep missing for assemble_lerobot_v3 import: {exc}")

    sig = inspect.signature(assemble_lerobot_v3._concat_mp4s)
    assert "fps" in sig.parameters, f"_concat_mp4s missing fps parameter: {sig}"


def test_worker_daemon_help_runs_cleanly() -> None:
    proc = subprocess.run(
        [sys.executable, str(PROD_DIR / "worker_daemon.py"), "--help"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        err = proc.stderr or proc.stdout
        if "ModuleNotFoundError" in err:
            pytest.skip(f"Optional runtime dependency missing: {err.splitlines()[-1]}")
        pytest.fail(f"worker_daemon.py --help failed (rc={proc.returncode}):\n{err}")

    out = proc.stdout
    for flag in ("--encoder", "--gl-backend", "--gpu-ids"):
        assert flag in out, f"Missing CLI flag {flag} in worker_daemon.py --help"
