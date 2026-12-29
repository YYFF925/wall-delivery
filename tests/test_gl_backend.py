"""Cross-platform mock and contract tests for scripts/production/gl_backend.py."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PROD_DIR = REPO_ROOT / "scripts" / "production"
if str(PROD_DIR) not in sys.path:
    sys.path.insert(0, str(PROD_DIR))

import gl_backend  # noqa: E402


class _OsProxy:
    """Delegate all attributes to stdlib os while overriding .name without breaking pathlib."""

    def __init__(self, name: str):
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def __getattr__(self, item: str):
        return getattr(os, item)


def _patch_os_name(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setattr(gl_backend, "os", _OsProxy(name))


def test_gl_backends_constant() -> None:
    assert gl_backend.GL_BACKENDS == ("auto", "egl", "glfw", "osmesa")


def test_has_linux_display() -> None:
    assert gl_backend.has_linux_display({}) is False
    assert gl_backend.has_linux_display({"DISPLAY": ""}) is False
    assert gl_backend.has_linux_display({"DISPLAY": ":0"}) is True
    assert gl_backend.has_linux_display({"WAYLAND_DISPLAY": "wayland-0"}) is True
    assert gl_backend.has_linux_display({"DISPLAY": "", "WAYLAND_DISPLAY": "wayland-1"}) is True


def test_select_gl_backend_windows_default_glfw(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_os_name(monkeypatch, "nt")
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    monkeypatch.setattr(gl_backend, "probe_gl_backend", lambda b, device_id=None, timeout=12.0: (True, "ok"))

    res = gl_backend.select_gl_backend(preferred="auto", probe=True)
    assert res["backend"] == "glfw"


def test_select_gl_backend_linux_headless_egl_then_osmesa(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_os_name(monkeypatch, "posix")
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)

    probed: list[str] = []

    def _fake_probe(backend: str, device_id=None, timeout=12.0):
        probed.append(backend)
        if backend == "egl":
            return False, "EGL_NOT_INITIALIZED"
        if backend == "osmesa":
            return True, "ok"
        return False, "unexpected"

    monkeypatch.setattr(gl_backend, "probe_gl_backend", _fake_probe)
    res = gl_backend.select_gl_backend(preferred="auto", probe=True)
    assert res["backend"] == "osmesa"
    assert probed == ["egl", "osmesa"]
    assert "glfw" not in probed


def test_select_gl_backend_linux_desktop_order(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_os_name(monkeypatch, "posix")
    monkeypatch.delenv("MUJOCO_GL", raising=False)
    monkeypatch.setenv("DISPLAY", ":0")

    probed: list[str] = []

    def _fake_probe(backend: str, device_id=None, timeout=12.0):
        probed.append(backend)
        return (backend == "glfw", "ok" if backend == "glfw" else "fail")

    monkeypatch.setattr(gl_backend, "probe_gl_backend", _fake_probe)
    res = gl_backend.select_gl_backend(preferred="auto", probe=True)
    assert res["backend"] == "glfw"
    assert probed == ["egl", "glfw"]


def test_select_gl_backend_honors_existing_mujoco_gl_env(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_os_name(monkeypatch, "posix")
    monkeypatch.setenv("MUJOCO_GL", "osmesa")
    called = False

    def _should_not_probe(*args, **kwargs):
        nonlocal called
        called = True
        return True, "ok"

    monkeypatch.setattr(gl_backend, "probe_gl_backend", _should_not_probe)
    res = gl_backend.select_gl_backend(preferred="auto", probe=True)
    assert res["backend"] == "osmesa"
    assert called is False


def test_configure_mujoco_gl_env_sets_egl_and_device_id(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_os_name(monkeypatch, "posix")
    monkeypatch.setattr(
        gl_backend,
        "select_gl_backend",
        lambda preferred="auto", device_id=None, probe=True: {
            "backend": "egl",
            "device_id": device_id,
            "probed": {"egl": "ok"},
        },
    )

    with patch.dict(os.environ, {}, clear=False):
        os.environ.pop("MUJOCO_GL", None)
        os.environ.pop("MUJOCO_EGL_DEVICE_ID", None)
        info = gl_backend.configure_mujoco_gl_env(preferred="egl", device_id=1, probe=False)
        assert info["backend"] == "egl"
        assert os.environ["MUJOCO_GL"] == "egl"
        assert os.environ["MUJOCO_EGL_DEVICE_ID"] == "1"


def test_child_gl_env_assigns_per_worker_gpu_and_vaapi(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_os_name(monkeypatch, "posix")
    base = {"PATH": "/usr/bin", "HOME": "/tmp"}
    gpu = {"index": 2, "render_node": "/dev/dri/renderD130", "vendor": "amd"}

    env = gl_backend.child_gl_env(base, backend="egl", gpu=gpu, worker_idx=1)
    assert env["MUJOCO_GL"] == "egl"
    assert env["MUJOCO_EGL_DEVICE_ID"] == "2"
    assert env["WALL_DELIVERY_VAAPI_DEVICE"] == "/dev/dri/renderD130"
    assert "MUJOCO_GL" not in base  # must not mutate caller dict


def test_make_context_current_safe_cases() -> None:
    # None renderer
    gl_backend.make_context_current(None)

    # Renderer without _gl_context attribute
    gl_backend.make_context_current(SimpleNamespace())

    # Renderer with _gl_context = None
    gl_backend.make_context_current(SimpleNamespace(_gl_context=None))

    # Renderer with valid context
    calls = []
    ctx = SimpleNamespace(make_current=lambda: calls.append(True))
    gl_backend.make_context_current(SimpleNamespace(_gl_context=ctx))
    assert calls == [True]


def test_import_gl_backend_does_not_import_mujoco() -> None:
    code = (
        f"import sys; sys.path.insert(0, {str(PROD_DIR)!r}); "
        "import gl_backend; "
        "assert 'mujoco' not in sys.modules, 'mujoco was eagerly imported!'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=10)
    assert proc.returncode == 0, f"stderr={proc.stderr!r} stdout={proc.stdout!r}"
