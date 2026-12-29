#!/usr/bin/env python3
"""Cross-platform MuJoCo offscreen OpenGL backend discovery and configuration.

Pure standard library at module import time: NEVER import `mujoco` at top level.
"""

from __future__ import annotations

import contextlib
import inspect
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

GL_BACKENDS: tuple[str, ...] = ("auto", "egl", "glfw", "osmesa")

_PROBE_SCRIPT = """
import sys
import mujoco
import numpy as np

xml = '<mujoco><worldbody><light pos="0 0 2"/><geom type="sphere" size="0.2"/></worldbody></mujoco>'
m = mujoco.MjModel.from_xml_string(xml)
d = mujoco.MjData(m)
mujoco.mj_forward(m, d)
r = mujoco.Renderer(m, height=64, width=64)
try:
    r.update_scene(d)
    img = r.render()
    if img.shape != (64, 64, 3):
        raise RuntimeError(f"unexpected render shape: {img.shape}")
finally:
    r.close()
print("OK")
""".strip()


def _creationflags() -> int:
    return subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0


def has_linux_display(env: dict[str, str] | None = None) -> bool:
    """Return True if a Linux X11 or Wayland display server is configured."""
    target = os.environ if env is None else env
    display = str(target.get("DISPLAY") or "").strip()
    wayland = str(target.get("WAYLAND_DISPLAY") or "").strip()
    return bool(display or wayland)


def probe_gl_backend(
    backend: str,
    device_id: int | None = None,
    timeout: float = 12.0,
) -> tuple[bool, str]:
    """Probe a MuJoCo GL backend inside an isolated child Python process."""
    cand = (backend or "").strip().lower()
    if not cand:
        return False, "empty backend"

    env = os.environ.copy()
    env["MUJOCO_GL"] = cand
    if cand == "egl" and device_id is not None:
        env["MUJOCO_EGL_DEVICE_ID"] = str(int(device_id))

    try:
        proc = subprocess.run(
            [sys.executable, "-c", _PROBE_SCRIPT],
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=_creationflags(),
        )
    except subprocess.TimeoutExpired:
        return False, f"timeout after {timeout}s"
    except Exception as exc:
        return False, str(exc)

    if proc.returncode == 0 and "OK" in (proc.stdout or ""):
        return True, "ok"

    err_text = (proc.stderr or proc.stdout or "").strip()
    last_line = err_text.splitlines()[-1] if err_text else f"rc={proc.returncode}"
    return False, last_line[:240]


def select_gl_backend(
    preferred: str = "auto",
    device_id: int | None = None,
    probe: bool = True,
) -> dict[str, Any]:
    """Select the best working MuJoCo GL backend for the current platform."""
    pref = (preferred or "auto").strip().lower()
    if pref == "auto":
        env_gl = (os.environ.get("MUJOCO_GL") or "").strip().lower()
        if env_gl:
            return {
                "backend": env_gl,
                "device_id": device_id,
                "probed": {env_gl: "honored MUJOCO_GL env"},
            }

    if pref != "auto":
        candidates = [pref]
    elif os.name == "nt":
        candidates = ["glfw"]
    elif has_linux_display():
        candidates = ["egl", "glfw", "osmesa"]
    else:
        candidates = ["egl", "osmesa"]

    if not probe:
        return {
            "backend": candidates[0],
            "device_id": device_id,
            "probed": {},
        }

    probed: dict[str, str] = {}
    for cand in candidates:
        ok, detail = probe_gl_backend(cand, device_id=device_id)
        probed[cand] = detail
        if ok:
            return {
                "backend": cand,
                "device_id": device_id,
                "probed": probed,
            }

    return {
        "backend": candidates[-1],
        "device_id": device_id,
        "probed": probed,
        "error": "; ".join(f"{k}: {v}" for k, v in probed.items()),
    }


def configure_mujoco_gl_env(
    preferred: str = "auto",
    device_id: int | None = None,
    probe: bool = True,
) -> dict[str, Any]:
    """Select and apply MUJOCO_GL env vars. Must be called BEFORE `import mujoco`."""
    pref = (preferred or "auto").strip().lower()
    info = select_gl_backend(preferred=pref, device_id=device_id, probe=probe)
    backend = str(info.get("backend") or "").strip().lower()

    if backend and (os.name != "nt" or pref != "auto"):
        os.environ["MUJOCO_GL"] = backend
    if backend == "egl" and device_id is not None:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(int(device_id))

    return info


def child_gl_env(
    base_env: dict[str, str],
    backend: str,
    gpu: dict[str, Any] | None = None,
    worker_idx: int = 0,
) -> dict[str, str]:
    """Build a child-process environment dict with GL and VAAPI device overrides."""
    _ = worker_idx
    env = dict(base_env)
    chosen = (backend or "").strip().lower()
    if chosen:
        env["MUJOCO_GL"] = chosen

    if gpu:
        render_node = str(gpu.get("render_node") or "").strip()
        if render_node:
            env["WALL_DELIVERY_VAAPI_DEVICE"] = render_node
        if os.name != "nt" and chosen == "egl":
            gpu_idx = gpu.get("index")
            if gpu_idx is not None:
                env["MUJOCO_EGL_DEVICE_ID"] = str(int(gpu_idx))

    return env


@contextlib.contextmanager
def _gl_init_lock(lock_file: Path | str | None, timeout_s: float = 25.0):
    """Cross-process atomic lock file to serialize Windows WGL/GLFW renderer initialization."""
    if not lock_file:
        yield
        return
    lp = Path(lock_file)
    try:
        lp.parent.mkdir(parents=True, exist_ok=True)
    except OSError:
        yield
        return
    fd: int | None = None
    deadline = time.monotonic() + max(1.0, float(timeout_s))
    while time.monotonic() < deadline:
        try:
            fd = os.open(str(lp), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode("ascii", errors="ignore"))
            break
        except FileExistsError:
            try:
                if (time.time() - lp.stat().st_mtime) > timeout_s:
                    lp.unlink(missing_ok=True)
                    continue
            except OSError:
                pass
            time.sleep(0.15)
        except OSError:
            break
    try:
        yield
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
            try:
                lp.unlink(missing_ok=True)
            except OSError:
                pass


def create_renderer_with_retry(
    model: Any,
    height: int,
    width: int,
    max_geom: int = 12000,
    max_attempts: int = 4,
    lock_file: Path | str | None = None,
):
    """Create a `mujoco.Renderer` with cross-process lock & retry backoff for concurrent GL init."""
    import mujoco

    backoffs = (2.0, 3.5, 5.0)
    kwargs: dict[str, Any] = {"height": height, "width": width}
    try:
        sig = inspect.signature(mujoco.Renderer.__init__)
        if "max_geom" in sig.parameters:
            kwargs["max_geom"] = max_geom
    except Exception:
        pass

    attempts = max(1, int(max_attempts))
    last_exc: Exception | None = None
    for attempt in range(attempts):
        try:
            with _gl_init_lock(lock_file):
                ren = mujoco.Renderer(model, **kwargs)
                if os.name == "nt":
                    time.sleep(0.35)
                return ren
        except Exception as exc:
            last_exc = exc
            msg = str(exc).lower()
            if os.name == "nt" and any(k in msg for k in ("gladloadgl", "glcontext", "glfw")):
                glfw_mod = sys.modules.get("glfw")
                if glfw_mod is not None and hasattr(glfw_mod, "terminate"):
                    try:
                        glfw_mod.terminate()
                    except Exception:
                        pass
            if attempt >= attempts - 1:
                raise
            delay = backoffs[min(attempt, len(backoffs) - 1)]
            time.sleep(delay)

    assert last_exc is not None
    raise last_exc


def make_context_current(renderer: Any) -> None:
    """Safely activate a renderer's OpenGL context if one exists."""
    if renderer is None:
        return
    ctx = getattr(renderer, "_gl_context", None)
    if ctx is not None and hasattr(ctx, "make_current"):
        ctx.make_current()
