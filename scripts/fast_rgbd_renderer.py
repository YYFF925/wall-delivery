#!/usr/bin/env python3
"""Single-pass RGB + Metric Depth MuJoCo offscreen renderer & async CFR FFmpeg pipe writer."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import mujoco
import numpy as np


class FastRGBDRenderer:
    """Renders RGB (uint8) and metric Depth (float32 meters) in a SINGLE OpenGL render pass.

    Uses mujoco.mjr_readPixels(rgb_buf, depth_buf, rect, con) once per camera view,
    then linearizes the reverse-Z NDC buffer using the exact formula from MuJoCo 4.2.0.
    """

    def __init__(self, model: mujoco.MjModel, height: int = 720, width: int = 1280) -> None:
        self._renderer = mujoco.Renderer(model, height=height, width=width)
        self._model = model
        self._height = height
        self._width = width
        self._rect = self._renderer._rect
        self._rgb_raw = np.empty((height, width, 3), dtype=np.uint8)
        self._depth_raw = np.empty((height, width), dtype=np.float32)

        extent = float(model.stat.extent)
        znear = np.float32(float(model.vis.map.znear) * extent)
        zfar = np.float32(float(model.vis.map.zfar) * extent)
        self._znear = znear
        self._zfar = zfar
        c_coef = -(zfar + znear) / (zfar - znear)
        d_coef = -(np.float32(2.0) * zfar * znear) / (zfar - znear)
        # Reverse-Z mode used by MuJoCo mjr_context
        self._c_coef = np.float32(-0.5) * c_coef - np.float32(0.5)
        self._d_coef = np.float32(-0.5) * d_coef

    def _linearize_depth(self, depth_buf: np.ndarray, orthographic: bool = False) -> np.ndarray:
        if orthographic:
            out_64 = float(self._zfar) - depth_buf.astype(np.float64) * float(self._zfar - self._znear)
        else:
            out_64 = float(self._d_coef) / (depth_buf.astype(np.float64) + float(self._c_coef))
        return out_64.astype(np.float32)

    def render_rgbd(
        self,
        data: mujoco.MjData,
        camera: mujoco.MjvCamera | str | int = -1,
        scene_option: mujoco.MjvOption | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        self._renderer.disable_depth_rendering()
        self._renderer.update_scene(data, camera=camera, scene_option=scene_option)
        if self._renderer._gl_context:
            self._renderer._gl_context.make_current()
        mujoco.mjr_render(self._rect, self._renderer._scene, self._renderer._mjr_context)
        mujoco.mjr_readPixels(self._rgb_raw, self._depth_raw, self._rect, self._renderer._mjr_context)

        # Match MuJoCo classic Renderer: flipud when using GLFW/EGL/OSMesa GL context
        ortho = bool(self._renderer._scene.camera[0].orthographic)
        depth_m = self._linearize_depth(self._depth_raw, orthographic=ortho)
        if self._renderer._gl_context:
            rgb_out = np.ascontiguousarray(self._rgb_raw[::-1])
            depth_out = np.ascontiguousarray(depth_m[::-1])
        else:
            rgb_out = self._rgb_raw.copy()
            depth_out = depth_m
        return rgb_out, depth_out

    def verify_depth_accuracy(
        self,
        data: mujoco.MjData,
        camera: mujoco.MjvCamera | str | int = -1,
        scene_option: mujoco.MjvOption | None = None,
    ) -> dict[str, float]:
        """Compare single-pass RGB+D against official MuJoCo Renderer.render()."""
        rgb_fast, depth_fast = self.render_rgbd(data, camera=camera, scene_option=scene_option)

        self._renderer.disable_depth_rendering()
        self._renderer.update_scene(data, camera=camera, scene_option=scene_option)
        rgb_ref = self._renderer.render()

        self._renderer.enable_depth_rendering()
        self._renderer.update_scene(data, camera=camera, scene_option=scene_option)
        depth_ref = self._renderer.render()
        self._renderer.disable_depth_rendering()

        rgb_diff = float(np.abs(rgb_fast.astype(np.int16) - rgb_ref.astype(np.int16)).max())
        valid = np.isfinite(depth_ref) & np.isfinite(depth_fast) & (depth_ref > 0.05) & (depth_ref < 50.0)
        if np.any(valid):
            d_err = np.abs(depth_fast[valid] - depth_ref[valid])
            max_err = float(d_err.max())
            mean_err = float(d_err.mean())
            p99_err = float(np.percentile(d_err, 99.0))
        else:
            max_err = mean_err = p99_err = 0.0

        return {
            "rgb_max_abs_diff": rgb_diff,
            "depth_max_err_m": max_err,
            "depth_p99_err_m": p99_err,
            "depth_mean_err_m": mean_err,
            "depth_ref_min_m": float(depth_ref[valid].min()) if np.any(valid) else 0.0,
            "depth_ref_max_m": float(depth_ref[valid].max()) if np.any(valid) else 0.0,
            "flipped_check_err_m": float(
                np.abs(depth_fast[::-1][valid] - depth_ref[valid]).mean()
            ) if np.any(valid) else 0.0,
        }

    def close(self) -> None:
        self._renderer.close()


def _has_nvenc() -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    try:
        out = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return "h264_nvenc" in out.stdout
    except Exception:
        return False


_NVENC_AVAILABLE: bool | None = None


class FFmpegPipeWriter:
    """Persistent stdin-pipe FFmpeg CFR video encoder for RGB or quantized grayscale Depth."""

    def __init__(
        self,
        out_path: Path,
        width: int,
        height: int,
        fps: int = 30,
        is_depth: bool = False,
        use_nvenc: bool = True,
        crf_or_cq: int = 23,
    ) -> None:
        global _NVENC_AVAILABLE
        if _NVENC_AVAILABLE is None:
            _NVENC_AVAILABLE = _has_nvenc()

        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = width
        self.height = height
        self.fps = fps
        self.is_depth = is_depth
        self.frame_count = 0

        pix_fmt_in = "gray" if is_depth else "rgb24"
        actual_nvenc = use_nvenc and _NVENC_AVAILABLE and (not is_depth)

        if actual_nvenc:
            vcodec_args = ["-c:v", "h264_nvenc", "-preset", "p2", "-rc", "vbr", "-cq", str(crf_or_cq), "-b:v", "0"]
            self.encoder_name = "h264_nvenc"
        elif is_depth:
            vcodec_args = ["-c:v", "libx264", "-preset", "ultrafast", "-crf", str(crf_or_cq)]
            self.encoder_name = "libx264_ultrafast_depth"
        else:
            vcodec_args = ["-c:v", "libx264", "-preset", "superfast", "-threads", "2", "-crf", str(crf_or_cq)]
            self.encoder_name = "libx264_superfast"

        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel", "error",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", pix_fmt_in,
            "-s", f"{width}x{height}",
            "-r", str(fps),
            "-i", "-",
            "-an",
            *vcodec_args,
            "-r", str(fps),
            "-fps_mode", "cfr",
            "-g", str(fps),
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(self.out_path),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )

    def write(self, frame: np.ndarray) -> None:
        assert self._proc.stdin is not None
        if not frame.flags.c_contiguous:
            frame = np.ascontiguousarray(frame)
        self._proc.stdin.write(frame.tobytes())
        self.frame_count += 1

    def close(self) -> None:
        if self._proc.stdin is not None:
            try:
                self._proc.stdin.close()
            except BrokenPipeError:
                pass
        stderr = b""
        if self._proc.stderr is not None:
            stderr = self._proc.stderr.read()
            self._proc.stderr.close()
        rc = self._proc.wait()
        if rc != 0:
            raise RuntimeError(
                f"FFmpeg failed ({self.encoder_name}, rc={rc}) for {self.out_path}: "
                f"{stderr.decode('utf-8', errors='replace')}"
            )


def depth_to_gray8(depth_m: np.ndarray, near_m: float = 0.0, far_m: float = 10.0) -> np.ndarray:
    """Linearly quantize metric depth [near_m, far_m] to uint8 grayscale."""
    d = np.clip((depth_m - near_m) / max(far_m - near_m, 1e-6), 0.0, 1.0)
    return (d * 255.0 + 0.5).astype(np.uint8)
