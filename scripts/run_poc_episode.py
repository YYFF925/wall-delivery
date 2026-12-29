#!/usr/bin/env python3
"""End-to-end 6-camera 720p@30fps POC recorder producing a valid LeRobot v3.0 dataset
plus a 2x3 synchronized preview video and 4-phase filmstrip sheet.

Pipeline:
  - Loads interior_baked_scene.xml + fengtan_p320_sander.xml
  - Plans a realistic 2-bay full-wall sanding trajectory:
      unfold -> bay1 lower -> lift UP -> bay1 upper -> retract/lower ->
      4-wheel swerve steer 90° -> crab move 1.35m -> steer back ->
      bay2 lower -> lift UP -> bay2 upper -> stow
  - Verifies single-pass RGB+D accuracy against official MuJoCo Renderer
  - Renders 6 cameras @ 1280x720@30fps (3 robot-mounted/dynamic + 3 external)
  - Streams RGB via h264_nvenc and Depth (linear 0-10m gray) via libx264 ultrafast
  - Saves complete LeRobot v3.0 directory tree under outputs/poc/lerobot_v3_demo/
  - Generates 2x3 preview MP4 + filmstrip PNG + poc_metrics.json
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = Path(__file__).resolve().parent
_PROD_DIR = _SCRIPTS_DIR / "production"
for _p in (str(_PROD_DIR), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gl_backend
import platform_hw

gl_backend.configure_mujoco_gl_env()

import cv2
import mujoco
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from fast_rgbd_renderer import FastRGBDRenderer, FFmpegPipeWriter, depth_to_gray8
from wall_planner import WallPlanConfig, generate_full_wall_trajectory

ROOT = Path(__file__).resolve().parent.parent
ROBOT_XML = ROOT / "assets" / "robots" / "fengtan_p320_mjcf" / "fengtan_p320_sander.xml"
SCENE_XML = ROOT / "assets" / "scenes" / "interior_baked_mjcf" / "interior_baked_scene.xml"

POC_DIR = ROOT / "outputs" / "poc"
DATASET_DIR = POC_DIR / "lerobot_v3_demo"
PREVIEW_MP4 = POC_DIR / "lerobot_v3_demo_preview_6cam.mp4"
FILMSTRIP_PNG = POC_DIR / "poc_filmstrip_check.png"
DEPTH_SAMPLE_PNG = POC_DIR / "poc_depth_sample_720p.png"
METRICS_JSON = POC_DIR / "poc_metrics.json"

WIDTH = 1280
HEIGHT = 720
FPS = 30
DEPTH_RANGE_M = (0.0, 10.0)

CAM_NAMES = [
    "exo_wide",
    "exo_track",
    "exo_high",
    "chassis_front",
    "mast_side",
    "wrist",
]

STATE_NAMES = [
    "base_x", "base_y", "base_yaw",
    "steer_fl", "steer_fr", "steer_rl", "steer_rr",
    "lift_stage1", "lift_stage2",
    "arm_j1", "arm_j2", "arm_j3", "arm_j4", "arm_j5", "arm_j6",
    "sander_spin", "tool_active",
]


def build_combined_model() -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(ROBOT_XML))
    spec.visual.global_.offwidth = WIDTH
    spec.visual.global_.offheight = HEIGHT
    spec.visual.global_.fovy = 52.0
    spec.visual.headlight.ambient[:] = [0.34, 0.34, 0.36]
    spec.visual.headlight.diffuse[:] = [0.46, 0.45, 0.42]
    spec.visual.headlight.specular[:] = [0.22, 0.22, 0.22]
    spec.visual.quality.shadowsize = 2048
    spec.visual.map.znear = 0.002  # * extent(40) = 0.08m
    spec.visual.map.zfar = 3.5     # * extent(40) = 140m
    spec.stat.center[:] = [10.0, 8.0, 2.0]
    spec.stat.extent = 40.0

    spec.add_texture(
        name="sky_daylight",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.84, 0.87, 0.91],
        rgb2=[0.58, 0.63, 0.70],
        width=512,
        height=512,
    )

    scene_dir = SCENE_XML.parent
    sroot = ET.parse(SCENE_XML).getroot()
    for m_el in sroot.findall("./asset/mesh"):
        spec.add_mesh(name=m_el.attrib["name"], file=str((scene_dir / m_el.attrib["file"]).resolve()))
    for t_el in sroot.findall("./asset/texture"):
        spec.add_texture(
            name=t_el.attrib["name"],
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            file=str((scene_dir / t_el.attrib["file"]).resolve()),
        )
    for mat_el in sroot.findall("./asset/material"):
        mat = spec.add_material(name=mat_el.attrib["name"])
        if "texture" in mat_el.attrib:
            mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = mat_el.attrib["texture"]
        if "rgba" in mat_el.attrib:
            mat.rgba[:] = [float(x) for x in mat_el.attrib["rgba"].split()]
        if "emission" in mat_el.attrib:
            mat.emission = float(mat_el.attrib["emission"])
        if "specular" in mat_el.attrib:
            mat.specular = float(mat_el.attrib["specular"])
        if "shininess" in mat_el.attrib:
            mat.shininess = float(mat_el.attrib["shininess"])
        if "reflectance" in mat_el.attrib:
            mat.reflectance = float(mat_el.attrib["reflectance"])

    wb = spec.worldbody
    for g_el in sroot.findall("./worldbody/geom"):
        gtype = g_el.attrib["type"]
        if gtype == "plane":
            wb.add_geom(
                name=g_el.attrib["name"],
                type=mujoco.mjtGeom.mjGEOM_PLANE,
                pos=[float(x) for x in g_el.attrib["pos"].split()],
                size=[float(x) for x in g_el.attrib["size"].split()],
                group=int(g_el.attrib.get("group", 3)),
                contype=int(g_el.attrib.get("contype", 1)),
                conaffinity=int(g_el.attrib.get("conaffinity", 1)),
            )
        elif gtype == "mesh":
            wb.add_geom(
                name=g_el.attrib["name"],
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=g_el.attrib["mesh"],
                material=g_el.attrib["material"],
                group=int(g_el.attrib.get("group", 2)),
                contype=0,
                conaffinity=0,
            )

    wb.add_light(
        name="hall_key_light",
        pos=[1.0, 2.5, 5.5],
        dir=[0.42, 0.40, -0.81],
        diffuse=[0.78, 0.75, 0.70],
        specular=[0.30, 0.30, 0.30],
        castshadow=True,
    )
    wb.add_light(
        name="hall_fill_light",
        pos=[2.0, 12.0, 5.0],
        dir=[0.25, -0.45, -0.85],
        diffuse=[0.42, 0.44, 0.48],
        specular=[0.12, 0.12, 0.12],
        castshadow=False,
    )
    return spec.compile()


def _lookat_cam(eye: np.ndarray | list[float], target: np.ndarray | list[float]) -> mujoco.MjvCamera:
    e = np.asarray(eye, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    fwd = t - e
    dist = float(np.linalg.norm(fwd))
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = t
    cam.distance = max(dist, 0.05)
    cam.azimuth = math.degrees(math.atan2(fwd[1], fwd[0]))
    cam.elevation = math.degrees(math.atan2(fwd[2], math.hypot(fwd[0], fwd[1])))
    return cam


def _make_cameras_for_frame(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    base_x: float,
    base_y: float,
    lift_sum: float,
    tcp_pos: np.ndarray,
    wrist_bid: int,
    wall_x: float,
) -> dict[str, mujoco.MjvCamera]:
    """Compute 6 synchronized cameras (3 external + 3 robot-following)."""
    cams: dict[str, mujoco.MjvCamera] = {}

    # 1. Fixed hall-wide overview showing both bays
    cams["exo_wide"] = _lookat_cam([-1.40, 3.30, 2.35], [3.55, 6.95, 1.55])

    # 2. Smooth side tracking camera following chassis lateral crab move
    cams["exo_track"] = _lookat_cam([base_x - 0.55, base_y - 2.45, 1.95 + 0.35 * lift_sum], [base_x + 0.95, base_y + 0.05, 1.40 + 0.45 * lift_sum])

    # 3. High oblique overview looking down across the work zone
    cams["exo_high"] = _lookat_cam([-1.90, 10.70, 3.85], [3.60, 6.90, 1.40])

    # 4. Chassis-front ego view (positioned just ahead of the robot body facing the arm/wall)
    cams["chassis_front"] = _lookat_cam([base_x + 0.58, base_y + 0.48, 1.15 + 0.20 * lift_sum], [wall_x, base_y, 1.30 + 0.65 * lift_sum])

    # 5. Mast side-elevated view tracking the telescoping lift column & cobot arm
    cams["mast_side"] = _lookat_cam([base_x + 0.35, base_y - 1.35, 1.65 + 0.65 * lift_sum], [wall_x - 0.25, base_y, 1.35 + 0.72 * lift_sum])

    # 6. Dynamic hand-eye wrist camera offset behind/beside TCP looking at work spot
    if wrist_bid >= 0:
        wpos = data.xpos[wrist_bid]
        eye_w = wpos + np.array([-0.38, -0.32, 0.22], dtype=np.float64)
        # Keep wrist camera clearly inside work area (left of wall)
        eye_w[0] = min(eye_w[0], wall_x - 0.35)
        tgt_w = np.array([wall_x, tcp_pos[1], tcp_pos[2]], dtype=np.float64)
        cams["wrist"] = _lookat_cam(eye_w, tgt_w)
    else:
        cams["wrist"] = _lookat_cam(tcp_pos + np.array([-0.45, -0.30, 0.20]), np.array([wall_x, tcp_pos[1], tcp_pos[2]]))

    return cams


def _stats_for_array(arr: np.ndarray) -> dict[str, list[float]]:
    a = arr.astype(np.float64)
    return {
        "min": [round(float(x), 6) for x in a.min(axis=0)],
        "max": [round(float(x), 6) for x in a.max(axis=0)],
        "mean": [round(float(x), 6) for x in a.mean(axis=0)],
        "std": [round(float(x), 6) for x in a.std(axis=0)],
        "count": [int(a.shape[0])],
    }


def _build_lerobot_meta(
    dataset_dir: Path,
    state_arr: np.ndarray,
    action_arr: np.ndarray,
    tcp_arr: np.ndarray,
    num_frames: int,
    duration_sec: float,
    task_text: str,
) -> None:
    meta_dir = dataset_dir / "meta"
    ep_dir = meta_dir / "episodes" / "chunk-000"
    ep_dir.mkdir(parents=True, exist_ok=True)

    # tasks.parquet
    tasks_table = pa.table({
        "task_index": pa.array([0], type=pa.int64()),
        "task": pa.array([task_text], type=pa.string()),
    })
    pq.write_table(tasks_table, meta_dir / "tasks.parquet")

    # episodes/chunk-000/file-000.parquet
    ep_row: dict[str, Any] = {
        "episode_index": pa.array([0], type=pa.int64()),
        "tasks": pa.array([[task_text]], type=pa.list_(pa.string())),
        "length": pa.array([num_frames], type=pa.int64()),
        "data/chunk_index": pa.array([0], type=pa.int64()),
        "data/file_index": pa.array([0], type=pa.int64()),
        "dataset_from_index": pa.array([0], type=pa.int64()),
        "dataset_to_index": pa.array([num_frames], type=pa.int64()),
    }
    for cname in CAM_NAMES:
        for suffix in ("", "_depth"):
            key = f"observation.images.{cname}{suffix}"
            ep_row[f"videos/{key}/chunk_index"] = pa.array([0], type=pa.int64())
            ep_row[f"videos/{key}/file_index"] = pa.array([0], type=pa.int64())
            ep_row[f"videos/{key}/from_timestamp"] = pa.array([0.0], type=pa.float64())
            ep_row[f"videos/{key}/to_timestamp"] = pa.array([float(duration_sec)], type=pa.float64())
    pq.write_table(pa.table(ep_row), ep_dir / "file-000.parquet")

    # info.json
    features: dict[str, Any] = {
        "observation.state": {
            "dtype": "float32",
            "shape": [len(STATE_NAMES)],
            "names": STATE_NAMES,
        },
        "action": {
            "dtype": "float32",
            "shape": [len(STATE_NAMES)],
            "names": STATE_NAMES,
        },
        "observation.tcp_pose": {
            "dtype": "float32",
            "shape": [7],
            "names": ["x", "y", "z", "qw", "qx", "qy", "qz"],
        },
        "timestamp": {"dtype": "float32", "shape": [1], "names": None},
        "frame_index": {"dtype": "int64", "shape": [1], "names": None},
        "episode_index": {"dtype": "int64", "shape": [1], "names": None},
        "index": {"dtype": "int64", "shape": [1], "names": None},
        "task_index": {"dtype": "int64", "shape": [1], "names": None},
    }
    for cname in CAM_NAMES:
        features[f"observation.images.{cname}"] = {
            "dtype": "video",
            "shape": [HEIGHT, WIDTH, 3],
            "names": ["height", "width", "channels"],
            "info": {
                "video.fps": FPS,
                "video.height": HEIGHT,
                "video.width": WIDTH,
                "video.channels": 3,
                "video.codec": "h264",
                "video.pix_fmt": "yuv420p",
                "has_audio": False,
            },
        }
        features[f"observation.images.{cname}_depth"] = {
            "dtype": "video",
            "shape": [HEIGHT, WIDTH, 1],
            "names": ["height", "width", "channels"],
            "info": {
                "video.fps": FPS,
                "video.height": HEIGHT,
                "video.width": WIDTH,
                "video.channels": 1,
                "video.codec": "h264",
                "video.pix_fmt": "yuv420p",
                "has_audio": False,
                "depth_range_m": list(DEPTH_RANGE_M),
                "depth_encoding": "linear_uint8_0_10m",
            },
        }

    info = {
        "codebase_version": "v3.0",
        "robot_type": "fengtan_p320_sander",
        "fps": FPS,
        "total_episodes": 1,
        "total_frames": num_frames,
        "total_tasks": 1,
        "chunks_size": 1000,
        "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 200,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": features,
    }
    (meta_dir / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    # stats.json
    stats = {
        "observation.state": _stats_for_array(state_arr),
        "action": _stats_for_array(action_arr),
        "observation.tcp_pose": _stats_for_array(tcp_arr),
        "timestamp": _stats_for_array((np.arange(num_frames, dtype=np.float32) / FPS).reshape(-1, 1)),
    }
    (meta_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")


def _build_6cam_preview_mp4(dataset_dir: Path, out_mp4: Path) -> None:
    """Tile the 6 RGB camera MP4s into a single 2x3 synchronized preview MP4 (1920x720)."""
    inputs = []
    for cname in CAM_NAMES:
        p = dataset_dir / "videos" / f"observation.images.{cname}" / "chunk-000" / "file-000.mp4"
        inputs.extend(["-i", str(p)])

    # Scale each tile to 640x360 and label it cleanly, then xstack into 1920x720
    filter_parts = []
    for idx, cname in enumerate(CAM_NAMES):
        filter_parts.append(
            f"[{idx}:v]scale=640:360,drawtext=text='{cname}':x=12:y=10:fontsize=20:"
            f"fontcolor=white:box=1:boxcolor=black@0.55:boxborderw=4[v{idx}]"
        )
    filter_parts.append(
        "[v0][v1][v2][v3][v4][v5]xstack=inputs=6:layout=0_0|640_0|1280_0|0_360|640_360|1280_360[vout]"
    )
    filter_complex = ";".join(filter_parts)

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        *inputs,
        "-filter_complex", filter_complex,
        "-map", "[vout]",
        "-c:v", "libx264", "-preset", "fast", "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-r", str(FPS), "-fps_mode", "cfr",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, creationflags=platform_hw.subprocess_creationflags())
    if res.returncode != 0:
        # Fallback without drawtext if fontconfig missing
        fp2 = [f"[{i}:v]scale=640:360[v{i}]" for i in range(6)]
        fp2.append("[v0][v1][v2][v3][v4][v5]xstack=inputs=6:layout=0_0|640_0|1280_0|0_360|640_360|1280_360[vout]")
        cmd2 = [
            "ffmpeg", "-y", "-loglevel", "error",
            *inputs,
            "-filter_complex", ";".join(fp2),
            "-map", "[vout]",
            "-c:v", "libx264", "-preset", "fast", "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-r", str(FPS), "-fps_mode", "cfr",
            "-movflags", "+faststart",
            str(out_mp4),
        ]
        subprocess.run(cmd2, check=True, creationflags=platform_hw.subprocess_creationflags())


def _save_filmstrip(snapshots: list[tuple[str, dict[str, np.ndarray]]], out_png: Path) -> None:
    """Create a 4-row (phase) x 6-col (camera) filmstrip inspection sheet."""
    tw, th = 384, 216
    hdr_h, row_lbl_w = 30, 150
    rows = len(snapshots)
    cols = len(CAM_NAMES)
    canvas = Image.new("RGB", (row_lbl_w + cols * tw + (cols + 1) * 4, hdr_h + rows * (th + 4) + 4), (20, 22, 26))
    draw = ImageDraw.Draw(canvas)
    font = platform_hw.find_system_font(16)

    for c_idx, cname in enumerate(CAM_NAMES):
        x0 = row_lbl_w + 4 + c_idx * (tw + 4)
        draw.text((x0 + 8, 6), cname, fill=(235, 240, 245), font=font)

    for r_idx, (label, frames_dict) in enumerate(snapshots):
        y0 = hdr_h + 4 + r_idx * (th + 4)
        draw.text((8, y0 + th // 2 - 10), label, fill=(255, 220, 140), font=font)
        for c_idx, cname in enumerate(CAM_NAMES):
            x0 = row_lbl_w + 4 + c_idx * (tw + 4)
            im = Image.fromarray(frames_dict[cname]).resize((tw, th), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, y0))

    canvas.save(out_png)


def main() -> None:
    t_all_start = time.perf_counter()
    POC_DIR.mkdir(parents=True, exist_ok=True)
    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)
    (DATASET_DIR / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)

    print("[1/5] Building combined MuJoCo model (baked interior + Fengtan P320 sander) ...")
    model = build_combined_model()
    data = mujoco.MjData(model)

    print("[2/5] Planning 2-bay full-wall sanding trajectory (lift + 6-DOF IK + 4-wheel swerve crab) ...")
    t_plan0 = time.perf_counter()
    cfg = WallPlanConfig(fps=FPS, num_bays=2, passes_per_zone=3, bay_width=0.96, bay_step=1.25)
    plan = generate_full_wall_trajectory(model, cfg)
    t_plan = time.perf_counter() - t_plan0
    n_frames = plan["num_frames"]
    print(
        f"  Planned {n_frames} frames ({plan['duration_sec']:.2f}s @ {FPS}fps) in {t_plan:.2f}s | "
        f"IK pos err mean={plan['ik_pos_err_mean_mm']}mm max={plan['ik_pos_err_max_mm']}mm "
        f"rot mean={plan['ik_rot_err_mean_deg']}deg"
    )

    # Pick 4 representative snapshot frames for filmstrip
    phases = plan["phases"]
    def _mid_frame(target_phase: str) -> int:
        idxs = [i for i, p in enumerate(phases) if p == target_phase]
        return idxs[len(idxs) // 2] if idxs else 0

    snap_indices = {
        _mid_frame("bay1_lower"): "Bay1 Lower\n(sanding)",
        _mid_frame("bay1_upper"): "Bay1 Upper\n(mast lifted)",
        _mid_frame("reposition_crab_move"): "Crab Move\n(steer 90°)",
        _mid_frame("bay2_upper"): "Bay2 Upper\n(shifted +1.35m)",
    }

    print("[3/5] Initializing FastRGBDRenderer & verifying single-pass depth accuracy ...")
    renderer = FastRGBDRenderer(model, height=HEIGHT, width=WIDTH)
    opt = mujoco.MjvOption()
    opt.geomgroup[0] = 1
    opt.geomgroup[1] = 1
    opt.geomgroup[2] = 1
    opt.geomgroup[3] = 0

    wrist_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "arm_link6")
    qpos_arr = plan["qpos"]
    state_arr = plan["state"]
    tcp_arr = plan["tcp_pose"]

    # Verify accuracy on frame 0
    data.qpos[:] = qpos_arr[0]
    mujoco.mj_forward(model, data)
    cams0 = _make_cameras_for_frame(
        model, data,
        float(state_arr[0, 0]), float(state_arr[0, 1]),
        float(state_arr[0, 7] + state_arr[0, 8]),
        tcp_arr[0, :3], wrist_bid, cfg.wall_x,
    )
    depth_acc = renderer.verify_depth_accuracy(data, camera=cams0["exo_wide"], scene_option=opt)
    print(f"  Depth parity check: {depth_acc}")

    # Open 6 RGB (NVENC) + 6 Depth (libx264 ultrafast) pipes
    rgb_writers: dict[str, FFmpegPipeWriter] = {}
    depth_writers: dict[str, FFmpegPipeWriter] = {}
    for cname in CAM_NAMES:
        rgb_path = DATASET_DIR / "videos" / f"observation.images.{cname}" / "chunk-000" / "file-000.mp4"
        dep_path = DATASET_DIR / "videos" / f"observation.images.{cname}_depth" / "chunk-000" / "file-000.mp4"
        rgb_writers[cname] = FFmpegPipeWriter(rgb_path, WIDTH, HEIGHT, fps=FPS, is_depth=False, encoder="auto", crf_or_cq=23)
        depth_writers[cname] = FFmpegPipeWriter(dep_path, WIDTH, HEIGHT, fps=FPS, is_depth=True, encoder="libx264", crf_or_cq=18)

    print(f"[4/5] Rendering & encoding {n_frames} steps x 6 cams (RGB+D = {n_frames * 6} pairs) ...")
    print(f"  RGB encoder: {rgb_writers[CAM_NAMES[0]].encoder_name} | Depth encoder: {depth_writers[CAM_NAMES[0]].encoder_name}")
    snapshots: list[tuple[str, dict[str, np.ndarray]]] = []
    saved_depth_sample = False

    t_render0 = time.perf_counter()
    for fi in tqdm(range(n_frames), desc="Rendering POC", unit="step"):
        data.qpos[:] = qpos_arr[fi]
        mujoco.mj_forward(model, data)
        cams = _make_cameras_for_frame(
            model, data,
            float(state_arr[fi, 0]), float(state_arr[fi, 1]),
            float(state_arr[fi, 7] + state_arr[fi, 8]),
            tcp_arr[fi, :3], wrist_bid, cfg.wall_x,
        )
        snap_frames: dict[str, np.ndarray] | None = {} if fi in snap_indices else None
        for cname in CAM_NAMES:
            rgb, depth_m = renderer.render_rgbd(data, camera=cams[cname], scene_option=opt)
            rgb_writers[cname].write(rgb)
            depth_writers[cname].write(depth_to_gray8(depth_m, DEPTH_RANGE_M[0], DEPTH_RANGE_M[1]))
            if snap_frames is not None:
                snap_frames[cname] = rgb
            if not saved_depth_sample and fi == list(snap_indices.keys())[0] and cname == "exo_wide":
                d_norm = np.clip(depth_m / 10.0, 0.0, 1.0)
                d_col = cv2.cvtColor(cv2.applyColorMap(((1.0 - d_norm) * 255).astype(np.uint8), cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)
                Image.fromarray(d_col).save(DEPTH_SAMPLE_PNG)
                saved_depth_sample = True
        if snap_frames is not None:
            snapshots.append((snap_indices[fi], snap_frames))

    for cname in CAM_NAMES:
        rgb_writers[cname].close()
        depth_writers[cname].close()
    renderer.close()
    t_render = time.perf_counter() - t_render0

    # Write LeRobot v3.0 parquet & meta
    print("[5/5] Writing LeRobot v3.0 parquet, metadata, filmstrip & 2x3 preview MP4 ...")
    action_arr = np.vstack([state_arr[1:], state_arr[-1:]])
    timestamps = (np.arange(n_frames, dtype=np.float32) / FPS)
    indices = np.arange(n_frames, dtype=np.int64)

    table = pa.table({
        "observation.state": pa.FixedSizeListArray.from_arrays(pa.array(state_arr.ravel(), type=pa.float32()), len(STATE_NAMES)),
        "action": pa.FixedSizeListArray.from_arrays(pa.array(action_arr.ravel(), type=pa.float32()), len(STATE_NAMES)),
        "observation.tcp_pose": pa.FixedSizeListArray.from_arrays(pa.array(tcp_arr.ravel(), type=pa.float32()), 7),
        "timestamp": pa.array(timestamps, type=pa.float32()),
        "frame_index": pa.array(indices, type=pa.int64()),
        "episode_index": pa.array(np.zeros(n_frames, dtype=np.int64), type=pa.int64()),
        "index": pa.array(indices, type=pa.int64()),
        "task_index": pa.array(np.zeros(n_frames, dtype=np.int64), type=pa.int64()),
    })
    pq.write_table(table, DATASET_DIR / "data" / "chunk-000" / "file-000.parquet")

    task_text = "Sand two adjacent wall bays continuously (lower zone, lift up, upper zone, 4-wheel swerve crab reposition)"
    _build_lerobot_meta(DATASET_DIR, state_arr, action_arr, tcp_arr, n_frames, plan["duration_sec"], task_text)
    _save_filmstrip(snapshots, FILMSTRIP_PNG)
    _build_6cam_preview_mp4(DATASET_DIR, PREVIEW_MP4)

    total_bytes = sum(p.stat().st_size for p in DATASET_DIR.rglob("*") if p.is_file())
    total_video_sec = plan["duration_sec"] * len(CAM_NAMES)
    cam_pairs = n_frames * len(CAM_NAMES)
    pairs_per_sec = cam_pairs / t_render
    realtime_x = total_video_sec / t_render
    est_2000h_gb = (total_bytes / (1024 ** 3)) * (2000.0 * 3600.0 / total_video_sec)
    est_1gpu_h = 2000.0 / realtime_x

    metrics = {
        "episode_frames": n_frames,
        "episode_sim_sec": plan["duration_sec"],
        "total_rgb_video_sec_6cam": round(total_video_sec, 2),
        "resolution": f"{WIDTH}x{HEIGHT}",
        "fps": FPS,
        "ik_plan_sec": round(t_plan, 2),
        "ik_pos_err_mean_mm": plan["ik_pos_err_mean_mm"],
        "ik_pos_err_max_mm": plan["ik_pos_err_max_mm"],
        "ik_rot_err_mean_deg": plan["ik_rot_err_mean_deg"],
        "depth_parity_check": depth_acc,
        "render_and_encode_sec": round(t_render, 2),
        "rgbd_cam_pairs_per_sec": round(pairs_per_sec, 2),
        "end_to_end_realtime_x_rgb_video": round(realtime_x, 2),
        "rgb_encoder": rgb_writers[CAM_NAMES[0]].encoder_name,
        "depth_encoder": depth_writers[CAM_NAMES[0]].encoder_name,
        "dataset_size_mb": round(total_bytes / (1024 ** 2), 2),
        "preview_6cam_mb": round(PREVIEW_MP4.stat().st_size / (1024 ** 2), 2),
        "projected_2000h_total_gb_with_depth": round(est_2000h_gb, 1),
        "projected_2000h_1proc_hours": round(est_1gpu_h, 1),
        "projected_2000h_4pc_hours": round(est_1gpu_h / 4.0, 1),
        "total_wall_sec": round(time.perf_counter() - t_all_start, 2),
    }
    METRICS_JSON.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[DONE] Metrics:")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
