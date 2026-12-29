#!/usr/bin/env python3
"""720p @ 30fps x 6 cameras (RGB + Depth) visual & speed benchmark:
  A) MuJoCo 4.2.0 OpenGL offscreen renderer
  B) MuJoCo kinematics/physics + SAPIEN 3.0.3 Vulkan PBR renderer

Outputs (under outputs/poc/render_compare/):
  - sander_mujoco_720p.png
  - spray_mujoco_720p.png
  - sander_mujoco_depth_720p.png
  - sander_sapien_pbr_720p.png
  - spray_sapien_pbr_720p.png
  - sander_sapien_depth_720p.png
  - compare_mujoco_vs_sapien_720p.png
  - benchmark_results.json
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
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
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
MJCF_DIR = ROOT / "assets" / "robots" / "fengtan_p320_mjcf"
OUT_DIR = ROOT / "outputs" / "poc" / "render_compare"

WIDTH = 1280
HEIGHT = 720
NUM_STEPS = 30  # 30 steps x 6 cameras = 180 camera frames per test
TARGET_VIDEO_FPS = 30.0

# 6 representative cameras inside the room (work wall is at x=2.35): (name, eye, target, fovy_deg)
CAMERAS = [
    ("exo_front_left", [-2.2, 2.5, 2.1], [0.55, 0.0, 1.55], 50.0),
    ("exo_front_right", [-2.0, -2.3, 1.85], [0.55, 0.0, 1.65], 50.0),
    ("exo_high_overview", [-2.8, 2.8, 3.2], [0.60, 0.0, 1.45], 55.0),
    ("ego_chassis_front", [0.85, 0.0, 0.85], [2.35, 0.0, 1.65], 58.0),
    ("ego_mast_side", [0.55, 0.72, 2.25], [2.25, 0.0, 2.05], 55.0),
    ("ego_arm_closeup", [1.95, 1.45, 2.15], [1.15, 0.0, 1.95], 46.0),
]

# Preview hero camera (unobstructed front-side 3/4 view inside the room, matching both MuJoCo & SAPIEN)
HERO_EYE = [-1.85, -2.85, 2.10]
HERO_TARGET = [0.65, 0.0, 1.55]
HERO_FOVY = 46.0


def set_working_pose(model: mujoco.MjModel, data: mujoco.MjData, phase: float = 0.0) -> None:
    """Set robot to a realistic wall-working pose with telescoping mast + arm extended."""
    mujoco.mj_resetData(model, data)

    def _set_joint(name: str, val: float) -> None:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid >= 0:
            qadr = model.jnt_qposadr[jid]
            data.qpos[qadr] = val

    # Keep floating base resting cleanly on Z=0
    fb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint")
    if fb >= 0:
        qa = model.jnt_qposadr[fb]
        data.qpos[qa : qa + 3] = [0.0, 0.0, 0.0]
        data.qpos[qa + 3 : qa + 7] = [1.0, 0.0, 0.0, 0.0]

    lift1 = 0.55 + 0.12 * math.sin(phase)
    lift2 = 0.45 + 0.10 * math.sin(phase)
    _set_joint("lift_stage1_joint", lift1)
    _set_joint("lift_stage2_joint", lift2)

    # Couple accordion bellows evenly
    for s in (1, 2):
        lval = lift1 if s == 1 else lift2
        for p in (1, 2, 3, 4):
            _set_joint(f"bellows_s{s}_p{p}_joint", lval * (p / 4.0))

    # Extended 6-axis arm pose facing +X wall
    _set_joint("arm_joint1", 0.25 * math.sin(phase * 1.2))
    _set_joint("arm_joint2", -0.55 + 0.10 * math.cos(phase))
    _set_joint("arm_joint3", 1.15 - 0.12 * math.sin(phase))
    _set_joint("arm_joint4", -0.60)
    _set_joint("arm_joint5", 0.0)
    _set_joint("arm_joint6", 0.15 * math.sin(phase * 1.5))

    _set_joint("sander_spin_joint", phase * 10.0)
    _set_joint("spray_servo_joint", 0.35 if math.sin(phase) > 0 else 0.0)
    mujoco.mj_forward(model, data)


def _lookat_to_mj_cam(eye: list[float], target: list[float], fovy: float) -> mujoco.MjvCamera:
    """Place MuJoCo free camera strictly at `eye` looking at `target`.
    MuJoCo places camera at `lookat - distance * [cos(el)*cos(az), cos(el)*sin(az), sin(el)]`,
    so direction vector `to_target = target - eye` defines (az, el) directly.
    """
    eye_v = np.array(eye, dtype=np.float64)
    tgt_v = np.array(target, dtype=np.float64)
    fwd = tgt_v - eye_v
    dist = float(np.linalg.norm(fwd))
    azimuth = math.degrees(math.atan2(fwd[1], fwd[0]))
    horiz = math.hypot(fwd[0], fwd[1])
    elevation = math.degrees(math.atan2(fwd[2], horiz))
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = tgt_v
    cam.distance = dist
    cam.azimuth = azimuth
    cam.elevation = elevation
    return cam


def _depth_to_colormap(depth: np.ndarray, near: float = 0.5, far: float = 8.0) -> np.ndarray:
    d = np.clip((depth - near) / max(far - near, 1e-6), 0.0, 1.0)
    d_u8 = ((1.0 - d) * 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(d_u8, cv2.COLORMAP_TURBO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _load_mujoco_with_room(xml_name: str) -> tuple[mujoco.MjModel, dict[str, Path]]:
    """Build a MuJoCo MjSpec that includes the robot MJCF plus floor, wall, and studio lights."""
    xml_path = MJCF_DIR / xml_name
    spec = mujoco.MjSpec.from_file(str(xml_path))
    spec.visual.global_.offwidth = WIDTH
    spec.visual.global_.offheight = HEIGHT
    spec.visual.headlight.ambient[:] = [0.35, 0.36, 0.38]
    spec.visual.headlight.diffuse[:] = [0.45, 0.45, 0.43]
    spec.visual.headlight.specular[:] = [0.15, 0.15, 0.15]
    spec.visual.quality.shadowsize = 2048

    # Ensure ground + wall + soft fill lights
    wb = spec.worldbody
    wb.add_geom(
        name="env_floor",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.5, 0.0, -0.02],
        size=[6.0, 6.0, 0.02],
        rgba=[0.74, 0.74, 0.72, 1.0],
        group=2,
        contype=0,
        conaffinity=0,
    )
    wb.add_geom(
        name="env_work_wall",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[2.35, 0.0, 2.0],
        size=[0.06, 5.5, 2.0],
        rgba=[0.88, 0.87, 0.84, 1.0],
        group=2,
        contype=0,
        conaffinity=0,
    )
    wb.add_geom(
        name="env_side_wall",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, 4.5, 2.0],
        size=[5.5, 0.06, 2.0],
        rgba=[0.83, 0.84, 0.82, 1.0],
        group=2,
        contype=0,
        conaffinity=0,
    )
    wb.add_geom(
        name="env_side_wall_neg",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.0, -4.5, 2.0],
        size=[5.5, 0.06, 2.0],
        rgba=[0.82, 0.83, 0.81, 1.0],
        group=2,
        contype=0,
        conaffinity=0,
    )
    wb.add_geom(
        name="env_back_wall",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[-4.8, 0.0, 2.0],
        size=[0.06, 5.5, 2.0],
        rgba=[0.80, 0.81, 0.80, 1.0],
        group=2,
        contype=0,
        conaffinity=0,
    )
    wb.add_light(
        name="env_key_light",
        pos=[2.0, 3.0, 4.5],
        dir=[-0.3, -0.5, -0.8],
        diffuse=[0.85, 0.83, 0.80],
        specular=[0.35, 0.35, 0.35],
        castshadow=True,
    )
    wb.add_light(
        name="env_fill_light",
        pos=[-1.5, -2.5, 3.5],
        dir=[0.4, 0.5, -0.7],
        diffuse=[0.35, 0.38, 0.42],
        specular=[0.10, 0.10, 0.10],
        castshadow=False,
    )

    model = spec.compile()

    # Map mesh names -> absolute STL paths from XML
    tree = ET.parse(xml_path)
    root_el = tree.getroot()
    compiler = root_el.find("compiler")
    meshdir = compiler.attrib.get("meshdir", ".") if compiler is not None else "."
    mesh_files: dict[str, Path] = {}
    for m_el in root_el.findall("./asset/mesh"):
        mname = m_el.attrib.get("name")
        mfile = m_el.attrib.get("file")
        if mname and mfile:
            mesh_files[mname] = (MJCF_DIR / meshdir / mfile).resolve()
    return model, mesh_files


def _make_mj_scene_option() -> mujoco.MjvOption:
    opt = mujoco.MjvOption()
    opt.geomgroup[0] = 1
    opt.geomgroup[1] = 1
    opt.geomgroup[2] = 1
    opt.geomgroup[3] = 0  # hide collision boxes
    return opt


def benchmark_mujoco(xml_name: str, save_prefix: str) -> dict[str, Any]:
    print(f"[MuJoCo] Loading {xml_name} ...")
    model, _ = _load_mujoco_with_room(xml_name)
    data = mujoco.MjData(model)
    opt = _make_mj_scene_option()
    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)

    # Save hero RGB + Depth preview
    set_working_pose(model, data, phase=0.25)
    hero_cam = _lookat_to_mj_cam(HERO_EYE, HERO_TARGET, HERO_FOVY)
    renderer.disable_depth_rendering()
    renderer.update_scene(data, camera=hero_cam, scene_option=opt)
    hero_rgb = renderer.render()
    Image.fromarray(hero_rgb).save(OUT_DIR / f"{save_prefix}_mujoco_720p.png")

    renderer.enable_depth_rendering()
    renderer.update_scene(data, camera=hero_cam, scene_option=opt)
    hero_depth = renderer.render()
    renderer.disable_depth_rendering()
    Image.fromarray(_depth_to_colormap(hero_depth)).save(OUT_DIR / f"{save_prefix}_mujoco_depth_720p.png")

    mj_cams = [_lookat_to_mj_cam(e, t, f) for _, e, t, f in CAMERAS]

    # Warmup
    for c in mj_cams:
        renderer.update_scene(data, camera=c, scene_option=opt)
        _ = renderer.render()

    # Bench 1: RGB only (6 cameras x NUM_STEPS)
    t0 = time.perf_counter()
    for step in range(NUM_STEPS):
        set_working_pose(model, data, phase=step * 0.12)
        for c in mj_cams:
            renderer.update_scene(data, camera=c, scene_option=opt)
            _ = renderer.render()
    t_rgb = time.perf_counter() - t0
    cam_frames = NUM_STEPS * len(mj_cams)
    rgb_fps = cam_frames / t_rgb

    # Bench 2: RGB + Depth (6 cameras x NUM_STEPS)
    t0 = time.perf_counter()
    for step in range(NUM_STEPS):
        set_working_pose(model, data, phase=step * 0.12)
        for c in mj_cams:
            renderer.disable_depth_rendering()
            renderer.update_scene(data, camera=c, scene_option=opt)
            _ = renderer.render()
            renderer.enable_depth_rendering()
            renderer.update_scene(data, camera=c, scene_option=opt)
            _ = renderer.render()
    renderer.disable_depth_rendering()
    t_rgbd = time.perf_counter() - t0
    rgbd_fps = cam_frames / t_rgbd

    renderer.close()

    res = {
        "engine": "MuJoCo 4.2.0 OpenGL",
        "robot": save_prefix,
        "resolution": f"{WIDTH}x{HEIGHT}",
        "cameras": len(mj_cams),
        "steps": NUM_STEPS,
        "cam_frames": cam_frames,
        "rgb_seconds": round(t_rgb, 3),
        "rgb_cam_fps": round(rgb_fps, 2),
        "rgb_realtime_x_at_30fps": round(rgb_fps / TARGET_VIDEO_FPS, 2),
        "rgbd_seconds": round(t_rgbd, 3),
        "rgbd_cam_pairs_fps": round(rgbd_fps, 2),
        "rgbd_realtime_x_at_30fps": round(rgbd_fps / TARGET_VIDEO_FPS, 2),
    }
    print(f"  [MuJoCo] RGB: {rgb_fps:.1f} cam-fps ({rgb_fps/30:.2f}x video) | RGB+D: {rgbd_fps:.1f} pairs/s ({rgbd_fps/30:.2f}x video)")
    return res


def _lookat_to_sapien_pose(eye: list[float], target: list[float]) -> "sapien.Pose":
    """SAPIEN camera convention: +X forward, +Y left, +Z up."""
    import sapien

    eye_v = np.array(eye, dtype=np.float64)
    tgt_v = np.array(target, dtype=np.float64)
    forward = tgt_v - eye_v
    forward /= np.linalg.norm(forward)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    left = np.cross(world_up, forward)
    if np.linalg.norm(left) < 1e-6:
        left = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    left /= np.linalg.norm(left)
    up = np.cross(forward, left)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, 0] = forward
    mat[:3, 1] = left
    mat[:3, 2] = up
    mat[:3, 3] = eye_v
    return sapien.Pose(mat)


def _mat3_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to unit quaternion [w, x, y, z]."""
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, R.reshape(9))
    return q


def _mj_mat_to_sapien_pbr(model: mujoco.MjModel, geom_id: int) -> dict[str, Any]:
    """Map MuJoCo material rgba/specular/shininess/reflectance to SAPIEN PBR parameters."""
    mat_id = int(model.geom_matid[geom_id])
    if mat_id >= 0:
        rgba = np.array(model.mat_rgba[mat_id], dtype=np.float32)
        spec = float(model.mat_specular[mat_id])
        shin = float(model.mat_shininess[mat_id])
        refl = float(model.mat_reflectance[mat_id])
    else:
        rgba = np.array(model.geom_rgba[geom_id], dtype=np.float32)
        spec, shin, refl = 0.35, 0.35, 0.0

    # Roughness heuristic from Blinn-Phong shininess
    roughness = float(np.clip(1.0 - 0.85 * shin, 0.12, 0.95))
    # Metallic heuristic for bright reflective stainless/chrome/aluminum materials
    lum = float(0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2])
    metallic = 0.0
    if (refl > 0.08 and lum > 0.50) or (spec > 0.72 and shin > 0.65 and lum > 0.55):
        metallic = float(np.clip(0.55 + 0.40 * refl, 0.55, 0.95))
        roughness = float(np.clip(0.18 + 0.35 * (1.0 - shin), 0.14, 0.45))
    elif "teal" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, mat_id) or ""):
        metallic = 0.15
        roughness = 0.34
    elif "rubber" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, mat_id) or "") or "tire" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, mat_id) or ""):
        metallic = 0.0
        roughness = 0.85
    elif "glass" in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MATERIAL, mat_id) or ""):
        metallic = 0.1
        roughness = 0.08

    return {
        "base_color": [float(c) for c in rgba],
        "metallic": metallic,
        "roughness": roughness,
        "specular": float(np.clip(spec, 0.1, 0.9)),
    }


def _make_concrete_texture(size: int = 512) -> np.ndarray:
    rng = np.random.default_rng(42)
    base = np.full((size, size, 3), [182, 182, 178], dtype=np.float32)
    noise = rng.normal(0, 8.0, (size, size, 1)).astype(np.float32)
    # Soft tile grid lines
    img = np.clip(base + noise, 0, 255).astype(np.uint8)
    for k in range(0, size, size // 4):
        cv2.line(img, (k, 0), (k, size), (155, 155, 152), 2)
        cv2.line(img, (0, k), (size, k), (155, 155, 152), 2)
    return img


def _make_wall_texture(size: int = 512) -> np.ndarray:
    rng = np.random.default_rng(7)
    base = np.full((size, size, 3), [228, 224, 215], dtype=np.float32)
    noise = rng.normal(0, 4.5, (size, size, 1)).astype(np.float32)
    img = np.clip(base + noise, 0, 255).astype(np.uint8)
    # Subtle painted panel patch on lower half for realism
    cv2.rectangle(img, (80, 120), (430, 460), (236, 235, 232), -1)
    cv2.rectangle(img, (80, 120), (430, 460), (210, 206, 198), 2)
    return img


def benchmark_sapien(xml_name: str, save_prefix: str) -> dict[str, Any]:
    import shutil
    try:
        import sapien
        from sapien.render import RenderTexture2D
    except ImportError as exc:
        raise ImportError(
            "Optional dependency 'sapien' is not installed. "
            'Install it with: pip install -e ".[sapien]" or uv sync --extra sapien'
        ) from exc

    # Work around SAPIEN Windows C++ std::filesystem Unicode path limitation
    ascii_stage = Path(tempfile.gettempdir()) / "wall_delivery_sapien_stage"
    ascii_stage.mkdir(parents=True, exist_ok=True)
    shader_root_dst = ascii_stage / "vulkan_shader"
    shader_dst = shader_root_dst / "default"
    if not (shader_root_dst / "common").exists():
        shader_src = Path(sapien.__file__).parent / "vulkan_shader"
        shutil.copytree(shader_src, shader_root_dst, dirs_exist_ok=True)
    sapien.render.set_camera_shader_dir(str(shader_dst))
    sapien.render.set_viewer_shader_dir(str(shader_dst))

    print(f"[SAPIEN] Loading {xml_name} ...")
    model, mesh_files = _load_mujoco_with_room(xml_name)
    data = mujoco.MjData(model)
    set_working_pose(model, data, phase=0.25)

    scene = sapien.Scene()
    scene.set_timestep(1.0 / 30.0)

    # Lighting tuned for clean industrial PBR look
    scene.set_ambient_light([0.36, 0.37, 0.40])
    scene.add_directional_light(
        direction=[-0.45, -0.55, -0.70],
        color=[2.2, 2.15, 2.05],
        shadow=True,
        shadow_scale=6.0,
        shadow_map_size=2048,
    )
    scene.add_point_light(position=[-1.5, -2.5, 3.6], color=[12.0, 13.0, 15.0], shadow=False)
    scene.add_point_light(position=[1.8, 3.2, 4.2], color=[10.0, 9.8, 9.2], shadow=False)

    # Floor & walls with procedural textures (stage in temp dir to avoid SAPIEN Windows Unicode path bug)
    floor_tex_path = ascii_stage / "_tmp_floor_tex.png"
    wall_tex_path = ascii_stage / "_tmp_wall_tex.png"
    Image.fromarray(_make_concrete_texture(512)).save(floor_tex_path)
    Image.fromarray(_make_wall_texture(512)).save(wall_tex_path)

    floor_mat = sapien.render.RenderMaterial()
    floor_mat.base_color_texture = RenderTexture2D(str(floor_tex_path), srgb=True)
    floor_mat.roughness = 0.78
    floor_mat.metallic = 0.0
    fb = scene.create_actor_builder()
    fb.add_box_visual(half_size=[6.0, 6.0, 0.02], material=floor_mat)
    floor_actor = fb.build_kinematic(name="env_floor")
    floor_actor.set_pose(sapien.Pose([0.5, 0.0, -0.02]))

    wall_mat = sapien.render.RenderMaterial()
    wall_mat.base_color_texture = RenderTexture2D(str(wall_tex_path), srgb=True)
    wall_mat.roughness = 0.88
    wall_mat.metallic = 0.0
    wb = scene.create_actor_builder()
    wb.add_box_visual(half_size=[0.06, 5.5, 2.0], material=wall_mat)
    wall_actor = wb.build_kinematic(name="env_work_wall")
    wall_actor.set_pose(sapien.Pose([2.35, 0.0, 2.0]))

    sw_mat = sapien.render.RenderMaterial()
    sw_mat.base_color = [0.83, 0.84, 0.82, 1.0]
    sw_mat.roughness = 0.90
    swb = scene.create_actor_builder()
    swb.add_box_visual(half_size=[5.5, 0.06, 2.0], material=sw_mat)
    sw_actor = swb.build_kinematic(name="env_side_wall")
    sw_actor.set_pose(sapien.Pose([0.0, 4.5, 2.0]))

    swb2 = scene.create_actor_builder()
    swb2.add_box_visual(half_size=[5.5, 0.06, 2.0], material=sw_mat)
    sw_actor2 = swb2.build_kinematic(name="env_side_wall_neg")
    sw_actor2.set_pose(sapien.Pose([0.0, -4.5, 2.0]))

    bwb = scene.create_actor_builder()
    bwb.add_box_visual(half_size=[0.06, 5.5, 2.0], material=sw_mat)
    bw_actor = bwb.build_kinematic(name="env_back_wall")
    bw_actor.set_pose(sapien.Pose([-4.8, 0.0, 2.0]))

    # Mirror every visual mesh geom from MuJoCo into SAPIEN as kinematic actors
    import shutil
    geom_actors: list[tuple[int, Any]] = []
    for gid in range(model.ngeom):
        if model.geom_group[gid] == 3:
            continue
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}"
        if gname.startswith("env_"):
            continue
        if model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh_id = int(model.geom_dataid[gid])
        mesh_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mesh_id)
        stl_path = mesh_files.get(mesh_name)
        if stl_path is None or not stl_path.exists():
            continue

        # Copy STL to pure-ASCII path if needed
        staged_stl = ascii_stage / f"{stl_path.parent.name}__{stl_path.name}"
        if not staged_stl.exists() or staged_stl.stat().st_size != stl_path.stat().st_size:
            shutil.copy2(stl_path, staged_stl)

        pbr = _mj_mat_to_sapien_pbr(model, gid)
        rmat = sapien.render.RenderMaterial()
        rmat.base_color = pbr["base_color"]
        rmat.metallic = pbr["metallic"]
        rmat.roughness = pbr["roughness"]
        rmat.specular = pbr["specular"]

        # Compensate MuJoCo's automatic STL centering/rotation (mesh_pos, mesh_quat)
        mpos = np.array(model.mesh_pos[mesh_id], dtype=np.float64)
        mquat = np.array(model.mesh_quat[mesh_id], dtype=np.float64)  # wxyz
        mrot = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(mrot, mquat)
        mrot = mrot.reshape(3, 3)
        q_inv = np.array([mquat[0], -mquat[1], -mquat[2], -mquat[3]], dtype=np.float64)
        p_inv = -(mrot.T @ mpos)

        builder = scene.create_actor_builder()
        builder.add_visual_from_file(
            filename=str(staged_stl),
            pose=sapien.Pose(p=p_inv, q=q_inv),
            material=rmat,
        )
        actor = builder.build_kinematic(name=gname)
        geom_actors.append((gid, actor))

    def _sync_poses() -> None:
        for gid, actor in geom_actors:
            p = data.geom_xpos[gid]
            q = _mat3_to_quat_wxyz(data.geom_xmat[gid])
            actor.set_pose(sapien.Pose(p=p, q=q))

    _sync_poses()

    # Hero camera preview
    hero_cam = scene.add_camera(name="hero", width=WIDTH, height=HEIGHT, fovy=math.radians(HERO_FOVY), near=0.05, far=50.0)
    hero_cam.set_entity_pose(_lookat_to_sapien_pose(HERO_EYE, HERO_TARGET))
    scene.update_render()
    hero_cam.take_picture()
    hero_rgba = hero_cam.get_picture("Color")
    hero_rgb = (np.clip(hero_rgba[:, :, :3], 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(hero_rgb).save(OUT_DIR / f"{save_prefix}_sapien_pbr_720p.png")

    pos_img = hero_cam.get_picture("Position")  # [x, y, z, w] in OpenGL camera space (-z is forward depth)
    hero_depth = -pos_img[:, :, 2]
    hero_depth = np.where(hero_depth > 0.01, hero_depth, 8.0)
    Image.fromarray(_depth_to_colormap(hero_depth)).save(OUT_DIR / f"{save_prefix}_sapien_depth_720p.png")

    # Mount 6 benchmark cameras
    sap_cams = []
    for cname, eye, tgt, fovy in CAMERAS:
        cam = scene.add_camera(name=cname, width=WIDTH, height=HEIGHT, fovy=math.radians(fovy), near=0.05, far=50.0)
        cam.set_entity_pose(_lookat_to_sapien_pose(eye, tgt))
        sap_cams.append(cam)

    # Warmup
    scene.update_render()
    for c in sap_cams:
        c.take_picture()
        _ = c.get_picture("Color")

    # Bench 1: RGB only (6 cameras x NUM_STEPS)
    t0 = time.perf_counter()
    for step in range(NUM_STEPS):
        set_working_pose(model, data, phase=step * 0.12)
        _sync_poses()
        scene.update_render()
        for c in sap_cams:
            c.take_picture()
        for c in sap_cams:
            rgba = c.get_picture("Color")
            _ = (np.clip(rgba[:, :, :3], 0.0, 1.0) * 255.0).astype(np.uint8)
    t_rgb = time.perf_counter() - t0
    cam_frames = NUM_STEPS * len(sap_cams)
    rgb_fps = cam_frames / t_rgb

    # Bench 2: RGB + Depth (6 cameras x NUM_STEPS)
    t0 = time.perf_counter()
    for step in range(NUM_STEPS):
        set_working_pose(model, data, phase=step * 0.12)
        _sync_poses()
        scene.update_render()
        for c in sap_cams:
            c.take_picture()
        for c in sap_cams:
            rgba = c.get_picture("Color")
            _ = (np.clip(rgba[:, :, :3], 0.0, 1.0) * 255.0).astype(np.uint8)
            pos = c.get_picture("Position")
            _ = -pos[:, :, 2]
    t_rgbd = time.perf_counter() - t0
    rgbd_fps = cam_frames / t_rgbd

    res = {
        "engine": "SAPIEN 3.0.3 Vulkan PBR",
        "robot": save_prefix,
        "resolution": f"{WIDTH}x{HEIGHT}",
        "cameras": len(sap_cams),
        "steps": NUM_STEPS,
        "cam_frames": cam_frames,
        "mirrored_mesh_actors": len(geom_actors),
        "rgb_seconds": round(t_rgb, 3),
        "rgb_cam_fps": round(rgb_fps, 2),
        "rgb_realtime_x_at_30fps": round(rgb_fps / TARGET_VIDEO_FPS, 2),
        "rgbd_seconds": round(t_rgbd, 3),
        "rgbd_cam_pairs_fps": round(rgbd_fps, 2),
        "rgbd_realtime_x_at_30fps": round(rgbd_fps / TARGET_VIDEO_FPS, 2),
    }
    print(f"  [SAPIEN] RGB: {rgb_fps:.1f} cam-fps ({rgb_fps/30:.2f}x video) | RGB+D: {rgbd_fps:.1f} pairs/s ({rgbd_fps/30:.2f}x video)")
    return res


def _build_compare_sheet() -> None:
    tiles = [
        ("Sander - MuJoCo 4.2 OpenGL (720p)", OUT_DIR / "sander_mujoco_720p.png"),
        ("Sander - SAPIEN 3 Vulkan PBR (720p)", OUT_DIR / "sander_sapien_pbr_720p.png"),
        ("Spray - MuJoCo 4.2 OpenGL (720p)", OUT_DIR / "spray_mujoco_720p.png"),
        ("Spray - SAPIEN 3 Vulkan PBR (720p)", OUT_DIR / "spray_sapien_pbr_720p.png"),
    ]
    missing = [str(p.name) for _, p in tiles if not p.exists()]
    if missing:
        print(f"[skip] Skipping side-by-side compare sheet; missing renders: {', '.join(missing)}")
        return
    tw, th = 960, 540
    header_h = 36
    canvas = Image.new("RGB", (tw * 2 + 12, (th + header_h) * 2 + 12), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    font = platform_hw.find_system_font(20)

    for idx, (label, path) in enumerate(tiles):
        r, c = divmod(idx, 2)
        x0 = 4 + c * (tw + 4)
        y0 = 4 + r * (th + header_h + 4)
        draw.text((x0 + 10, y0 + 7), label, fill=(240, 240, 245), font=font)
        im = Image.open(path).convert("RGB").resize((tw, th), Image.Resampling.LANCZOS)
        canvas.paste(im, (x0, y0 + header_h))

    out_path = OUT_DIR / "compare_mujoco_vs_sapien_720p.png"
    canvas.save(out_path)
    print(f"[done] Saved comparison sheet: {out_path}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    sapien_warned = False
    for xml_name, prefix in [("fengtan_p320_sander.xml", "sander"), ("fengtan_p320_spray.xml", "spray")]:
        results.append(benchmark_mujoco(xml_name, prefix))
        try:
            results.append(benchmark_sapien(xml_name, prefix))
        except ImportError as exc:
            if not sapien_warned:
                print(f"[skip] {exc}")
                sapien_warned = True

    _build_compare_sheet()
    (OUT_DIR / "benchmark_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[done] Saved benchmark_results.json")


if __name__ == "__main__":
    main()
