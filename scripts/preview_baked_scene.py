#!/usr/bin/env python3
"""Render Fengtan P320 sander & spray robots inside the real baked interior scene
(assets/scenes/interior_baked_mjcf/interior_baked_scene.xml) and benchmark 6-camera 720p30 speed.
"""

from __future__ import annotations

import json
import math
import sys
import time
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
ROBOT_DIR = ROOT / "assets" / "robots" / "fengtan_p320_mjcf"
SCENE_XML = ROOT / "assets" / "scenes" / "interior_baked_mjcf" / "interior_baked_scene.xml"
OUT_DIR = ROOT / "outputs" / "poc" / "baked_scene_preview"

WIDTH = 1280
HEIGHT = 720
NUM_STEPS = 30
TARGET_VIDEO_FPS = 30.0


def _yaw_to_quat_wxyz(yaw: float) -> list[float]:
    return [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]


def set_robot_pose(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    base_xy: tuple[float, float],
    yaw: float,
    phase: float = 0.0,
) -> None:
    mujoco.mj_resetData(model, data)

    def _set_joint(name: str, val: float) -> None:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid >= 0:
            data.qpos[model.jnt_qposadr[jid]] = val

    fb = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "floating_base_joint")
    if fb >= 0:
        qa = model.jnt_qposadr[fb]
        data.qpos[qa : qa + 3] = [base_xy[0], base_xy[1], 0.0]
        data.qpos[qa + 3 : qa + 7] = _yaw_to_quat_wxyz(yaw)

    lift1 = 0.52 + 0.14 * math.sin(phase)
    lift2 = 0.42 + 0.10 * math.sin(phase)
    _set_joint("lift_stage1_joint", lift1)
    _set_joint("lift_stage2_joint", lift2)
    for s in (1, 2):
        lval = lift1 if s == 1 else lift2
        for p in (1, 2, 3, 4):
            _set_joint(f"bellows_s{s}_p{p}_joint", lval * (p / 4.0))

    _set_joint("arm_joint1", 0.25 * math.sin(phase * 1.1))
    _set_joint("arm_joint2", -0.58 + 0.08 * math.cos(phase))
    _set_joint("arm_joint3", 1.18 - 0.10 * math.sin(phase))
    _set_joint("arm_joint4", -0.60)
    _set_joint("arm_joint5", 0.0)
    _set_joint("arm_joint6", 0.12 * math.sin(phase * 1.4))
    _set_joint("sander_spin_joint", phase * 10.0)
    _set_joint("spray_servo_joint", 0.35 if math.sin(phase) > 0 else 0.0)
    mujoco.mj_forward(model, data)


def _lookat_to_mj_cam(eye: list[float], target: list[float]) -> mujoco.MjvCamera:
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


def _depth_to_colormap(depth: np.ndarray, near: float = 0.5, far: float = 12.0) -> np.ndarray:
    d = np.clip((depth - near) / max(far - near, 1e-6), 0.0, 1.0)
    d_u8 = ((1.0 - d) * 255.0).astype(np.uint8)
    bgr = cv2.applyColorMap(d_u8, cv2.COLORMAP_TURBO)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def build_combined_model(robot_xml_name: str) -> mujoco.MjModel:
    """Attach the baked interior scene XML into the robot MjSpec via absolute asset paths."""
    robot_path = ROBOT_DIR / robot_xml_name
    spec = mujoco.MjSpec.from_file(str(robot_path))
    spec.visual.global_.offwidth = WIDTH
    spec.visual.global_.offheight = HEIGHT
    spec.visual.global_.fovy = 50.0
    spec.visual.headlight.ambient[:] = [0.34, 0.34, 0.36]
    spec.visual.headlight.diffuse[:] = [0.46, 0.45, 0.42]
    spec.visual.headlight.specular[:] = [0.22, 0.22, 0.22]
    spec.visual.quality.shadowsize = 2048
    spec.visual.map.znear = 0.02
    spec.visual.map.zfar = 160.0
    spec.stat.center[:] = [10.0, 8.0, 2.0]
    spec.stat.extent = 40.0

    # Add bright architectural skybox so open cutaway ceiling looks clean instead of pure black
    spec.add_texture(
        name="sky_daylight",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.84, 0.87, 0.91],
        rgb2=[0.58, 0.63, 0.70],
        width=512,
        height=512,
    )

    # Parse scene XML and add its assets & geoms into the robot spec with absolute paths
    import xml.etree.ElementTree as ET

    scene_dir = SCENE_XML.parent
    stree = ET.parse(SCENE_XML)
    sroot = stree.getroot()

    for m_el in sroot.findall("./asset/mesh"):
        mname = m_el.attrib["name"]
        mfile = str((scene_dir / m_el.attrib["file"]).resolve())
        spec.add_mesh(name=mname, file=mfile)

    for t_el in sroot.findall("./asset/texture"):
        tname = t_el.attrib["name"]
        tfile = str((scene_dir / t_el.attrib["file"]).resolve())
        spec.add_texture(name=tname, type=mujoco.mjtTexture.mjTEXTURE_2D, file=tfile)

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
        gname = g_el.attrib["name"]
        gtype = g_el.attrib["type"]
        if gtype == "plane":
            pos = [float(x) for x in g_el.attrib["pos"].split()]
            size = [float(x) for x in g_el.attrib["size"].split()]
            wb.add_geom(
                name=gname,
                type=mujoco.mjtGeom.mjGEOM_PLANE,
                pos=pos,
                size=size,
                group=int(g_el.attrib.get("group", 3)),
                contype=int(g_el.attrib.get("contype", 1)),
                conaffinity=int(g_el.attrib.get("conaffinity", 1)),
            )
        elif gtype == "mesh":
            wb.add_geom(
                name=gname,
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=g_el.attrib["mesh"],
                material=g_el.attrib["material"],
                group=int(g_el.attrib.get("group", 2)),
                contype=int(g_el.attrib.get("contype", 0)),
                conaffinity=int(g_el.attrib.get("conaffinity", 0)),
            )

    # Soft studio key + fill lights so the robot itself looks grounded and crisp
    wb.add_light(
        name="hall_key_light",
        pos=[2.0, 2.0, 5.5],
        dir=[0.35, 0.45, -0.82],
        diffuse=[0.78, 0.75, 0.70],
        specular=[0.30, 0.30, 0.30],
        castshadow=True,
    )
    wb.add_light(
        name="hall_fill_light",
        pos=[28.0, 12.0, 5.0],
        dir=[-0.4, -0.3, -0.85],
        diffuse=[0.42, 0.44, 0.48],
        specular=[0.12, 0.12, 0.12],
        castshadow=False,
    )

    return spec.compile()


def _scene_opt() -> mujoco.MjvOption:
    opt = mujoco.MjvOption()
    opt.geomgroup[0] = 1
    opt.geomgroup[1] = 1
    opt.geomgroup[2] = 1
    opt.geomgroup[3] = 0
    return opt


def _render_view(renderer: mujoco.Renderer, data: mujoco.MjData, opt: mujoco.MjvOption, eye: list[float], target: list[float], out_path: Path, depth_out: Path | None = None) -> None:
    cam = _lookat_to_mj_cam(eye, target)
    renderer.disable_depth_rendering()
    renderer.update_scene(data, camera=cam, scene_option=opt)
    rgb = renderer.render()
    Image.fromarray(rgb).save(out_path)
    if depth_out is not None:
        renderer.enable_depth_rendering()
        renderer.update_scene(data, camera=cam, scene_option=opt)
        depth = renderer.render()
        renderer.disable_depth_rendering()
        Image.fromarray(_depth_to_colormap(depth)).save(depth_out)


def _make_showcase(tiles: list[tuple[str, Path]], out_path: Path) -> None:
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
    canvas.save(out_path)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    opt = _scene_opt()

    # Station 1: Sander facing hognbei001 west wall (X=4.58, Y in [5.5, 10.5], normal -X)
    print("[1/2] Building Sander + full baked interior scene ...")
    m_sander = build_combined_model("fengtan_p320_sander.xml")
    d_sander = mujoco.MjData(m_sander)
    r_sander = mujoco.Renderer(m_sander, height=HEIGHT, width=WIDTH)

    st1_xy = (2.75, 7.60)
    st1_yaw = 0.0  # facing +X toward X=4.58 wall
    set_robot_pose(m_sander, d_sander, st1_xy, st1_yaw, phase=0.25)

    _render_view(
        r_sander, d_sander, opt,
        eye=[-0.85, 3.80, 2.25], target=[3.60, 7.60, 1.65],
        out_path=OUT_DIR / "station1_sander_wide_720p.png",
        depth_out=OUT_DIR / "station1_sander_depth_720p.png",
    )
    _render_view(
        r_sander, d_sander, opt,
        eye=[2.20, 5.45, 2.15], target=[3.85, 7.60, 1.85],
        out_path=OUT_DIR / "station1_sander_closeup_720p.png",
    )
    _render_view(
        r_sander, d_sander, opt,
        eye=[3.45, 5.85, 2.05], target=[4.05, 7.60, 1.85],
        out_path=OUT_DIR / "station1_sander_ego_front_720p.png",
    )

    # Benchmark 6 cameras in FULL baked interior scene
    cams_6 = [
        _lookat_to_mj_cam([-0.85, 3.80, 2.25], [3.60, 7.60, 1.65]),
        _lookat_to_mj_cam([0.20, 11.40, 2.15], [3.60, 7.60, 1.65]),
        _lookat_to_mj_cam([-1.60, 5.20, 3.55], [3.60, 7.60, 1.50]),
        _lookat_to_mj_cam([3.45, 5.85, 2.05], [4.05, 7.60, 1.85]),
        _lookat_to_mj_cam([3.15, 8.20, 2.25], [4.58, 7.60, 2.00]),
        _lookat_to_mj_cam([2.20, 5.45, 2.15], [3.85, 7.60, 1.85]),
    ]
    for c in cams_6:
        r_sander.update_scene(d_sander, camera=c, scene_option=opt)
        _ = r_sander.render()

    t0 = time.perf_counter()
    for step in range(NUM_STEPS):
        set_robot_pose(m_sander, d_sander, st1_xy, st1_yaw, phase=step * 0.12)
        for c in cams_6:
            r_sander.update_scene(d_sander, camera=c, scene_option=opt)
            _ = r_sander.render()
    t_rgb = time.perf_counter() - t0
    cam_frames = NUM_STEPS * len(cams_6)
    rgb_fps = cam_frames / t_rgb

    t0 = time.perf_counter()
    for step in range(NUM_STEPS):
        set_robot_pose(m_sander, d_sander, st1_xy, st1_yaw, phase=step * 0.12)
        for c in cams_6:
            r_sander.disable_depth_rendering()
            r_sander.update_scene(d_sander, camera=c, scene_option=opt)
            _ = r_sander.render()
            r_sander.enable_depth_rendering()
            r_sander.update_scene(d_sander, camera=c, scene_option=opt)
            _ = r_sander.render()
    r_sander.disable_depth_rendering()
    t_rgbd = time.perf_counter() - t0
    rgbd_fps = cam_frames / t_rgbd
    r_sander.close()

    # Station 2: Spray in wide-open hall facing hognbei001 north wall (Y=13.13, normal +Y)
    print("[2/2] Building Spray + full baked interior scene ...")
    m_spray = build_combined_model("fengtan_p320_spray.xml")
    d_spray = mujoco.MjData(m_spray)
    r_spray = mujoco.Renderer(m_spray, height=HEIGHT, width=WIDTH)

    st2_xy = (16.50, 14.95)
    st2_yaw = -math.pi / 2.0  # facing -Y toward Y=13.13 wall
    set_robot_pose(m_spray, d_spray, st2_xy, st2_yaw, phase=0.25)
    _render_view(
        r_spray, d_spray, opt,
        eye=[12.20, 18.80, 2.30], target=[16.50, 13.80, 1.65],
        out_path=OUT_DIR / "station2_spray_wide_720p.png",
    )
    r_spray.close()

    _make_showcase(
        [
            ("Station 1 - Sander Wide (Baked Interior 720p)", OUT_DIR / "station1_sander_wide_720p.png"),
            ("Station 1 - Sander Close-up (Baked Interior 720p)", OUT_DIR / "station1_sander_closeup_720p.png"),
            ("Station 1 - Arm & Wall View (720p)", OUT_DIR / "station1_sander_ego_front_720p.png"),
            ("Station 2 - Spray Wide (Baked Interior 720p)", OUT_DIR / "station2_spray_wide_720p.png"),
        ],
        OUT_DIR / "baked_scene_showcase_720p.png",
    )

    bench = {
        "scene": "interior_baked_scene.xml (12 meshes, 31,854 tris, 8x 2K CompleteMap)",
        "robot": "fengtan_p320_sander.xml (90 visual meshes)",
        "resolution": f"{WIDTH}x{HEIGHT}",
        "cameras": len(cams_6),
        "steps": NUM_STEPS,
        "cam_frames": cam_frames,
        "rgb_seconds": round(t_rgb, 3),
        "rgb_cam_fps": round(rgb_fps, 2),
        "rgb_realtime_x_at_30fps": round(rgb_fps / TARGET_VIDEO_FPS, 2),
        "rgbd_seconds": round(t_rgbd, 3),
        "rgbd_cam_pairs_fps": round(rgbd_fps, 2),
        "rgbd_realtime_x_at_30fps": round(rgbd_fps / TARGET_VIDEO_FPS, 2),
    }
    (OUT_DIR / "baked_benchmark.json").write_text(json.dumps(bench, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[baked bench] RGB: {rgb_fps:.1f} cam-fps ({rgb_fps/30:.2f}x video) | RGB+D: {rgbd_fps:.1f} pairs/s ({rgbd_fps/30:.2f}x video)")
    print(f"[done] Saved showcase: {OUT_DIR / 'baked_scene_showcase_720p.png'}")


if __name__ == "__main__":
    main()
