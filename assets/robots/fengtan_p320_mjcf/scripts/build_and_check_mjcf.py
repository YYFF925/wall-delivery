#!/usr/bin/env python3
"""Generate Fengtan 6m Spray & Sander MJCF files from mesh manifests and run MuJoCo validation.

Outputs (under TestData/FengtanAssets/):
  - 01_robot_model/includes/fengtan_p320_spray_body.xml
  - 01_robot_model/includes/fengtan_p320_sander_body.xml
  - 01_robot_model/includes/fengtan_station_body.xml
  - 01_robot_model/fengtan_p320_spray.xml
  - 01_robot_model/fengtan_p320_sander.xml
  - 02_scenes/fengtan_spray_scene.xml
  - 02_scenes/fengtan_sander_scene.xml
"""

from __future__ import annotations

import json
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import mujoco
import numpy as np

ASSET_ROOT = Path(__file__).resolve().parents[2]
ROBOT_DIR = ASSET_ROOT / "01_robot_model"
INCLUDE_DIR = ROBOT_DIR / "includes"
MESH_DIR = ROBOT_DIR / "meshes"
SCENE_DIR = ASSET_ROOT / "02_scenes"

CHASSIS_MANIFEST_PATH = MESH_DIR / "chassis_manifest.json"
ARM_MANIFEST_PATH = MESH_DIR / "arm_manifest.json"
MATERIALS_XML_PATH = INCLUDE_DIR / "fengtan_materials.xml"

TARGET_ROBOT_MASS_KG = 865.0
SWERVE_ORDER = ("fl", "fr", "rl", "rr")

# Indoor 6m construction site geometry
WALL_FACE_X = 1.55
WALL_HALF_WIDTH_Y = 2.40
WALL_HEIGHT_Z = 6.00
WALL_THICKNESS = 0.24
BEAM_PROTRUSION = 0.25
BEAM_BOTTOM_Z = 5.50
STATION_POS = (-1.35, -1.25, 0.0)


def fmt(vals: Sequence[float], prec: int = 5) -> str:
    return " ".join(f"{float(v):.{prec}f}".rstrip("0").rstrip(".") or "0" for v in vals)


def fmt_q(vals: Sequence[float], prec: int = 6) -> str:
    return " ".join(f"{0.0 if abs(float(v)) < 1e-9 else float(v):.{prec}f}" for v in vals)


def load_known_materials() -> set[str]:
    tree = ET.parse(MATERIALS_XML_PATH)
    return {el.attrib["name"] for el in tree.findall(".//material") if "name" in el.attrib}


def mat_or_fallback(name: str, known: set[str], fallback: str = "mat_steel_mid") -> str:
    return name if name in known else fallback


def geom_mesh(
    geom_name: str,
    mesh_name: str,
    material: str,
    pos: Optional[Sequence[float]] = None,
    quat: Optional[Sequence[float]] = None,
) -> str:
    attrs = [f'name="{geom_name}"', 'class="visual"', 'type="mesh"', f'mesh="{mesh_name}"']
    if pos is not None and any(abs(float(x)) > 1e-7 for x in pos):
        attrs.append(f'pos="{fmt(pos)}"')
    if quat is not None and not (abs(float(quat[0]) - 1.0) < 1e-6 and all(abs(float(x)) < 1e-6 for x in quat[1:])):
        attrs.append(f'quat="{fmt(quat)}"')
    attrs.append(f'material="{material}"')
    return f'<geom {" ".join(attrs)}/>'


def build_default_block() -> str:
    return """  <default>
    <default class="visual">
      <geom group="2" contype="0" conaffinity="0" density="0"/>
    </default>
    <default class="collision">
      <geom group="3" contype="1" conaffinity="1" solref="0.02 1" solimp="0.9 0.95 0.001 0.5 2"/>
    </default>
    <default class="arm_joint">
      <joint type="hinge" armature="0.08" frictionloss="1.2"/>
    </default>
  </default>"""


def build_contact_excludes(variant: str) -> str:
    pairs = []
    for i in SWERVE_ORDER:
        pairs.append(("fengtan_base", f"swerve_steer_{i}"))
        pairs.append(("fengtan_base", f"swerve_wheel_{i}"))
        pairs.append((f"swerve_steer_{i}", f"swerve_wheel_{i}"))
    pairs.extend([
        ("fengtan_base", "mast_stage1_link"),
        ("fengtan_base", "mast_stage2_link"),
        ("mast_stage1_link", "mast_stage2_link"),
    ])
    for k in range(1, 5):
        pairs.extend([
            ("fengtan_base", f"bellows_s1_p{k}"),
            ("mast_stage1_link", f"bellows_s1_p{k}"),
            ("mast_stage1_link", f"bellows_s2_p{k}"),
            ("mast_stage2_link", f"bellows_s2_p{k}"),
        ])
    pairs.extend([
        ("fengtan_base", "arm_base_link"),
        ("mast_stage1_link", "arm_base_link"),
        ("mast_stage2_link", "arm_base_link"),
        ("mast_stage2_link", "arm_link1"),
        ("mast_stage2_link", "arm_link2"),
    ])
    arm_chain = ["arm_base_link", "arm_link1", "arm_link2", "arm_link3", "arm_link4", "arm_link5", "arm_link6"]
    for a, b in zip(arm_chain, arm_chain[1:]):
        pairs.append((a, b))
    pairs.extend([
        ("arm_base_link", "arm_link2"),
        ("arm_link1", "arm_link3"),
        ("arm_link3", "arm_link5"),
        ("arm_link4", "arm_link6"),
    ])
    if variant == "spray":
        pairs.extend([
            ("arm_link5", "spray_tool_link"),
            ("arm_link6", "spray_tool_link"),
            ("spray_tool_link", "spray_servo_horn_link"),
            ("spray_tool_link", "spray_trigger_link"),
            ("spray_servo_horn_link", "spray_trigger_link"),
        ])
    else:
        pairs.extend([
            ("arm_link5", "sander_mount_link"),
            ("arm_link6", "sander_mount_link"),
            ("sander_mount_link", "sander_compliance_carrier"),
            ("sander_compliance_carrier", "sander_gimbal_pitch_link"),
            ("sander_gimbal_pitch_link", "sander_gimbal_yaw_link"),
            ("sander_compliance_carrier", "sander_gimbal_yaw_link"),
            ("sander_gimbal_yaw_link", "sander_disc_link"),
            ("sander_gimbal_pitch_link", "sander_disc_link"),
        ])
    lines = ["  <contact>"]
    for a, b in pairs:
        lines.append(f'    <exclude body1="{a}" body2="{b}"/>')
    lines.append("  </contact>")
    return "\n".join(lines)


def build_equality_block(variant: str) -> str:
    lines = ["  <equality>"]
    for stage, joint_ref in (("s1", "lift_stage1_joint"), ("s2", "lift_stage2_joint")):
        for k in range(1, 5):
            lines.append(
                f'    <joint name="eq_bellows_{stage}_p{k}" '
                f'joint1="bellows_{stage}_p{k}_joint" joint2="{joint_ref}" '
                f'polycoef="0 {0.25*k:.2f} 0 0 0" solref="0.02 1" solimp="0.9 0.95 0.001 0.5 2"/>'
            )
    if variant == "spray":
        lines.append(
            '    <joint name="eq_spray_trigger" '
            'joint1="spray_trigger_joint" joint2="spray_servo_joint" '
            'polycoef="0 0.60 0 0 0" solref="0.02 1" solimp="0.9 0.95 0.001 0.5 2"/>'
        )
    lines.append("  </equality>")
    return "\n".join(lines)


def build_actuator_block(variant: str, arm_ranges: List[Tuple[float, float]]) -> str:
    lines = ["  <actuator>"]
    for i in SWERVE_ORDER:
        lines.append(
            f'    <position name="act_steer_{i}" joint="steer_{i}_joint" '
            f'kp="800" forcerange="-300 300" ctrlrange="-3.14159 3.14159"/>'
        )
    for i in SWERVE_ORDER:
        lines.append(
            f'    <velocity name="act_drive_{i}" joint="drive_{i}_joint" '
            f'kv="180" forcerange="-180 180" ctrlrange="-25 25"/>'
        )
    lines.append(
        '    <position name="act_lift_stage1" joint="lift_stage1_joint" '
        'kp="55000" forcerange="-15000 15000" ctrlrange="0 1.60"/>'
    )
    lines.append(
        '    <position name="act_lift_stage2" joint="lift_stage2_joint" '
        'kp="45000" forcerange="-12000 12000" ctrlrange="0 1.60"/>'
    )
    arm_kps = [3500, 4000, 3000, 1200, 1200, 800]
    arm_forces = [450, 520, 380, 180, 160, 120]
    for idx in range(6):
        lo, hi = arm_ranges[idx]
        lines.append(
            f'    <position name="act_arm_joint{idx+1}" joint="arm_joint{idx+1}" '
            f'kp="{arm_kps[idx]}" forcerange="-{arm_forces[idx]} {arm_forces[idx]}" '
            f'ctrlrange="{lo:.4f} {hi:.4f}"/>'
        )
    if variant == "spray":
        lines.append(
            '    <position name="act_spray_servo" joint="spray_servo_joint" '
            'kp="120" forcerange="-25 25" ctrlrange="0 0.85"/>'
        )
    else:
        lines.append(
            '    <velocity name="act_sander_spin" joint="sander_spin_joint" '
            'kv="2.5" forcerange="-35 35" ctrlrange="-200 200"/>'
        )
    lines.append("  </actuator>")
    return "\n".join(lines)


def collect_mesh_assets(
    cm: Dict[str, Any], am: Dict[str, Any], variant: str, include_station: bool
) -> Dict[str, str]:
    assets: Dict[str, str] = {}

    def add(name: str, rel_path: str) -> None:
        if name in assets and assets[name] != rel_path:
            raise ValueError(f"Mesh name conflict: {name}: {assets[name]} vs {rel_path}")
        assets[name] = rel_path

    for p in cm["parts"]["chassis"]:
        add(p["name"], p["path"])
    for p in cm["parts"]["lift"]:
        add(p["name"], p["path"])
    if include_station:
        for p in cm["parts"]["station"]:
            add(p["name"], p["path"])
    for link in am["arm_links"]:
        for m in link["meshes"]:
            add(Path(m["file"]).stem, m["path"])
    if variant == "spray":
        st = am["spray_tool"]
        for m in st["meshes"]:
            add(Path(m["file"]).stem, m["path"])
        for m in st["servo"]["meshes"]:
            add(Path(m["file"]).stem, m["path"])
        for m in st["trigger"]["meshes"]:
            add(Path(m["file"]).stem, m["path"])
    else:
        sd = am["sander_tool"]
        for _, lk in sd["links"].items():
            for m in lk["meshes"]:
                add(Path(m["file"]).stem, m["path"])
    return assets


def build_robot_body_xml(
    cm: Dict[str, Any], am: Dict[str, Any], variant: str, known_mats: set[str]
) -> str:
    """Build includes/fengtan_p320_{variant}_body.xml (<mujoco><worldbody><body name='fengtan_base'>...)."""
    bellows_mat = "mat_bellows_black" if variant == "spray" else "mat_bellows_silver"

    # Explicit mass budget summing to exact TARGET_ROBOT_MASS_KG = 865.0 kg
    wheel_mass = 5.5          # x4 = 22.0
    steer_mass = 6.5          # x4 = 26.0
    mast_s1_mass = 24.0
    mast_s2_mass = 18.0
    bellows_seg_mass = 0.6    # x8 = 4.8
    arm_masses = {
        "arm_base_link": 3.5,
        "arm_link1": 3.2,
        "arm_link2": 5.5,
        "arm_link3": 4.0,
        "arm_link4": 2.0,
        "arm_link5": 1.6,
        "arm_link6": 1.0,
    }  # sum = 20.8
    if variant == "spray":
        tool_mass = 3.2 + 0.15 + 0.10  # 3.45
    else:
        tool_mass = 1.4 + 0.6 + 0.35 + 1.5 + 0.6  # 4.45
    child_mass_sum = 4 * (wheel_mass + steer_mass) + mast_s1_mass + mast_s2_mass + 8 * bellows_seg_mass + sum(arm_masses.values()) + tool_mass
    base_mass = TARGET_ROBOT_MASS_KG - child_mass_sum  # ~745.95 kg / 744.95 kg

    chassis_base_parts = [p for p in cm["parts"]["chassis"] if p["body"] == "fengtan_base"]
    swerve_fork_parts = [p for p in cm["parts"]["chassis"] if p["body"] == "swerve_steer"]
    swerve_wheel_parts = [p for p in cm["parts"]["chassis"] if p["body"] == "swerve_wheel"]
    mast_fixed_parts = [p for p in cm["parts"]["lift"] if p["body"] == "fengtan_base"]
    mast_s1_parts = [p for p in cm["parts"]["lift"] if p["body"] == "mast_stage1_link"]
    mast_s2_parts = [p for p in cm["parts"]["lift"] if p["body"] == "mast_stage2_link"]
    bellows_s1_parts = {p["body"]: p for p in cm["parts"]["lift"] if p["body"].startswith("bellows_s1_")}
    bellows_s2_parts = {p["body"]: p for p in cm["parts"]["lift"] if p["body"].startswith("bellows_s2_")}

    lines = [
        f'<mujoco model="fengtan_p320_{variant}_body">',
        '  <!-- Body hierarchy only: no <compiler> or <mesh> declarations here. -->',
        '  <body name="fengtan_base" pos="0 0 0">',
        '      <freejoint name="floating_base_joint"/>',
        f'      <inertial pos="-0.06 0.0 0.36" mass="{base_mass:.3f}" diaginertia="118.0 165.0 185.0"/>',
        '',
        '      <!-- Chassis visual meshes -->',
    ]
    for p in chassis_base_parts:
        lines.append("      " + geom_mesh(f'vis_{p["name"]}', p["name"], mat_or_fallback(p["material"], known_mats), p["pos"]))

    lines.append('')
    lines.append('      <!-- Fixed outer mast visual meshes -->')
    for p in mast_fixed_parts:
        lines.append("      " + geom_mesh(f'vis_{p["name"]}', p["name"], mat_or_fallback(p["material"], known_mats), p["pos"]))

    lines.extend([
        '',
        '      <!-- Simplified chassis & fixed mast collision boxes (wheel wells & front arm bay clear) -->',
        '      <geom name="col_chassis_lower" class="collision" type="box" pos="-0.14 0 0.28" size="0.52 0.28 0.14" rgba="0.2 0.7 0.7 0.25"/>',
        '      <geom name="col_chassis_mid" class="collision" type="box" pos="0 0 0.36" size="0.33 0.52 0.20" rgba="0.2 0.7 0.7 0.25"/>',
        '      <geom name="col_chassis_cabinet" class="collision" type="box" pos="-0.28 0.0 1.08" size="0.39 0.49 0.60" rgba="0.2 0.7 0.7 0.25"/>',
        '      <geom name="col_mast_fixed" class="collision" type="box" pos="0.265 0.0 0.97" size="0.105 0.20 0.74" rgba="0.3 0.3 0.3 0.25"/>',
    ])

    # Four swerve steering + drive wheel modules
    wheel_off = cm["wheel_offset"]
    w_rad = cm["wheel_radius"]
    w_half = cm["wheel_width"] * 0.5
    lines.append('')
    lines.append('      <!-- Four independent swerve drive modules (fl, fr, rl, rr) -->')
    for key in SWERVE_ORDER:
        mpos = cm["swerve_mount_positions"][key]
        lines.extend([
            f'      <body name="swerve_steer_{key}" pos="{fmt(mpos)}">',
            f'        <inertial pos="0 0 -0.02" mass="{steer_mass:.3f}" diaginertia="0.06 0.06 0.04"/>',
            f'        <joint name="steer_{key}_joint" type="hinge" axis="0 0 1" range="-3.14159 3.14159" damping="8" armature="0.08"/>',
        ])
        for p in swerve_fork_parts:
            lines.append("        " + geom_mesh(f'vis_{p["name"]}_{key}', p["name"], mat_or_fallback(p["material"], known_mats)))
        lines.extend([
            f'        <body name="swerve_wheel_{key}" pos="{fmt(wheel_off)}">',
            f'          <inertial pos="0 0 0" mass="{wheel_mass:.3f}" diaginertia="0.025 0.045 0.025"/>',
            f'          <joint name="drive_{key}_joint" type="hinge" axis="0 1 0" damping="1.5" armature="0.05"/>',
        ])
        for p in swerve_wheel_parts:
            lines.append("          " + geom_mesh(f'vis_{p["name"]}_{key}', p["name"], mat_or_fallback(p["material"], known_mats)))
        lines.extend([
            f'          <geom name="col_wheel_{key}" class="collision" type="cylinder" size="{w_rad:.3f} {w_half:.3f}" euler="1.5707963 0 0" friction="1.2 0.02 0.005" rgba="0.1 0.1 0.1 0.3"/>',
            '        </body>',
            '      </body>',
        ])

    # Stage 1 bellows (visual only, coupled to lift_stage1_joint)
    b1_pos = cm["bellows_s1_pos"]
    lines.append('')
    lines.append('      <!-- Stage 1 nested accordion bellows (visual-only, equality-coupled) -->')
    for k in range(1, 5):
        bname = f"bellows_s1_p{k}"
        p = bellows_s1_parts[bname]
        lines.extend([
            f'      <body name="{bname}" pos="{fmt(b1_pos)}">',
            f'        <inertial pos="-0.02 0 1.23" mass="{bellows_seg_mass:.3f}" diaginertia="0.015 0.015 0.012"/>',
            f'        <joint name="{bname}_joint" type="slide" axis="0 0 1" range="0 1.65" damping="2" armature="0.01"/>',
            "        " + geom_mesh(f'vis_{bname}', p["name"], bellows_mat),
            '      </body>',
        ])

    # Stage 1 telescoping mast
    ms1_pos = cm["mast_stage1_pos"]
    ms2_pos = cm["mast_stage2_pos"]
    b2_pos = cm["bellows_s2_pos"]
    lines.extend([
        '',
        '      <!-- Stage 1 vertical lift mast -->',
        f'      <body name="mast_stage1_link" pos="{fmt(ms1_pos)}">',
        f'        <inertial pos="-0.015 0 0.68" mass="{mast_s1_mass:.3f}" diaginertia="4.2 4.1 0.35"/>',
        '        <joint name="lift_stage1_joint" type="slide" axis="0 0 1" range="0 1.60" damping="400" armature="2.0"/>',
    ])
    for p in mast_s1_parts:
        lines.append("        " + geom_mesh(f'vis_{p["name"]}', p["name"], mat_or_fallback(p["material"], known_mats)))
    lines.append('        <geom name="col_mast_s1" class="collision" type="box" pos="-0.016 0 0.68" size="0.08 0.145 0.80" rgba="0.3 0.3 0.3 0.25"/>')

    # Stage 2 bellows (visual only, coupled to lift_stage2_joint)
    lines.append('')
    lines.append('        <!-- Stage 2 nested accordion bellows (visual-only, equality-coupled) -->')
    for k in range(1, 5):
        bname = f"bellows_s2_p{k}"
        p = bellows_s2_parts[bname]
        lines.extend([
            f'        <body name="{bname}" pos="{fmt(b2_pos)}">',
            f'          <inertial pos="-0.02 0 1.23" mass="{bellows_seg_mass:.3f}" diaginertia="0.012 0.012 0.010"/>',
            f'          <joint name="{bname}_joint" type="slide" axis="0 0 1" range="0 1.65" damping="2" armature="0.01"/>',
            "          " + geom_mesh(f'vis_{bname}', p["name"], bellows_mat),
            '        </body>',
        ])

    # Stage 2 telescoping mast
    lines.extend([
        '',
        '        <!-- Stage 2 vertical lift mast + cantilever arm mount -->',
        f'        <body name="mast_stage2_link" pos="{fmt(ms2_pos)}">',
        f'          <inertial pos="0.04 0 0.78" mass="{mast_s2_mass:.3f}" diaginertia="3.5 3.6 0.30"/>',
        '          <joint name="lift_stage2_joint" type="slide" axis="0 0 1" range="0 1.60" damping="320" armature="1.5"/>',
    ])
    for p in mast_s2_parts:
        lines.append("          " + geom_mesh(f'vis_{p["name"]}', p["name"], mat_or_fallback(p["material"], known_mats)))
    lines.append('          <geom name="col_mast_s2" class="collision" type="box" pos="0.0 0 0.65" size="0.065 0.105 0.80" rgba="0.3 0.3 0.3 0.25"/>')
    lines.append('          <geom name="col_mast_cantilever" class="collision" type="box" pos="0.18 0 1.38" size="0.16 0.115 0.11" rgba="0.2 0.7 0.7 0.25"/>')

    # Inverted 6-axis collaborative arm
    arm_damping = {
        "arm_joint1": 80,
        "arm_joint2": 90,
        "arm_joint3": 65,
        "arm_joint4": 25,
        "arm_joint5": 25,
        "arm_joint6": 15,
    }
    arm_col_geoms = {
        "arm_base_link": '<geom name="col_arm_base" class="collision" type="cylinder" pos="0 0 0.06" size="0.08 0.06"/>',
        "arm_link1": '<geom name="col_arm_link1" class="collision" type="cylinder" pos="0 0.02 0.0" size="0.055 0.065"/>',
        "arm_link2": '<geom name="col_arm_link2" class="collision" type="capsule" fromto="0 0 0.04 0 0 0.40" size="0.055"/>',
        "arm_link3": '<geom name="col_arm_link3" class="collision" type="capsule" fromto="0 0 0.04 0 0 0.36" size="0.048"/>',
        "arm_link4": '<geom name="col_arm_link4" class="collision" type="cylinder" pos="0 0.09 0" euler="1.5707963 0 0" size="0.040 0.045"/>',
        "arm_link5": '<geom name="col_arm_link5" class="collision" type="cylinder" pos="0 0 0.08" size="0.038 0.045"/>',
        "arm_link6": '<geom name="col_arm_link6" class="collision" type="cylinder" pos="0.025 0 0" euler="0 1.5707963 0" size="0.038 0.026"/>',
    }
    arm_com = {
        "arm_base_link": (0.0, 0.0, 0.06),
        "arm_link1": (0.0, 0.03, 0.0),
        "arm_link2": (0.0, 0.0, 0.21),
        "arm_link3": (0.0, 0.0, 0.19),
        "arm_link4": (0.0, 0.08, 0.0),
        "arm_link5": (0.0, 0.0, 0.06),
        "arm_link6": (0.02, 0.0, 0.0),
    }
    arm_inertia = {
        "arm_base_link": (0.015, 0.015, 0.018),
        "arm_link1": (0.012, 0.012, 0.010),
        "arm_link2": (0.12, 0.12, 0.02),
        "arm_link3": (0.075, 0.075, 0.015),
        "arm_link4": (0.006, 0.005, 0.006),
        "arm_link5": (0.005, 0.005, 0.004),
        "arm_link6": (0.003, 0.003, 0.003),
    }

    indent = "            "
    lines.append('')
    lines.append(f'{indent}<!-- Inverted 6-axis collaborative arm (reach 0.920 m) -->')
    for idx, lk in enumerate(am["arm_links"]):
        lname = lk["name"]
        lpos = lk["pos"]
        lquat = lk["quat_wxyz"]
        pad = indent + "  " * idx
        q_attr = "" if (abs(lquat[0] - 1.0) < 1e-6 and all(abs(x) < 1e-6 for x in lquat[1:])) else f' quat="{fmt(lquat)}"'
        lines.append(f'{pad}<body name="{lname}" pos="{fmt(lpos)}"{q_attr}>')
        lines.append(f'{pad}  <inertial pos="{fmt(arm_com[lname])}" mass="{arm_masses[lname]:.3f}" diaginertia="{fmt(arm_inertia[lname])}"/>')
        if lk.get("joint_name"):
            jn = lk["joint_name"]
            ja = lk["joint_axis"]
            jr = lk["joint_range"]
            lines.append(
                f'{pad}  <joint name="{jn}" class="arm_joint" axis="{fmt(ja)}" '
                f'range="{jr[0]:.5f} {jr[1]:.5f}" damping="{arm_damping[jn]}"/>'
            )
        for m in lk["meshes"]:
            mstem = Path(m["file"]).stem
            lines.append(f'{pad}  ' + geom_mesh(f'vis_{mstem}', mstem, mat_or_fallback(m["material"], known_mats)))
        lines.append(f'{pad}  {arm_col_geoms[lname]}')

    tpad = indent + "  " * len(am["arm_links"])
    if variant == "spray":
        st = am["spray_tool"]
        mpos = st["mount_pos_in_link6"]
        lines.extend([
            f'{tpad}<!-- FT-P320 Spray End Effector (AK47 gun + 180KG servo + linked trigger) -->',
            f'{tpad}<body name="spray_tool_link" pos="{fmt(mpos)}">',
            f'{tpad}  <inertial pos="0.14 0.0 0.02" mass="3.200" diaginertia="0.028 0.032 0.025"/>',
        ])
        for m in st["meshes"]:
            mstem = Path(m["file"]).stem
            lines.append(f'{tpad}  ' + geom_mesh(f'vis_{mstem}', mstem, mat_or_fallback(m["material"], known_mats)))
        lines.append(f'{tpad}  <geom name="col_spray_body" class="collision" type="box" pos="0.14 0.0 0.01" size="0.12 0.05 0.08"/>')
        lines.append(f'{tpad}  <site name="spray_tcp" pos="{fmt(st["tcp_pos_in_tool"])}" size="0.012" rgba="0.1 0.9 0.3 0.9"/>')
        # Servo horn
        srv = st["servo"]
        lines.extend([
            f'{tpad}  <body name="spray_servo_horn_link" pos="{fmt(srv["pivot_pos_in_tool"])}">',
            f'{tpad}    <inertial pos="0.03 0 0.04" mass="0.150" diaginertia="0.0004 0.0004 0.0002"/>',
            f'{tpad}    <joint name="{srv["joint_name"]}" type="hinge" axis="{fmt(srv["joint_axis"])}" range="{srv["joint_range"][0]:.4f} {srv["joint_range"][1]:.4f}" damping="0.8" armature="0.005"/>',
        ])
        for m in srv["meshes"]:
            mstem = Path(m["file"]).stem
            lines.append(f'{tpad}    ' + geom_mesh(f'vis_{mstem}', mstem, mat_or_fallback(m["material"], known_mats)))
        lines.append(f'{tpad}  </body>')
        # Trigger
        trg = st["trigger"]
        lines.extend([
            f'{tpad}  <body name="spray_trigger_link" pos="{fmt(trg["pivot_pos_in_tool"])}">',
            f'{tpad}    <inertial pos="0 0.015 0.03" mass="0.100" diaginertia="0.0002 0.0002 0.0001"/>',
            f'{tpad}    <joint name="{trg["joint_name"]}" type="hinge" axis="{fmt(trg["joint_axis"])}" range="{trg["joint_range"][0]:.4f} {trg["joint_range"][1]:.4f}" damping="0.3" armature="0.002"/>',
        ])
        for m in trg["meshes"]:
            mstem = Path(m["file"]).stem
            lines.append(f'{tpad}    ' + geom_mesh(f'vis_{mstem}', mstem, mat_or_fallback(m["material"], known_mats)))
        lines.append(f'{tpad}  </body>')
        lines.append(f'{tpad}</body>')
    else:
        sd = am["sander_tool"]
        links = sd["links"]
        # sander_mount_link
        sm = links["sander_mount"]
        lines.extend([
            f'{tpad}<!-- Phi225 Compliant Disc Sander End Effector -->',
            f'{tpad}<body name="sander_mount_link" pos="{fmt(sm["pos"])}">',
            f'{tpad}  <inertial pos="0.045 0 0" mass="1.400" diaginertia="0.008 0.008 0.008"/>',
        ])
        for m in sm["meshes"]:
            mstem = Path(m["file"]).stem
            lines.append(f'{tpad}  ' + geom_mesh(f'vis_{mstem}', mstem, mat_or_fallback(m["material"], known_mats)))
        lines.append(f'{tpad}  <geom name="col_sander_mount" class="collision" type="box" pos="0.045 0 0" size="0.042 0.075 0.042"/>')

        # sander_compliance_carrier
        sc = links["sander_compliance_carrier"]
        lines.extend([
            f'{tpad}  <body name="sander_compliance_carrier" pos="{fmt(sc["pos"])}">',
            f'{tpad}    <inertial pos="0.045 0 0" mass="0.600" diaginertia="0.004 0.004 0.004"/>',
            f'{tpad}    <joint name="{sc["joint_name"]}" type="slide" axis="{fmt(sc["joint_axis"])}" range="{sc["joint_range"][0]:.4f} {sc["joint_range"][1]:.4f}" stiffness="1800" damping="120" armature="0.02"/>',
        ])
        for m in sc["meshes"]:
            mstem = Path(m["file"]).stem
            lines.append(f'{tpad}    ' + geom_mesh(f'vis_{mstem}', mstem, mat_or_fallback(m["material"], known_mats)))

        # sander_gimbal_pitch_link
        gp = links["sander_gimbal_pitch_link"]
        lines.extend([
            f'{tpad}    <body name="sander_gimbal_pitch_link" pos="{fmt(gp["pos"])}">',
            f'{tpad}      <inertial pos="0 0 0" mass="0.350" diaginertia="0.002 0.002 0.002"/>',
            f'{tpad}      <joint name="{gp["joint_name"]}" type="hinge" axis="{fmt(gp["joint_axis"])}" range="{gp["joint_range"][0]:.4f} {gp["joint_range"][1]:.4f}" stiffness="40" damping="4.5" armature="0.008"/>',
        ])
        for m in gp["meshes"]:
            mstem = Path(m["file"]).stem
            lines.append(f'{tpad}      ' + geom_mesh(f'vis_{mstem}', mstem, mat_or_fallback(m["material"], known_mats)))

        # sander_gimbal_yaw_link
        gy = links["sander_gimbal_yaw_link"]
        lines.extend([
            f'{tpad}      <body name="sander_gimbal_yaw_link" pos="{fmt(gy["pos"])}">',
            f'{tpad}        <inertial pos="0.015 0 0" mass="1.500" diaginertia="0.014 0.010 0.010"/>',
            f'{tpad}        <joint name="{gy["joint_name"]}" type="hinge" axis="{fmt(gy["joint_axis"])}" range="{gy["joint_range"][0]:.4f} {gy["joint_range"][1]:.4f}" stiffness="40" damping="4.5" armature="0.008"/>',
        ])
        for m in gy["meshes"]:
            mstem = Path(m["file"]).stem
            lines.append(f'{tpad}        ' + geom_mesh(f'vis_{mstem}', mstem, mat_or_fallback(m["material"], known_mats)))

        # sander_disc_link
        ds = links["sander_disc_link"]
        lines.extend([
            f'{tpad}        <body name="sander_disc_link" pos="{fmt(ds["pos"])}">',
            f'{tpad}          <inertial pos="0.0 0 0" mass="0.600" diaginertia="0.004 0.0022 0.0022"/>',
            f'{tpad}          <joint name="{ds["joint_name"]}" type="hinge" axis="{fmt(ds["joint_axis"])}" damping="0.05" armature="0.004"/>',
        ])
        for m in ds["meshes"]:
            mstem = Path(m["file"]).stem
            lines.append(f'{tpad}          ' + geom_mesh(f'vis_{mstem}', mstem, mat_or_fallback(m["material"], known_mats)))
        lines.extend([
            f'{tpad}          <geom name="col_sander_disc" class="collision" type="cylinder" pos="0.008 0 0" euler="0 1.5707963 0" size="0.1125 0.008" friction="0.65 0.01 0.002" rgba="0.8 0.7 0.5 0.35"/>',
            f'{tpad}          <site name="sander_tcp" pos="{fmt(sd["tcp_pos_in_disc_link"])}" size="0.012" rgba="0.95 0.45 0.1 0.9"/>',
            f'{tpad}        </body>',
            f'{tpad}      </body>',
            f'{tpad}    </body>',
            f'{tpad}  </body>',
            f'{tpad}</body>',
        ])

    # Close arm links
    for idx in range(len(am["arm_links"]) - 1, -1, -1):
        pad = indent + "  " * idx
        lines.append(f'{pad}</body>')

    lines.extend([
        '        </body>',   # mast_stage2_link
        '      </body>',     # mast_stage1_link
        '  </body>',         # fengtan_base
        '</mujoco>',
    ])
    return "\n".join(lines) + "\n"


def build_station_body_xml(cm: Dict[str, Any], known_mats: set[str]) -> str:
    lines = [
        '<mujoco model="fengtan_station_body">',
        '  <!-- Static 160L paint delivery station (manual p.15). No <compiler> or <mesh> here. -->',
        f'  <body name="paint_station" pos="{fmt(STATION_POS)}">',
    ]
    for p in cm["parts"]["station"]:
        lines.append("    " + geom_mesh(f'vis_{p["name"]}', p["name"], mat_or_fallback(p["material"], known_mats)))
    lines.extend([
        '    <geom name="col_station_tank" class="collision" type="cylinder" pos="-0.215 0 0.55" size="0.295 0.34"/>',
        '    <geom name="col_station_frame" class="collision" type="box" pos="0.0 0 0.22" size="0.52 0.31 0.18"/>',
        '  </body>',
        '</mujoco>',
    ])
    return "\n".join(lines) + "\n"


def build_scene_world_xml() -> str:
    wall_center_x = WALL_FACE_X + WALL_THICKNESS * 0.5
    beam_center_x = WALL_FACE_X - BEAM_PROTRUSION * 0.5
    beam_half_z = (WALL_HEIGHT_Z - BEAM_BOTTOM_Z) * 0.5
    beam_center_z = BEAM_BOTTOM_Z + beam_half_z
    ceil_thickness = 0.20
    side_wall_len = 5.40
    side_wall_center_x = WALL_FACE_X - side_wall_len * 0.5
    side_wall_thick = 0.20

    return f"""    <!-- Concrete floor (Z = 0) -->
    <geom name="scene_floor" type="plane" pos="0 0 0" size="8 8 0.1" material="mat_concrete_floor"
          contype="1" conaffinity="1" friction="1.2 0.02 0.005" solref="0.02 1" solimp="0.9 0.95 0.001 0.5 2"/>

    <!-- Floor alignment markings (visual only) -->
    <geom name="floor_line_standoff" type="box" pos="0.80 0 0.001" size="0.025 {WALL_HALF_WIDTH_Y:.3f} 0.001"
          material="mat_floor_line_yellow" contype="0" conaffinity="0" group="2"/>
    <geom name="floor_line_center" type="box" pos="0.0 0 0.001" size="1.40 0.015 0.001"
          material="mat_floor_line_teal" contype="0" conaffinity="0" group="2"/>
    <geom name="floor_zone_col1" type="box" pos="0.0 -0.275 0.001" size="0.015 0.06 0.001"
          material="mat_floor_line_yellow" contype="0" conaffinity="0" group="2"/>
    <geom name="floor_zone_col2" type="box" pos="0.0 0.275 0.001" size="0.015 0.06 0.001"
          material="mat_floor_line_yellow" contype="0" conaffinity="0" group="2"/>

    <!-- Main 6.0m x 4.8m working wall (inner surface exact X = {WALL_FACE_X:.3f} m) -->
    <body name="scene_main_wall" pos="0 0 0">
      <geom name="main_wall_slab" type="box"
            pos="{wall_center_x:.3f} 0 {WALL_HEIGHT_Z*0.5:.3f}"
            size="{WALL_THICKNESS*0.5:.3f} {WALL_HALF_WIDTH_Y:.3f} {WALL_HEIGHT_Z*0.5:.3f}"
            material="mat_wall_putty" contype="1" conaffinity="1" friction="0.65 0.01 0.002"/>
      <geom name="main_wall_baseboard" type="box"
            pos="{WALL_FACE_X - 0.006:.3f} 0 0.06"
            size="0.006 {WALL_HALF_WIDTH_Y:.3f} 0.06"
            material="mat_baseboard" contype="0" conaffinity="0" group="2"/>
      <!-- Top structural beam protruding {BEAM_PROTRUSION:.2f}m from main wall (Z={BEAM_BOTTOM_Z:.2f}~{WALL_HEIGHT_Z:.2f}m) -->
      <geom name="top_structural_beam" type="box"
            pos="{beam_center_x:.3f} 0 {beam_center_z:.3f}"
            size="{BEAM_PROTRUSION*0.5:.3f} {WALL_HALF_WIDTH_Y:.3f} {beam_half_z:.3f}"
            material="mat_beam_concrete" contype="1" conaffinity="1" friction="0.65 0.01 0.002"/>
      <geom name="wall_tick_1m" type="box" pos="{WALL_FACE_X - 0.003:.3f} -{WALL_HALF_WIDTH_Y - 0.08:.3f} 1.0" size="0.003 0.07 0.012" material="mat_floor_line_teal" contype="0" conaffinity="0" group="2"/>
      <geom name="wall_tick_2m" type="box" pos="{WALL_FACE_X - 0.003:.3f} -{WALL_HALF_WIDTH_Y - 0.08:.3f} 2.0" size="0.003 0.07 0.012" material="mat_floor_line_teal" contype="0" conaffinity="0" group="2"/>
      <geom name="wall_tick_3m" type="box" pos="{WALL_FACE_X - 0.003:.3f} -{WALL_HALF_WIDTH_Y - 0.08:.3f} 3.0" size="0.003 0.07 0.012" material="mat_floor_line_teal" contype="0" conaffinity="0" group="2"/>
      <geom name="wall_tick_4m" type="box" pos="{WALL_FACE_X - 0.003:.3f} -{WALL_HALF_WIDTH_Y - 0.08:.3f} 4.0" size="0.003 0.07 0.012" material="mat_floor_line_teal" contype="0" conaffinity="0" group="2"/>
      <geom name="wall_tick_5m" type="box" pos="{WALL_FACE_X - 0.003:.3f} -{WALL_HALF_WIDTH_Y - 0.08:.3f} 5.0" size="0.003 0.07 0.012" material="mat_floor_line_yellow" contype="0" conaffinity="0" group="2"/>
    </body>

    <!-- Ceiling slab (underside Z = {WALL_HEIGHT_Z:.2f} m) -->
    <body name="scene_ceiling_body" pos="0 0 0">
      <geom name="scene_ceiling" type="box"
            pos="{side_wall_center_x:.3f} 0 {WALL_HEIGHT_Z + ceil_thickness*0.5:.3f}"
            size="{side_wall_len*0.5 + 0.30:.3f} {WALL_HALF_WIDTH_Y + side_wall_thick:.3f} {ceil_thickness*0.5:.3f}"
            material="mat_ceiling" contype="0" conaffinity="0" group="2"/>
    </body>

    <!-- Left and right return walls framing the room -->
    <body name="scene_side_walls" pos="0 0 0">
      <geom name="side_wall_left" type="box"
            pos="{side_wall_center_x:.3f} {WALL_HALF_WIDTH_Y + side_wall_thick*0.5:.3f} {WALL_HEIGHT_Z*0.5:.3f}"
            size="{side_wall_len*0.5:.3f} {side_wall_thick*0.5:.3f} {WALL_HEIGHT_Z*0.5:.3f}"
            material="mat_wall_side" contype="1" conaffinity="1"/>
      <geom name="side_wall_right" type="box"
            pos="{side_wall_center_x:.3f} -{WALL_HALF_WIDTH_Y + side_wall_thick*0.5:.3f} {WALL_HEIGHT_Z*0.5:.3f}"
            size="{side_wall_len*0.5:.3f} {side_wall_thick*0.5:.3f} {WALL_HEIGHT_Z*0.5:.3f}"
            material="mat_wall_side" contype="1" conaffinity="1"/>
      <geom name="corner_col_left" type="box"
            pos="{WALL_FACE_X - 0.14:.3f} {WALL_HALF_WIDTH_Y - 0.14:.3f} {WALL_HEIGHT_Z*0.5:.3f}"
            size="0.14 0.14 {WALL_HEIGHT_Z*0.5:.3f}"
            material="mat_column_concrete" contype="1" conaffinity="1"/>
      <geom name="corner_col_right" type="box"
            pos="{WALL_FACE_X - 0.14:.3f} -{WALL_HALF_WIDTH_Y - 0.14:.3f} {WALL_HEIGHT_Z*0.5:.3f}"
            size="0.14 0.14 {WALL_HEIGHT_Z*0.5:.3f}"
            material="mat_column_concrete" contype="1" conaffinity="1"/>
    </body>

    <!-- Scene lights & fixed cameras -->
    <light name="key_light" pos="-2.8 -2.2 5.4" dir="0.65 0.35 -0.65" diffuse="0.88 0.88 0.86" specular="0.25 0.25 0.25" castshadow="true"/>
    <light name="fill_light" pos="-1.5 2.4 4.2" dir="0.55 -0.55 -0.55" diffuse="0.50 0.52 0.55" specular="0.10 0.10 0.10" castshadow="false"/>
    <light name="low_fill" pos="-2.5 0.0 1.4" dir="1.0 0.0 0.15" diffuse="0.35 0.36 0.38" specular="0.05 0.05 0.05" castshadow="false"/>

    <camera name="cam_overview" mode="fixed" pos="-4.10 -3.10 2.85" xyaxes="0.62 -0.78 0.0 0.18 0.14 0.97" fovy="48"/>
    <camera name="cam_front_work" mode="fixed" pos="-2.60 0.0 2.40" xyaxes="0.0 -1.0 0.0 0.0 0.0 1.0" fovy="55"/>
    <camera name="cam_side_lift" mode="fixed" pos="0.35 -4.40 3.00" xyaxes="1.0 0.0 0.0 0.0 0.0 1.0" fovy="62"/>
    <camera name="cam_tool_closeup" mode="fixed" pos="0.25 -1.35 1.45" xyaxes="0.72 0.69 0.0 -0.05 0.05 0.99" fovy="42"/>"""


def write_main_xml(
    out_path: Path,
    model_name: str,
    meshdir: str,
    material_inc: str,
    body_inc: str,
    station_inc: Optional[str],
    mesh_assets: Dict[str, str],
    variant: str,
    arm_ranges: List[Tuple[float, float]],
    keyframe_block: str = "",
) -> None:
    asset_lines = ["  <asset>"]
    for mname in sorted(mesh_assets.keys()):
        asset_lines.append(f'    <mesh name="{mname}" file="{mesh_assets[mname]}"/>')
    asset_lines.append("  </asset>")

    world_lines = ["  <worldbody>"]
    if station_inc:
        world_lines.append(build_scene_world_xml())
        world_lines.append(f'    <include file="{station_inc}"/>')
    world_lines.append(f'    <include file="{body_inc}"/>')
    world_lines.append("  </worldbody>")

    parts = [
        f'<mujoco model="{model_name}">',
        f'  <compiler angle="radian" meshdir="{meshdir}" autolimits="true"/>',
        '  <option timestep="0.002" integrator="implicitfast" iterations="50" tolerance="1e-8"/>',
        '  <statistic center="0.3 0.0 1.8" extent="4.2"/>',
        build_default_block(),
        f'  <include file="{material_inc}"/>',
        "\n".join(asset_lines),
        "\n".join(world_lines),
        build_contact_excludes(variant),
        build_equality_block(variant),
        build_actuator_block(variant, arm_ranges),
    ]
    if keyframe_block:
        parts.append(keyframe_block)
    parts.append("</mujoco>\n")
    out_path.write_text("\n\n".join(parts), encoding="utf-8")


def sync_equality_qpos(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    for eq_i in range(model.neq):
        if model.eq_type[eq_i] != mujoco.mjtEq.mjEQ_JOINT:
            continue
        j1 = int(model.eq_obj1id[eq_i])
        j2 = int(model.eq_obj2id[eq_i])
        c = model.eq_data[eq_i]
        q2 = float(data.qpos[model.jnt_qposadr[j2]])
        data.qpos[model.jnt_qposadr[j1]] = c[0] + c[1] * q2


def set_joint(model: mujoco.MjModel, data: mujoco.MjData, name: str, val: float) -> None:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    if jid >= 0:
        data.qpos[model.jnt_qposadr[jid]] = float(val)


def solve_pose_ik(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    site_name: str,
    target_pos: np.ndarray,
    target_dir: np.ndarray,
    joint_names: List[str],
    q_init: Dict[str, float],
    max_iter: int = 300,
) -> Dict[str, float]:
    """DLS IK matching site_xpos and local +X axis -> target_dir."""
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name)
    j_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn) for jn in joint_names]
    qadr = [model.jnt_qposadr[j] for j in j_ids]
    dadr = [model.jnt_dofadr[j] for j in j_ids]
    lo = np.array([model.jnt_range[j, 0] for j in j_ids], dtype=np.float64)
    hi = np.array([model.jnt_range[j, 1] for j in j_ids], dtype=np.float64)

    for jn, val in q_init.items():
        set_joint(model, data, jn, val)

    target_dir = np.asarray(target_dir, dtype=np.float64)
    target_dir /= np.linalg.norm(target_dir)
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))

    for _ in range(max_iter):
        sync_equality_qpos(model, data)
        mujoco.mj_forward(model, data)
        cur_pos = data.site_xpos[site_id].copy()
        cur_mat = data.site_xmat[site_id].reshape(3, 3)
        cur_dir = cur_mat[:, 0]

        e_pos = target_pos - cur_pos
        e_rot = np.cross(cur_dir, target_dir)
        if np.linalg.norm(e_pos) < 1e-3 and np.linalg.norm(e_rot) < 8e-3:
            break

        mujoco.mj_jacSite(model, data, jacp, jacr, site_id)
        Jp = jacp[:, dadr]
        Jr = jacr[:, dadr]
        J = np.vstack([1.0 * Jp, 0.55 * Jr])
        e = np.concatenate([1.0 * e_pos, 0.55 * e_rot])
        damp = 0.05
        dq = np.linalg.solve(J.T @ J + (damp ** 2) * np.eye(len(joint_names)), J.T @ e)
        mx = float(np.max(np.abs(dq)))
        if mx > 0.25:
            dq *= 0.25 / mx
        for k, (qa, l_i, h_i) in enumerate(zip(qadr, lo, hi)):
            data.qpos[qa] = float(np.clip(data.qpos[qa] + dq[k], l_i, h_i))

    sync_equality_qpos(model, data)
    mujoco.mj_forward(model, data)
    return {jn: float(data.qpos[qa]) for jn, qa in zip(joint_names, qadr)}


def compute_keyframes_xml(model_path: Path, variant: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Solve 6 exact keyframes (qpos + ctrl) directly on the compiled robot model."""
    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    tcp_name = "spray_tcp" if variant == "spray" else "sander_tcp"
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, tcp_name)

    def make_ctrl_from_qpos() -> np.ndarray:
        ctrl = np.zeros(model.nu, dtype=np.float64)
        for ai in range(model.nu):
            aname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, ai) or ""
            j_id = int(model.actuator_trnid[ai, 0])
            if aname.startswith("act_drive_") or aname == "act_sander_spin":
                ctrl[ai] = 0.0
            else:
                ctrl[ai] = float(data.qpos[model.jnt_qposadr[j_id]])
        return ctrl

    arm_only = ["arm_joint1", "arm_joint2", "arm_joint3", "arm_joint4", "arm_joint5", "arm_joint6"]
    lift_and_arm = ["lift_stage1_joint", "lift_stage2_joint"] + arm_only

    # Desired working poses (base_x, lift1, lift2, target_tcp_xyz, target_dir_xyz, seed)
    if variant == "spray":
        # Wall inner face X=1.55m; spray standoff 0.35m => TCP X=1.20m
        # Beam face X=1.30m (Z=5.50~6.00m); spray beam TCP X=0.95m, angled slightly up toward beam/ceiling corner
        work_defs = [
            ("stowed_packing", 0.0, None, None, None),
            ("work_ready", 0.0, np.array([1.20, 0.0, 1.50]), np.array([1.0, 0.0, 0.0]),
             {"lift_stage1_joint": 0.15, "lift_stage2_joint": 0.0, "arm_joint1": 0.0, "arm_joint2": 0.75, "arm_joint3": -1.35, "arm_joint4": 0.60, "arm_joint5": 0.0, "arm_joint6": 0.0}),
            ("work_low_wall", 0.0, np.array([1.20, 0.0, 0.80]), np.array([1.0, 0.0, 0.0]),
             {"lift_stage1_joint": 0.0, "lift_stage2_joint": 0.0, "arm_joint1": 0.0, "arm_joint2": 0.25, "arm_joint3": 0.35, "arm_joint4": -0.60, "arm_joint5": 0.0, "arm_joint6": 0.0}),
            ("work_mid_wall", 0.0, np.array([1.20, 0.0, 3.00]), np.array([1.0, 0.0, 0.0]),
             {"lift_stage1_joint": 0.85, "lift_stage2_joint": 0.75, "arm_joint1": 0.0, "arm_joint2": 0.95, "arm_joint3": -1.45, "arm_joint4": 0.50, "arm_joint5": 0.0, "arm_joint6": 0.0}),
            ("work_high_6m", 0.0, np.array([0.95, -0.13, 5.45]), np.array([0.90, 0.0, 0.44]),
             {"lift_stage1_joint": 1.60, "lift_stage2_joint": 1.60, "arm_joint1": 0.0, "arm_joint2": 2.95, "arm_joint3": 0.0, "arm_joint4": -2.95, "arm_joint5": 0.0, "arm_joint6": 0.45}),
            ("cleaning_pose", 0.0, None, None, None),
        ]
    else:
        # Sander presses directly against main wall X=1.55m -> robot parks closer at base_x=0.32m
        # (front bumper at 1.02m, 0.53m clear of wall)
        work_defs = [
            ("stowed_packing", 0.0, None, None, None),
            ("work_ready", 0.0, np.array([1.15, 0.0, 1.50]), np.array([1.0, 0.0, 0.0]),
             {"lift_stage1_joint": 0.15, "lift_stage2_joint": 0.0, "arm_joint1": 0.0, "arm_joint2": 0.75, "arm_joint3": -1.35, "arm_joint4": 0.60, "arm_joint5": 0.0, "arm_joint6": 0.0}),
            ("work_low_wall", 0.32, np.array([1.54, 0.0, 0.80]), np.array([1.0, 0.0, 0.0]),
             {"lift_stage1_joint": 0.0, "lift_stage2_joint": 0.0, "arm_joint1": 0.0, "arm_joint2": 0.35, "arm_joint3": 0.30, "arm_joint4": -0.65, "arm_joint5": 0.0, "arm_joint6": 0.0}),
            ("work_mid_wall", 0.32, np.array([1.54, 0.0, 3.00]), np.array([1.0, 0.0, 0.0]),
             {"lift_stage1_joint": 0.85, "lift_stage2_joint": 0.75, "arm_joint1": 0.0, "arm_joint2": 0.95, "arm_joint3": -1.45, "arm_joint4": 0.50, "arm_joint5": 0.0, "arm_joint6": 0.0}),
            ("work_high_6m", 0.38, np.array([1.54, -0.13, 5.26]), np.array([1.0, 0.0, 0.0]),
             {"lift_stage1_joint": 1.60, "lift_stage2_joint": 1.60, "arm_joint1": 0.0, "arm_joint2": 2.80, "arm_joint3": -0.15, "arm_joint4": -2.65, "arm_joint5": 0.0, "arm_joint6": 0.0}),
            ("cleaning_pose", 0.0, None, None, None),
        ]

    kf_lines = ["  <keyframe>"]
    summary = []
    for kname, base_x, tpos, tdir, seed in work_defs:
        mujoco.mj_resetData(model, data)
        data.qpos[0:3] = [base_x, 0.0, 0.0]
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]

        if kname == "stowed_packing":
            # Compact stowed pose strictly inside X in [-0.70, 0.70], Y in [-0.54, 0.54], Z in [0, 1.78]
            set_joint(model, data, "lift_stage1_joint", 0.0)
            set_joint(model, data, "lift_stage2_joint", 0.0)
            set_joint(model, data, "arm_joint1", 0.0)
            set_joint(model, data, "arm_joint2", 0.08)
            set_joint(model, data, "arm_joint3", -0.16)
            set_joint(model, data, "arm_joint4", 0.08)
            set_joint(model, data, "arm_joint5", 0.0)
            # Point tool straight down cleanly inside front arm bay (zero collision, X_max == 0.700)
            set_joint(model, data, "arm_joint6", -1.5707963)
            sync_equality_qpos(model, data)
            mujoco.mj_forward(model, data)
        elif kname == "cleaning_pose":
            # Manual p.3.3 cleaning pose: arm forward, nozzle/tool tilted diagonally downward for bucket wash
            set_joint(model, data, "lift_stage1_joint", 0.0)
            set_joint(model, data, "lift_stage2_joint", 0.0)
            set_joint(model, data, "arm_joint1", 0.0)
            set_joint(model, data, "arm_joint2", 0.70)
            set_joint(model, data, "arm_joint3", -1.25)
            set_joint(model, data, "arm_joint4", 0.55)
            set_joint(model, data, "arm_joint5", 0.0)
            set_joint(model, data, "arm_joint6", -0.60)
            sync_equality_qpos(model, data)
            mujoco.mj_forward(model, data)
        else:
            # Lock swerve wheels in X-lock pattern for working poses
            if kname in ("work_low_wall", "work_mid_wall", "work_high_6m"):
                x_lock = {"fl": -0.7854, "fr": 0.7854, "rl": 0.7854, "rr": -0.7854}
                for s_i, ang in x_lock.items():
                    set_joint(model, data, f"steer_{s_i}_joint", ang)
            if kname == "work_high_6m":
                # Keep full mast stroke 1.60 + 1.60 and planar-forward arm branch (no mast swing)
                set_joint(model, data, "lift_stage1_joint", 1.60)
                set_joint(model, data, "lift_stage2_joint", 1.60)
                for jn, val in seed.items():
                    set_joint(model, data, jn, val)
                if variant == "spray":
                    # Spray nozzle angled cleanly up toward the Z=5.50~6.00m protruding beam (zero self/beam hit)
                    set_joint(model, data, "arm_joint2", 2.80)
                    set_joint(model, data, "arm_joint3", -0.15)
                    set_joint(model, data, "arm_joint4", -2.65)
                    set_joint(model, data, "arm_joint6", 0.35)
                else:
                    # Sander horizontal normal at top wall right below the beam (X_face=1.55m, disc OD=0.225m)
                    set_joint(model, data, "arm_joint2", 2.80)
                    set_joint(model, data, "arm_joint3", -0.15)
                    set_joint(model, data, "arm_joint4", -2.65)
                    set_joint(model, data, "arm_joint6", 0.0)
                sync_equality_qpos(model, data)
                mujoco.mj_forward(model, data)
            elif kname == "work_low_wall":
                set_joint(model, data, "lift_stage1_joint", 0.0)
                set_joint(model, data, "lift_stage2_joint", 0.0)
                solve_pose_ik(model, data, tcp_name, tpos, tdir, arm_only, seed)
            else:
                solve_pose_ik(model, data, tcp_name, tpos, tdir, lift_and_arm, seed)

        ctrl = make_ctrl_from_qpos()
        kf_lines.append(f'    <key name="{kname}" qpos="{fmt_q(data.qpos)}" ctrl="{fmt_q(ctrl)}"/>')

        tcp_pos = data.site_xpos[site_id].copy()
        tcp_dir = data.site_xmat[site_id].reshape(3, 3)[:, 0].copy()
        pos_err = float(np.linalg.norm(tcp_pos - tpos)) if tpos is not None else 0.0
        ang_err_deg = (
            math.degrees(math.acos(float(np.clip(np.dot(tcp_dir, tdir / np.linalg.norm(tdir)), -1.0, 1.0))))
            if tdir is not None else 0.0
        )
        summary.append({
            "name": kname,
            "base_x": round(float(data.qpos[0]), 3),
            "lift1": round(float(data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "lift_stage1_joint")]]), 4),
            "lift2": round(float(data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "lift_stage2_joint")]]), 4),
            "tcp_pos": [round(float(x), 4) for x in tcp_pos],
            "tcp_dir": [round(float(x), 3) for x in tcp_dir],
            "ik_pos_err_m": round(pos_err, 4),
            "ik_ang_err_deg": round(ang_err_deg, 2),
        })

    kf_lines.append("  </keyframe>")
    return "\n".join(kf_lines), summary


def compute_robot_visual_bbox(model: mujoco.MjModel, data: mujoco.MjData) -> Tuple[np.ndarray, np.ndarray]:
    mujoco.mj_forward(model, data)
    mins, maxs = [], []
    for g_id in range(model.ngeom):
        if model.geom_type[g_id] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        b_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g_id])) or ""
        if b_name.startswith("scene_") or b_name.startswith("paint_station"):
            continue
        m_id = int(model.geom_dataid[g_id])
        v_adr = int(model.mesh_vertadr[m_id])
        v_num = int(model.mesh_vertnum[m_id])
        if v_num <= 0:
            continue
        verts = model.mesh_vert[v_adr:v_adr + v_num]
        w_verts = verts @ data.geom_xmat[g_id].reshape(3, 3).T + data.geom_xpos[g_id]
        mins.append(w_verts.min(axis=0))
        maxs.append(w_verts.max(axis=0))
    return np.min(mins, axis=0), np.max(maxs, axis=0)


def validate_xml(xml_path: Path) -> Dict[str, Any]:
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    robot_mass = sum(
        float(model.body_mass[b])
        for b in range(1, model.nbody)
        if not (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith(("scene_", "paint_station"))
    )
    mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)
    bmin, bmax = compute_robot_visual_bbox(model, data)

    robot_com = np.zeros(3)
    for b in range(1, model.nbody):
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or ""
        if bname.startswith(("scene_", "paint_station")):
            continue
        robot_com += float(model.body_mass[b]) * data.xipos[b]
    robot_com /= robot_mass

    kf_checks = []
    for ki in range(model.nkey):
        kname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_KEY, ki)
        mujoco.mj_resetDataKeyframe(model, data, ki)
        mujoco.mj_forward(model, data)
        init_pen = sum(1 for c in data.contact if c.dist < -0.002)
        nan = False
        max_qacc = 0.0
        for _ in range(500):
            mujoco.mj_step(model, data)
            if not (np.all(np.isfinite(data.qpos)) and np.all(np.isfinite(data.qvel)) and np.all(np.isfinite(data.qacc))):
                nan = True
                break
            max_qacc = max(max_qacc, float(np.max(np.abs(data.qacc))))
        kf_checks.append({
            "name": kname,
            "nan": nan,
            "init_pen": init_pen,
            "max_qacc": round(max_qacc, 2),
            "base_z_end": round(float(data.qpos[2]), 5),
        })

    # Equality coupling sweep test (lift 0 -> 1.60m, spray servo 0 -> 0.85 rad)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    a1 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_lift_stage1")
    a2 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_lift_stage2")
    asrv = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_spray_servo")
    data.ctrl[a1] = 1.60
    data.ctrl[a2] = 1.60
    if asrv >= 0:
        data.ctrl[asrv] = 0.85
    for _ in range(1500):
        mujoco.mj_step(model, data)
    max_eq_lin = 0.0
    max_eq_ang = 0.0
    for eq_i in range(model.neq):
        if model.eq_type[eq_i] != mujoco.mjtEq.mjEQ_JOINT:
            continue
        ename = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_EQUALITY, eq_i) or ""
        j1 = int(model.eq_obj1id[eq_i])
        j2 = int(model.eq_obj2id[eq_i])
        c = model.eq_data[eq_i]
        err = abs(float(data.qpos[model.jnt_qposadr[j1]]) - (c[0] + c[1] * float(data.qpos[model.jnt_qposadr[j2]])))
        if "trigger" in ename:
            max_eq_ang = max(max_eq_ang, err)
        else:
            max_eq_lin = max(max_eq_lin, err)

    joints = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)]
    actuators = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(model.nu)]
    return {
        "file": str(xml_path.relative_to(ASSET_ROOT)),
        "nq": int(model.nq),
        "nv": int(model.nv),
        "nu": int(model.nu),
        "nbody": int(model.nbody),
        "ngeom": int(model.ngeom),
        "neq": int(model.neq),
        "nkey": int(model.nkey),
        "robot_mass_kg": round(robot_mass, 3),
        "robot_com_stowed": [round(float(x), 4) for x in robot_com],
        "stowed_bbox_min": [round(float(x), 4) for x in bmin],
        "stowed_bbox_max": [round(float(x), 4) for x in bmax],
        "stowed_bbox_size": [round(float(x), 4) for x in (bmax - bmin)],
        "max_eq_lin_m": round(max_eq_lin, 6),
        "max_eq_ang_rad": round(max_eq_ang, 6),
        "keyframes": kf_checks,
        "joints": joints,
        "actuators": actuators,
    }


def main() -> int:
    SCENE_DIR.mkdir(parents=True, exist_ok=True)
    INCLUDE_DIR.mkdir(parents=True, exist_ok=True)

    cm = json.loads(CHASSIS_MANIFEST_PATH.read_text(encoding="utf-8"))
    am = json.loads(ARM_MANIFEST_PATH.read_text(encoding="utf-8"))
    known_mats = load_known_materials()
    arm_ranges = [(float(lk["joint_range"][0]), float(lk["joint_range"][1])) for lk in am["arm_links"] if lk.get("joint_name")]

    # 1. Write body includes
    station_body_path = INCLUDE_DIR / "fengtan_station_body.xml"
    station_body_path.write_text(build_station_body_xml(cm, known_mats), encoding="utf-8")

    reports = {}
    for variant in ("spray", "sander"):
        body_path = INCLUDE_DIR / f"fengtan_p320_{variant}_body.xml"
        body_path.write_text(build_robot_body_xml(cm, am, variant, known_mats), encoding="utf-8")

        robot_xml = ROBOT_DIR / f"fengtan_p320_{variant}.xml"
        scene_xml = SCENE_DIR / f"fengtan_{variant}_scene.xml"

        robot_meshes = collect_mesh_assets(cm, am, variant, include_station=False)
        scene_meshes = collect_mesh_assets(cm, am, variant, include_station=True)

        # Pass 1: emit pure robot XML without keyframes so MuJoCo can solve exact IK keyframes
        write_main_xml(
            robot_xml,
            f"fengtan_p320_{variant}",
            "meshes",
            "includes/fengtan_materials.xml",
            f"includes/fengtan_p320_{variant}_body.xml",
            None,
            robot_meshes,
            variant,
            arm_ranges,
        )
        kf_block, kf_summary = compute_keyframes_xml(robot_xml, variant)

        # Pass 2: re-emit pure robot XML and scene XML with exact keyframes
        write_main_xml(
            robot_xml,
            f"fengtan_p320_{variant}",
            "meshes",
            "includes/fengtan_materials.xml",
            f"includes/fengtan_p320_{variant}_body.xml",
            None,
            robot_meshes,
            variant,
            arm_ranges,
            kf_block,
        )
        write_main_xml(
            scene_xml,
            f"fengtan_{variant}_scene",
            "../01_robot_model/meshes",
            "../01_robot_model/includes/fengtan_materials.xml",
            f"../01_robot_model/includes/fengtan_p320_{variant}_body.xml",
            "../01_robot_model/includes/fengtan_station_body.xml",
            scene_meshes,
            variant,
            arm_ranges,
            kf_block,
        )

        print(f"\n=== KEYFRAMES ({variant}) ===")
        for ks in kf_summary:
            print(" ", ks)

        reports[f"robot_{variant}"] = validate_xml(robot_xml)
        reports[f"scene_{variant}"] = validate_xml(scene_xml)

    print("\n=== VALIDATION SUMMARY ===")
    for k, r in reports.items():
        any_nan = any(kf["nan"] for kf in r["keyframes"])
        print(
            f"[{k}] {r['file']}: nq={r['nq']} nv={r['nv']} nu={r['nu']} neq={r['neq']} nkey={r['nkey']} "
            f"robot_mass={r['robot_mass_kg']}kg com={r['robot_com_stowed']} "
            f"stowed_min={r['stowed_bbox_min']} stowed_max={r['stowed_bbox_max']} "
            f"stowed_size={r['stowed_bbox_size']} eq_lin={r['max_eq_lin_m']}m eq_ang={r['max_eq_ang_rad']}rad "
            f"any_nan={any_nan}"
        )
        for kf in r["keyframes"]:
            print(f"    kf {kf['name']:15s} nan={kf['nan']} pen={kf['init_pen']} max_qacc={kf['max_qacc']:8.2f} base_z={kf['base_z_end']:.5f}")
    print("\n[SPRAY JOINTS]", reports["robot_spray"]["joints"])
    print("[SPRAY ACTUATORS]", reports["robot_spray"]["actuators"])
    print("[SANDER JOINTS]", reports["robot_sander"]["joints"])
    print("[SANDER ACTUATORS]", reports["robot_sander"]["actuators"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
