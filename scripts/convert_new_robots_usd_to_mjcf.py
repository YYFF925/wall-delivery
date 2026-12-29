#!/usr/bin/env python3
"""Convert Data Dept's new robot USDs into articulated MuJoCo MJCF models.

Converts:
  1. assets/Robot_01_TripleDisc1.usd (ref t=1.0)
     -> assets/robots/Robot_01_TripleDisc_mjcf/robot_01_tripledisc.xml
     -> outputs/poc/robot_01_tripledisc_sanity_720p.png
  2. assets/Robot_03_DualBlade1.usd (ref t=72.0, neutral home pose lift_Y=0.600m, tool_roll R=I)
     -> assets/robots/Robot_03_DualBlade_mjcf/robot_03_dualblade.xml
     -> outputs/poc/robot_03_dualblade_sanity_720p.png

Both robots map their semantic prim names onto the exact Joint_00..Joint_15 schema
used by P320_Max so IK, 11D LeRobot v3.0 state/action, and ConvexHull gates stay unified.
Animated-vertex flexible hoses/clamps at root are skipped; static root chassis meshes
are merged cleanly into Joint_00 (base_link).
"""

from __future__ import annotations

import ctypes
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

_SCRIPTS_DIR = Path(__file__).resolve().parent
_PROD_DIR = _SCRIPTS_DIR / "production"
for _p in (str(_PROD_DIR), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gl_backend

gl_backend.configure_mujoco_gl_env()

import mujoco
import numpy as np
from PIL import Image
try:
    from pxr import Usd, UsdGeom, UsdShade
except ImportError as _exc:
    raise ImportError(
        "Optional dependency 'usd-core' (pxr) is not installed. "
        'Install it with: pip install -e ".[usd]" or uv sync --extra usd'
    ) from _exc

ROOT = Path(__file__).resolve().parent.parent

# Semantic USD prim name -> unified Joint_XX body name & MuJoCo joint spec
PRIM_TO_JOINT: dict[str, str] = {
    "base_link": "Joint_00",
    "lift_joint": "Joint_01",
    "base_rotation_joint": "Joint_02",
    "shoulder_joint": "Joint_03",
    "elbow_joint": "Joint_04",
    "wrist_pitch_joint": "Joint_05",
    "wrist_yaw_joint": "Joint_06",
    "tool_roll_joint": "Joint_07",
    "fl_steer_joint": "Joint_08",
    "fl_wheel_joint": "Joint_09",
    "fr_steer_joint": "Joint_10",
    "fr_wheel_joint": "Joint_11",
    "rl_steer_joint": "Joint_12",
    "rl_wheel_joint": "Joint_13",
    "rr_steer_joint": "Joint_14",
    "rr_wheel_joint": "Joint_15",
}

JOINT_DEFS: dict[str, dict[str, Any]] = {
    "Joint_00": {"free": True},
    "Joint_01": {"name": "lift_joint", "type": "slide", "axis": "0 1 0", "range": "0.0 0.90", "damping": 20.0},
    "Joint_02": {"name": "arm_j1", "type": "hinge", "axis": "0 1 0", "range": "-3.14159 3.14159", "damping": 2.0},
    "Joint_03": {"name": "arm_j2", "type": "hinge", "axis": "0 0 1", "range": "-3.14159 3.14159", "damping": 2.0},
    "Joint_04": {"name": "arm_j3", "type": "hinge", "axis": "0 0 1", "range": "-2.85 2.85", "damping": 1.5},
    "Joint_05": {"name": "arm_j4", "type": "hinge", "axis": "0 0 1", "range": "-3.14159 3.14159", "damping": 1.5},
    "Joint_06": {"name": "arm_j5", "type": "hinge", "axis": "0 1 0", "range": "-3.14159 3.14159", "damping": 1.0},
    "Joint_07": {"name": "arm_j6", "type": "hinge", "axis": "1 0 0", "range": "-3.14159 3.14159", "damping": 1.0},
    "Joint_08": {"name": "steer_1", "type": "hinge", "axis": "0 1 0", "range": "-3.14159 3.14159", "damping": 1.0},
    "Joint_09": {"name": "drive_1", "type": "hinge", "axis": "0 0 1", "damping": 0.2},
    "Joint_10": {"name": "steer_2", "type": "hinge", "axis": "0 1 0", "range": "-3.14159 3.14159", "damping": 1.0},
    "Joint_11": {"name": "drive_2", "type": "hinge", "axis": "0 0 1", "damping": 0.2},
    "Joint_12": {"name": "steer_3", "type": "hinge", "axis": "0 1 0", "range": "-3.14159 3.14159", "damping": 1.0},
    "Joint_13": {"name": "drive_3", "type": "hinge", "axis": "0 0 1", "damping": 0.2},
    "Joint_14": {"name": "steer_4", "type": "hinge", "axis": "0 1 0", "range": "-3.14159 3.14159", "damping": 1.0},
    "Joint_15": {"name": "drive_4", "type": "hinge", "axis": "0 0 1", "damping": 0.2},
}

ROBOT_SPECS = [
    {
        "model_name": "robot_01_tripledisc",
        "src_usd": ROOT / "assets" / "Robot_01_TripleDisc1.usd",
        "out_dir": ROOT / "assets" / "robots" / "Robot_01_TripleDisc_mjcf",
        "xml_name": "robot_01_tripledisc.xml",
        "sanity_png": ROOT / "outputs" / "poc" / "robot_01_tripledisc_sanity_720p.png",
        "ref_time": 1.0,
        "sites": [
            {"name": "spray_tcp", "pos": "-0.411 0.000 0.000", "rgba": "1 0.2 0.2 0.0"},
        ],
        "joint_range_overrides": {"Joint_01": "0.0 1.22"},
        "telescopic_bellows": {
            "target_joint": "Joint_01",
            "material": "EPDM",
            "x_range": (-0.205, 0.155),
            "y_range": (-0.320, 0.320),
            "z_range": (0.150, 0.955),
            "n_pleats": 24,
            "pleat_inset": 0.012,
        },
        "rotor_split": {
            "parent_joint": "Joint_07",
            "body_name": "SandingDiscRotor",
            "joint_name": "disc_spin_joint",
            "offset_x": -0.382,
            "axis": "1 0 0",
            "damping": 0.1,
            "prefixes": (
                "AbrasiveGrain",
                "BackingPad",
                "FoamPad",
                "SandingPad",
                "FloatingDisc",
                "CenterHub",
                "HubFastener",
                "DustPort",
                "IntakeGrille",
                "VacuumWell",
            ),
        },
    },
    {
        "model_name": "robot_03_dualblade",
        "src_usd": ROOT / "assets" / "Robot_03_DualBlade1.usd",
        "out_dir": ROOT / "assets" / "robots" / "Robot_03_DualBlade_mjcf",
        "xml_name": "robot_03_dualblade.xml",
        "sanity_png": ROOT / "outputs" / "poc" / "robot_03_dualblade_sanity_720p.png",
        "ref_time": 72.0,
        "sites": [
            {"name": "spray_tcp", "pos": "-0.349 0.000 0.000", "rgba": "1 0.2 0.2 0.0"},
            {"name": "putty_nozzle_tcp", "pos": "-0.231 -0.184 0.000", "rgba": "0.2 0.8 1.0 0.0"},
        ],
        "joint_range_overrides": {"Joint_01": "0.0 1.24"},
        "telescopic_bellows": {
            "target_joint": "Joint_01",
            "material": "EPDM",
            "x_range": (-0.205, 0.155),
            "y_range": (-0.320, 0.320),
            "z_range": (0.150, 0.955),
            "n_pleats": 24,
            "pleat_inset": 0.012,
        },
    },
]


def _win_short_path(path: Path) -> str:
    abs_p = os.path.abspath(str(path))
    if os.name == "nt":
        buf = ctypes.create_unicode_buffer(1024)
        n = ctypes.windll.kernel32.GetShortPathNameW(abs_p, buf, 1024)
        if n > 0:
            return buf.value
    return abs_p


def _linear_to_srgb(c: float) -> float:
    c = max(0.0, min(1.0, float(c)))
    return c ** (1.0 / 2.2)


def _mat_to_pos_quat(m_row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert row-vector 4x4 USD transform matrix to MuJoCo (pos, quat_wxyz)."""
    pos = m_row[3, :3].astype(np.float64)
    R_col = m_row[:3, :3].T.copy().astype(np.float64)
    u, _, vt = np.linalg.svd(R_col)
    R_col = u @ vt
    if np.linalg.det(R_col) < 0:
        u[:, -1] *= -1
        R_col = u @ vt
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, R_col.reshape(9))
    return pos, quat


def _write_obj(out_path: Path, verts: np.ndarray, tris: np.ndarray) -> None:
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(fn, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    fn = fn / norms

    lines = [f"# Merged OBJ: {out_path.stem}"]
    for v in verts:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
    for n in fn:
        lines.append(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")
    for i, (a, b, c) in enumerate(tris + 1):
        ni = i + 1
        lines.append(f"f {a}//{ni} {b}//{ni} {c}//{ni}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _extract_materials(stage: Usd.Stage) -> dict[str, dict[str, float | list[float]]]:
    mats: dict[str, dict[str, float | list[float]]] = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdShade.Shader):
            continue
        mname = prim.GetParent().GetName()
        dc = prim.GetAttribute("inputs:diffuseColor").Get()
        em = prim.GetAttribute("inputs:emissiveColor").Get()
        met = float(prim.GetAttribute("inputs:metallic").Get() or 0.0)
        rough = float(prim.GetAttribute("inputs:roughness").Get() or 0.4)
        opa = float(prim.GetAttribute("inputs:opacity").Get() or 1.0)
        if dc is not None:
            rgba = [_linear_to_srgb(dc[0]), _linear_to_srgb(dc[1]), _linear_to_srgb(dc[2]), opa]
        else:
            rgba = [0.7, 0.7, 0.7, opa]
        emission = 0.0
        if em is not None:
            em_lum = float(0.2126 * em[0] + 0.7152 * em[1] + 0.0722 * em[2])
            emission = min(0.85, em_lum * 1.4)
        specular = float(np.clip(0.18 + 0.72 * met + 0.25 * (1.0 - rough), 0.1, 0.95))
        shininess = float(np.clip(1.0 - 0.85 * rough, 0.12, 0.92))
        reflectance = float(np.clip(0.22 * met * (1.0 - rough), 0.0, 0.25))
        mats[mname] = {
            "rgba": rgba,
            "specular": specular,
            "shininess": shininess,
            "reflectance": reflectance,
            "emission": emission,
        }
    return mats


def _append_mesh_to_bucket(
    child: Usd.Prim,
    ref_time: Usd.TimeCode,
    xcache: UsdGeom.XformCache,
    m_target_inv: np.ndarray,
    by_mat: dict[str, tuple[list[np.ndarray], list[np.ndarray], int]],
    fallback_mat: str,
    shift_local: np.ndarray | None = None,
) -> bool:
    mesh = UsdGeom.Mesh(child)
    pts_raw = mesh.GetPointsAttr().Get(ref_time)
    if pts_raw is None or len(pts_raw) == 0:
        return False
    pts = np.array(pts_raw, dtype=np.float64)
    m_child = np.array(xcache.GetLocalToWorldTransform(child), dtype=np.float64)
    m_rel = m_child @ m_target_inv
    pts_l = pts @ m_rel[:3, :3] + m_rel[3, :3]
    if shift_local is not None:
        pts_l = pts_l + shift_local

    fvc_raw = mesh.GetFaceVertexCountsAttr().Get(ref_time)
    fvi_raw = mesh.GetFaceVertexIndicesAttr().Get(ref_time)
    if fvc_raw is None or fvi_raw is None:
        return False
    fvc = np.array(fvc_raw, dtype=np.int64)
    fvi = np.array(fvi_raw, dtype=np.int64)
    tris_list: list[list[int]] = []
    off = 0
    for c in fvc:
        ci = int(c)
        if ci >= 3:
            for k in range(1, ci - 1):
                tris_list.append([int(fvi[off]), int(fvi[off + k]), int(fvi[off + k + 1])])
        off += ci
    if not tris_list:
        return False

    mat_binding = UsdShade.MaterialBindingAPI(child).ComputeBoundMaterial()[0]
    mat_name = mat_binding.GetPrim().GetName() if mat_binding else fallback_mat
    v_list, t_list, v_off = by_mat[mat_name]
    tris_np = np.array(tris_list, dtype=np.int64) + v_off
    v_list.append(pts_l)
    t_list.append(tris_np)
    by_mat[mat_name] = (v_list, t_list, v_off + len(pts_l))
    return True


def _build_telescopic_bellows_mesh(
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z_range: tuple[float, float],
    n_pleats: int = 24,
    pleat_inset: float = 0.012,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a closed rectangular accordion-pleated bellows prism in world frame."""
    x0, x1 = float(x_range[0]), float(x_range[1])
    y0, y1 = float(y_range[0]), float(y_range[1])
    z0, z1 = float(z_range[0]), float(z_range[1])
    n_rings = 2 * int(n_pleats) + 1
    zs = np.linspace(z0, z1, n_rings)
    verts: list[list[float]] = []
    for r, zz in enumerate(zs):
        ins = float(pleat_inset) if (r % 2 == 1) else 0.0
        xa, xb = x0 + ins, x1 - ins
        ya, yb = y0 + ins, y1 - ins
        verts.extend([
            [xa, ya, float(zz)],
            [xb, ya, float(zz)],
            [xb, yb, float(zz)],
            [xa, yb, float(zz)],
        ])
    tris: list[list[int]] = []
    for r in range(n_rings - 1):
        b0 = r * 4
        b1 = (r + 1) * 4
        for k in range(4):
            kn = (k + 1) % 4
            tris.append([b0 + k, b0 + kn, b1 + kn])
            tris.append([b0 + k, b1 + kn, b1 + k])
    # Bottom cap (-Z) and top cap (+Z)
    tris.extend([[0, 2, 1], [0, 3, 2]])
    top = (n_rings - 1) * 4
    tris.extend([[top, top + 1, top + 2], [top, top + 2, top + 3]])
    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int64)


def _collect_merged_meshes(
    stage: Usd.Stage,
    xcache: UsdGeom.XformCache,
    ref_time: Usd.TimeCode,
    out_mesh_dir: Path,
    fallback_mat: str,
    rotor_split: dict[str, Any] | None = None,
    telescopic_bellows: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, tuple[np.ndarray, np.ndarray]]], list[str]]:
    """Merge meshes per Joint_XX body, folding static root meshes into Joint_00 and skipping animated hoses."""
    merged: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    asset_mesh_names: list[str] = []
    root = stage.GetDefaultPrim()
    base_prim = root.GetChild("base_link")
    if not base_prim:
        raise RuntimeError(f"Missing base_link under {root.GetPath()}")

    skipped_anim = 0
    folded_root = 0

    def _export_bucket(body_key: str, by_mat: dict[str, tuple[list[np.ndarray], list[np.ndarray], int]]) -> None:
        merged[body_key] = {}
        for mat_name, (v_list, t_list, _) in sorted(by_mat.items()):
            verts = np.vstack(v_list)
            tris = np.vstack(t_list)
            v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
            area = 0.5 * float(np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1).sum())
            if area < 1e-6:
                continue
            mesh_key = f"{body_key}_{mat_name}"
            out_obj = out_mesh_dir / f"{mesh_key}.obj"
            _write_obj(out_obj, verts, tris)
            merged[body_key][mat_name] = (verts, tris)
            asset_mesh_names.append(mesh_key)

    for prim in stage.Traverse():
        pname = prim.GetName()
        if not (prim.IsA(UsdGeom.Xform) and pname in PRIM_TO_JOINT):
            continue
        jname = PRIM_TO_JOINT[pname]
        m_joint_inv = np.linalg.inv(np.array(xcache.GetLocalToWorldTransform(prim), dtype=np.float64))
        by_mat: dict[str, tuple[list[np.ndarray], list[np.ndarray], int]] = defaultdict(lambda: ([], [], 0))
        by_mat_rotor: dict[str, tuple[list[np.ndarray], list[np.ndarray], int]] = defaultdict(lambda: ([], [], 0))
        do_split = rotor_split is not None and jname == rotor_split["parent_joint"]
        rotor_shift = np.array([-float(rotor_split["offset_x"]), 0.0, 0.0], dtype=np.float64) if do_split else None
        rotor_names: list[str] = []
        housing_names: list[str] = []

        for child in prim.GetChildren():
            if not child.IsA(UsdGeom.Mesh):
                continue
            if do_split and child.GetName().startswith(rotor_split["prefixes"]):
                if _append_mesh_to_bucket(child, ref_time, xcache, m_joint_inv, by_mat_rotor, fallback_mat, shift_local=rotor_shift):
                    rotor_names.append(child.GetName())
            else:
                if _append_mesh_to_bucket(child, ref_time, xcache, m_joint_inv, by_mat, fallback_mat):
                    if do_split:
                        housing_names.append(child.GetName())

        # Fold static direct Mesh children of the root prim into Joint_00; skip animated-vertex hoses/clamps
        if jname == "Joint_00":
            for child in root.GetChildren():
                if not child.IsA(UsdGeom.Mesh):
                    continue
                mesh = UsdGeom.Mesh(child)
                if len(mesh.GetPointsAttr().GetTimeSamples()) > 1:
                    skipped_anim += 1
                    continue
                if _append_mesh_to_bucket(child, ref_time, xcache, m_joint_inv, by_mat, fallback_mat):
                    folded_root += 1

        if telescopic_bellows is not None and jname == telescopic_bellows["target_joint"]:
            bw_verts, bw_tris = _build_telescopic_bellows_mesh(
                telescopic_bellows["x_range"],
                telescopic_bellows["y_range"],
                telescopic_bellows["z_range"],
                n_pleats=int(telescopic_bellows.get("n_pleats", 24)),
                pleat_inset=float(telescopic_bellows.get("pleat_inset", 0.012)),
            )
            pts_l = bw_verts @ m_joint_inv[:3, :3] + m_joint_inv[3, :3]
            mat_name = str(telescopic_bellows["material"])
            v_list, t_list, v_off = by_mat[mat_name]
            v_list.append(pts_l)
            t_list.append(bw_tris + v_off)
            by_mat[mat_name] = (v_list, t_list, v_off + len(pts_l))
            print(
                f"  [bellows] Added {telescopic_bellows['n_pleats']}-pleat telescopic column to {jname} "
                f"(mat={mat_name}, world z={telescopic_bellows['z_range']})"
            )

        _export_bucket(jname, by_mat)
        if do_split:
            rbody = rotor_split["body_name"]
            _export_bucket(rbody, by_mat_rotor)
            print(f"  [rotor-split] {rbody}: {len(rotor_names)} meshes -> {rotor_names}")
            print(f"  [rotor-split] {jname} stationary housing: {len(housing_names)} meshes")

    print(f"  [root-meshes] folded_static={folded_root}, skipped_animated_hoses={skipped_anim}")
    return merged, asset_mesh_names


def _emit_body_xml(
    prim: Usd.Prim,
    ref_time: Usd.TimeCode,
    merged: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
    sites: list[dict[str, str]],
    lines: list[str],
    depth: int = 3,
    rotor_split: dict[str, Any] | None = None,
    joint_range_overrides: dict[str, str] | None = None,
) -> None:
    pname = prim.GetName()
    jname = PRIM_TO_JOINT[pname]
    indent = "  " * depth
    xf = UsdGeom.Xformable(prim)
    m_local = np.array(xf.GetLocalTransformation(ref_time), dtype=np.float64)
    pos, quat = _mat_to_pos_quat(m_local)

    jdef = JOINT_DEFS[jname]
    lines.append(
        f'{indent}<body name="{jname}" '
        f'pos="{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}" '
        f'quat="{quat[0]:.6f} {quat[1]:.6f} {quat[2]:.6f} {quat[3]:.6f}">'
    )
    if not jdef.get("free"):
        rng = (joint_range_overrides or {}).get(jname, jdef.get("range"))
        rng_attr = f' range="{rng}"' if rng else ""
        lines.append(
            f'{indent}  <joint name="{jdef["name"]}" type="{jdef["type"]}" '
            f'axis="{jdef["axis"]}"{rng_attr} damping="{jdef["damping"]}"/>'
        )

    for mat_name in sorted(merged.get(jname, {}).keys()):
        mesh_key = f"{jname}_{mat_name}"
        lines.append(
            f'{indent}  <geom name="vis_{mesh_key}" class="visual" type="mesh" '
            f'mesh="{mesh_key}" material="{mat_name}"/>'
        )

    lines.append(f'{indent}  <inertial pos="0 0 0" mass="1.0" diaginertia="0.05 0.05 0.05"/>')

    if jname == "Joint_07":
        for s in sites:
            lines.append(
                f'{indent}  <site name="{s["name"]}" pos="{s["pos"]}" size="0.015" rgba="{s["rgba"]}"/>'
            )

    if rotor_split is not None and jname == rotor_split["parent_joint"]:
        rbody = rotor_split["body_name"]
        ox = float(rotor_split["offset_x"])
        lines.append(f'{indent}  <body name="{rbody}" pos="{ox:.6f} 0.000000 0.000000" quat="1 0 0 0">')
        lines.append(
            f'{indent}    <joint name="{rotor_split["joint_name"]}" type="hinge" '
            f'axis="{rotor_split["axis"]}" damping="{rotor_split["damping"]}"/>'
        )
        for mat_name in sorted(merged.get(rbody, {}).keys()):
            mesh_key = f"{rbody}_{mat_name}"
            lines.append(
                f'{indent}    <geom name="vis_{mesh_key}" class="visual" type="mesh" '
                f'mesh="{mesh_key}" material="{mat_name}"/>'
            )
        lines.append(f'{indent}    <inertial pos="0 0 0" mass="0.5" diaginertia="0.02 0.02 0.02"/>')
        lines.append(f'{indent}  </body>')

    for child in prim.GetChildren():
        if child.IsA(UsdGeom.Xform) and child.GetName() in PRIM_TO_JOINT:
            _emit_body_xml(
                child, ref_time, merged, sites, lines, depth + 1,
                rotor_split=rotor_split, joint_range_overrides=joint_range_overrides,
            )

    lines.append(f"{indent}</body>")


def _render_sanity_sheet(xml_path: Path, out_png: Path, title: str) -> None:
    spec = mujoco.MjSpec.from_file(str(xml_path))
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.visual.headlight.ambient[:] = [0.40, 0.41, 0.44]
    spec.visual.headlight.diffuse[:] = [0.58, 0.56, 0.52]
    spec.visual.quality.shadowsize = 2048
    spec.add_texture(
        name="sky_s",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.88, 0.90, 0.94],
        rgb2=[0.66, 0.70, 0.76],
        width=256,
        height=256,
    )
    wb = spec.worldbody
    wb.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        pos=[0, 0, 0],
        size=[6, 6, 0.1],
        rgba=[0.74, 0.75, 0.74, 1.0],
        group=2,
        contype=0,
        conaffinity=0,
    )
    wb.add_light(name="key", pos=[-2.2, -2.6, 4.2], dir=[0.4, 0.5, -0.76], diffuse=[0.86, 0.84, 0.79], castshadow=True)
    wb.add_light(name="fill", pos=[2.2, 2.2, 3.2], dir=[-0.4, -0.4, -0.8], diffuse=[0.42, 0.44, 0.48], castshadow=False)
    m_prev = spec.compile()
    d_prev = mujoco.MjData(m_prev)
    mujoco.mj_forward(m_prev, d_prev)

    # Render 2x2 multi-angle sanity sheet (Front-3/4, Tool Close-Up, Rear-3/4, Side)
    views = [
        (np.array([-2.35, -1.85, 1.65]), np.array([-0.25, 0.0, 0.92])),
        (np.array([-1.95, -0.78, 1.15]), np.array([-1.05, 0.0, 0.98])),
        (np.array([2.15, 1.65, 1.55]), np.array([-0.15, 0.0, 0.92])),
        (np.array([-0.25, -2.65, 1.15]), np.array([-0.25, 0.0, 0.92])),
    ]
    tw, th = 640, 360
    r = mujoco.Renderer(m_prev, height=th, width=tw)
    opt = mujoco.MjvOption()
    opt.geomgroup[2] = 1
    opt.geomgroup[3] = 0
    canvas = Image.new("RGB", (1280, 720), (24, 26, 30))
    for i, (eye, tgt) in enumerate(views):
        fwd = tgt - eye
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = tgt
        cam.distance = float(np.linalg.norm(fwd))
        cam.azimuth = math.degrees(math.atan2(fwd[1], fwd[0]))
        cam.elevation = math.degrees(math.atan2(fwd[2], math.hypot(fwd[0], fwd[1])))
        r.update_scene(d_prev, camera=cam, scene_option=opt)
        img = Image.fromarray(r.render())
        row, col = divmod(i, 2)
        canvas.paste(img, (col * tw, row * th))
    r.close()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    print(f"  [sanity] Saved 720p 2x2 multi-angle sheet for {title}: {out_png}")


def convert_one(spec: dict[str, Any]) -> None:
    src_usd: Path = spec["src_usd"]
    out_dir: Path = spec["out_dir"]
    out_mesh_dir = out_dir / "meshes"
    out_xml = out_dir / spec["xml_name"]
    ref_time = Usd.TimeCode(float(spec["ref_time"]))

    print("=" * 72)
    print(f"[convert] {src_usd.name} (ref_time={spec['ref_time']}) -> {out_xml}")
    out_mesh_dir.mkdir(parents=True, exist_ok=True)
    for old in out_mesh_dir.glob("*.obj"):
        old.unlink()

    stage = Usd.Stage.Open(_win_short_path(src_usd))
    if stage is None:
        raise RuntimeError(f"Failed to open {src_usd}")

    xcache = UsdGeom.XformCache(ref_time)
    mats = _extract_materials(stage)
    fallback_mat = sorted(mats.keys())[0] if mats else "MatDefault"
    if not mats:
        mats[fallback_mat] = {"rgba": [0.7, 0.7, 0.7, 1.0], "specular": 0.4, "shininess": 0.5, "reflectance": 0.0, "emission": 0.0}
    rotor_split = spec.get("rotor_split")
    telescopic_bellows = spec.get("telescopic_bellows")
    joint_range_overrides = spec.get("joint_range_overrides")
    merged, asset_mesh_names = _collect_merged_meshes(
        stage, xcache, ref_time, out_mesh_dir, fallback_mat,
        rotor_split=rotor_split, telescopic_bellows=telescopic_bellows,
    )
    disk_mb = sum(p.stat().st_size for p in out_mesh_dir.glob("*.obj")) / (1024 * 1024)
    print(f"  [convert] Exported {len(asset_mesh_names)} merged OBJs ({disk_mb:.2f} MB), {len(mats)} materials")

    lines = [
        f'<mujoco model="{spec["model_name"]}">',
        f'  <!-- Converted from assets/{src_usd.name} (ref t={spec["ref_time"]}, 15 DOF + free base) -->',
        '  <compiler angle="radian" meshdir="meshes" autolimits="true"/>',
        '  <option timestep="0.002" integrator="implicitfast"/>',
        '  <statistic center="-0.25 0.0 0.9" extent="2.5"/>',
        '  <default>',
        '    <default class="visual">',
        '      <geom group="2" contype="0" conaffinity="0" density="0"/>',
        '    </default>',
        '  </default>',
        '  <asset>',
    ]
    for mname, mp in sorted(mats.items()):
        r, g, b, a = mp["rgba"]
        lines.append(
            f'    <material name="{mname}" rgba="{r:.4f} {g:.4f} {b:.4f} {a:.4f}" '
            f'specular="{mp["specular"]:.3f}" shininess="{mp["shininess"]:.3f}" '
            f'reflectance="{mp["reflectance"]:.3f}" emission="{mp["emission"]:.3f}"/>'
        )
    for mk in sorted(asset_mesh_names):
        lines.append(f'    <mesh name="{mk}" file="{mk}.obj" inertia="shell"/>')
    lines.append('  </asset>')
    lines.append('  <worldbody>')

    root = stage.GetDefaultPrim()
    base_prim = root.GetChild("base_link")
    lines.append('    <body name="robot_base" pos="0 0 0" quat="1 0 0 0">')
    lines.append('      <freejoint name="floating_base_joint"/>')
    lines.append('      <inertial pos="0 0 0" mass="1.0" diaginertia="0.05 0.05 0.05"/>')
    _emit_body_xml(
        base_prim, ref_time, merged, spec["sites"], lines, depth=3,
        rotor_split=rotor_split, joint_range_overrides=joint_range_overrides,
    )
    lines.append('    </body>')
    lines.append('  </worldbody>')
    lines.append('</mujoco>')
    out_xml.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Validate in MuJoCo & compare all 16 joint origins against OpenUSD
    model = mujoco.MjModel.from_xml_path(str(out_xml))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    print(f"  [check] nq={model.nq}, nv={model.nv}, njnt={model.njnt}, ngeom={model.ngeom}, nmesh={model.nmesh}, nsite={model.nsite}")

    max_diff = 0.0
    for pname, jname in PRIM_TO_JOINT.items():
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, jname)
        mj_pos = data.xpos[bid]
        usd_prim = [p for p in stage.Traverse() if p.GetName() == pname][0]
        usd_pos = np.array(xcache.GetLocalToWorldTransform(usd_prim))[3, :3]
        diff = float(np.linalg.norm(mj_pos - usd_pos))
        max_diff = max(max_diff, diff)
    print(f"  [check] Max joint origin discrepancy vs OpenUSD: {max_diff:.6f} m")
    if max_diff > 0.001:
        raise RuntimeError(f"Joint discrepancy too large ({max_diff:.6f} m) for {src_usd.name}!")

    for s in spec["sites"]:
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, s["name"])
        print(f"  [site] {s['name']}: xpos={np.round(data.site_xpos[sid], 4).tolist()}")

    # Print Joint_00, Joint_01, Joint_07 (and SandingDiscRotor if present) world bboxes
    bbox_bodies = ["Joint_00", "Joint_01", "Joint_07"]
    if rotor_split is not None:
        bbox_bodies.append(rotor_split["body_name"])
    for bn in bbox_bodies:
        verts_w = []
        for g in range(model.ngeom):
            if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[g])) != bn:
                continue
            mid = int(model.geom_dataid[g])
            if mid < 0:
                continue
            va, vn = int(model.mesh_vertadr[mid]), int(model.mesh_vertnum[mid])
            lv = model.mesh_vert[va : va + vn]
            wv = lv @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
            verts_w.append(wv)
        if verts_w:
            va_all = np.vstack(verts_w)
            print(
                f"  [bbox] {bn}: min={np.round(va_all.min(axis=0), 4).tolist()} "
                f"max={np.round(va_all.max(axis=0), 4).tolist()} "
                f"size={np.round(va_all.max(axis=0) - va_all.min(axis=0), 4).tolist()}"
            )

    if rotor_split is not None:
        rj_name = rotor_split["joint_name"]
        rbody = rotor_split["body_name"]
        pbody = rotor_split["parent_joint"]
        rj_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, rj_name)
        if rj_id < 0:
            raise RuntimeError(f"Missing rotor joint {rj_name}!")
        rj_qadr = int(model.jnt_qposadr[rj_id])
        d0 = mujoco.MjData(model)
        d1 = mujoco.MjData(model)
        d1.qpos[rj_qadr] = 1.5
        mujoco.mj_forward(model, d0)
        mujoco.mj_forward(model, d1)
        p_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, pbody)
        r_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, rbody)
        housing_pos_diff = float(np.linalg.norm(d1.xpos[p_bid] - d0.xpos[p_bid]))
        housing_rot_diff = float(np.max(np.abs(d1.xmat[p_bid] - d0.xmat[p_bid])))
        rotor_rot_diff = float(np.max(np.abs(d1.xmat[r_bid] - d0.xmat[r_bid])))
        print(
            f"  [rotor-check] {rj_name} @ 1.5rad -> "
            f"{pbody} pos_diff={housing_pos_diff:.6f}m rot_diff={housing_rot_diff:.6f}, "
            f"{rbody} rot_diff={rotor_rot_diff:.4f}"
        )
        if housing_pos_diff > 1e-9 or housing_rot_diff > 1e-9 or rotor_rot_diff < 0.5:
            raise RuntimeError("Rotor split kinematics check failed!")

    _render_sanity_sheet(out_xml, spec["sanity_png"], spec["model_name"])


def main() -> None:
    for spec in ROBOT_SPECS:
        convert_one(spec)
    print("\n[DONE] Both new robots converted and validated.")


if __name__ == "__main__":
    main()
