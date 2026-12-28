#!/usr/bin/env python3
"""Convert assets/robots/P320_Max/P320_Max.usd into an articulated MuJoCo MJCF model.

Outputs:
  - assets/robots/P320_Max_mjcf/p320_max.xml
  - assets/robots/P320_Max_mjcf/meshes/*.obj  (merged per (Joint_XX, Material MYY))
  - outputs/poc/p320_max_sanity_720p.png

Coordinate note:
  OpenUSD Gf.Matrix4d uses row-vector convention: p_parent = p_local @ M[:3,:3] + M[3,:3].
  MuJoCo body rotation uses column-vector convention: p_parent = R @ p_local + pos, so R = M[:3,:3].T.
"""

from __future__ import annotations

import math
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
SRC_USD = ROOT / "assets" / "robots" / "P320_Max" / "P320_Max.usd"
OUT_DIR = ROOT / "assets" / "robots" / "P320_Max_mjcf"
OUT_MESH_DIR = OUT_DIR / "meshes"
OUT_XML = OUT_DIR / "p320_max.xml"
SANITY_PNG = ROOT / "outputs" / "poc" / "p320_max_sanity_720p.png"

REF_TIME = Usd.TimeCode(1.0)

# Joint metadata derived from OpenUSD 192-frame time-sample inspection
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


def _linear_to_srgb(c: float) -> float:
    c = max(0.0, min(1.0, float(c)))
    return c ** (1.0 / 2.2)


def _mat_to_pos_quat(m_row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert row-vector 4x4 USD transform matrix to MuJoCo (pos, quat_wxyz)."""
    pos = m_row[3, :3].astype(np.float64)
    R_col = m_row[:3, :3].T.copy().astype(np.float64)
    # Orthonormalize slightly to protect mju_mat2Quat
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
        if prim.IsA(UsdShade.Shader):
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


def _collect_merged_meshes(
    stage: Usd.Stage,
    xcache: UsdGeom.XformCache,
) -> tuple[dict[str, dict[str, tuple[np.ndarray, np.ndarray]]], list[str]]:
    """For each Joint_XX prim, merge direct child Mesh prims grouped by material name."""
    merged: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    asset_mesh_names: list[str] = []

    for prim in stage.Traverse():
        if not (prim.IsA(UsdGeom.Xform) and prim.GetName() in JOINT_DEFS):
            continue
        jname = prim.GetName()
        m_joint_inv = np.linalg.inv(np.array(xcache.GetLocalToWorldTransform(prim), dtype=np.float64))
        by_mat: dict[str, tuple[list[np.ndarray], list[np.ndarray], int]] = defaultdict(lambda: ([], [], 0))

        for child in prim.GetChildren():
            if not child.IsA(UsdGeom.Mesh):
                continue
            # Skip isolated floating black collar (22 cm below Joint_07 with no hose in source USD)
            if jname == "Joint_07" and child.GetName() == "Part_0436":
                print(f"  [skip floating] {jname}/{child.GetName()}")
                continue
            mesh = UsdGeom.Mesh(child)
            pts = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64)
            if len(pts) == 0:
                continue
            m_child = np.array(xcache.GetLocalToWorldTransform(child), dtype=np.float64)
            m_rel = m_child @ m_joint_inv
            pts_l = pts @ m_rel[:3, :3] + m_rel[3, :3]

            fvc = np.array(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
            fvi = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
            tris_list: list[list[int]] = []
            off = 0
            for c in fvc:
                ci = int(c)
                if ci >= 3:
                    for k in range(1, ci - 1):
                        tris_list.append([int(fvi[off]), int(fvi[off + k]), int(fvi[off + k + 1])])
                off += ci
            if not tris_list:
                continue

            mat_binding = UsdShade.MaterialBindingAPI(child).ComputeBoundMaterial()[0]
            mat_name = mat_binding.GetPrim().GetName() if mat_binding else "M03"
            v_list, t_list, v_off = by_mat[mat_name]
            tris_np = np.array(tris_list, dtype=np.int64) + v_off
            v_list.append(pts_l)
            t_list.append(tris_np)
            by_mat[mat_name] = (v_list, t_list, v_off + len(pts_l))

        merged[jname] = {}
        for mat_name, (v_list, t_list, _) in sorted(by_mat.items()):
            verts = np.vstack(v_list)
            tris = np.vstack(t_list)
            v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
            area = 0.5 * float(np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1).sum())
            if area < 1e-6:
                print(f"  [skip tiny] {jname}_{mat_name} area={area:.2e} m^2")
                continue
            mesh_key = f"{jname}_{mat_name}"
            out_obj = OUT_MESH_DIR / f"{mesh_key}.obj"
            _write_obj(out_obj, verts, tris)
            merged[jname][mat_name] = (verts, tris)
            asset_mesh_names.append(mesh_key)

    return merged, asset_mesh_names


def _emit_body_xml(
    prim: Usd.Prim,
    xcache: UsdGeom.XformCache,
    merged: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
    lines: list[str],
    depth: int = 2,
) -> None:
    jname = prim.GetName()
    indent = "  " * depth
    xf = UsdGeom.Xformable(prim)
    m_local = np.array(xf.GetLocalTransformation(REF_TIME), dtype=np.float64)
    pos, quat = _mat_to_pos_quat(m_local)

    jdef = JOINT_DEFS[jname]
    lines.append(
        f'{indent}<body name="{jname}" '
        f'pos="{pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f}" '
        f'quat="{quat[0]:.6f} {quat[1]:.6f} {quat[2]:.6f} {quat[3]:.6f}">'
    )
    if jdef.get("free"):
        # Note: floating_base_joint sits on the outer Z-up `robot_base` wrapper in worldbody,
        # so Joint_00 keeps its +90° X rotation cleanly.
        pass
    else:
        rng_attr = f' range="{jdef["range"]}"' if "range" in jdef else ""
        lines.append(
            f'{indent}  <joint name="{jdef["name"]}" type="{jdef["type"]}" '
            f'axis="{jdef["axis"]}"{rng_attr} damping="{jdef["damping"]}"/>'
        )

    # Emit merged visual geoms
    for mat_name in sorted(merged.get(jname, {}).keys()):
        mesh_key = f"{jname}_{mat_name}"
        lines.append(
            f'{indent}  <geom name="vis_{mesh_key}" class="visual" type="mesh" '
            f'mesh="{mesh_key}" material="{mat_name}"/>'
        )

    # Nominal inertial placeholder (kinematic-driven visualization/data recording)
    lines.append(f'{indent}  <inertial pos="0 0 0" mass="1.0" diaginertia="0.05 0.05 0.05"/>')

    # Attach spray TCP & subtle translucent fan-cone indicator right on the blue nozzle tip (Joint_07_M11)
    if jname == "Joint_07":
        lines.append(f'{indent}  <site name="spray_tcp" pos="-0.362 0.013 0.003" size="0.015" rgba="1 0.2 0.2 0.0"/>')
        # Fan spray cone extending outward along local -X from nozzle tip (controlled live via rgba alpha)
        lines.append(
            f'{indent}  <geom name="vis_spray_fan" class="visual" type="box" '
            f'pos="-0.487 0.013 0.003" size="0.125 0.140 0.006" rgba="0.96 0.98 1.0 0.0"/>'
        )

    for child in prim.GetChildren():
        if child.IsA(UsdGeom.Xform) and child.GetName() in JOINT_DEFS:
            _emit_body_xml(child, xcache, merged, lines, depth + 1)

    lines.append(f"{indent}</body>")


def convert() -> None:
    OUT_MESH_DIR.mkdir(parents=True, exist_ok=True)
    # Clean old OBJs if re-running
    for old in OUT_MESH_DIR.glob("*.obj"):
        old.unlink()

    stage = Usd.Stage.Open(str(SRC_USD))
    if stage is None:
        raise RuntimeError(f"Failed to open {SRC_USD}")

    xcache = UsdGeom.XformCache(REF_TIME)
    mats = _extract_materials(stage)
    merged, asset_mesh_names = _collect_merged_meshes(stage, xcache)
    print(f"[convert] Exported {len(asset_mesh_names)} merged OBJs across {len(merged)} links, {len(mats)} materials")

    lines = [
        '<mujoco model="p320_max_usd">',
        '  <!-- Converted from assets/robots/P320_Max/P320_Max.usd (ref t=1.0, 15 DOF + free base) -->',
        '  <compiler angle="radian" meshdir="meshes" autolimits="true"/>',
        '  <option timestep="0.002" integrator="implicitfast"/>',
        '  <statistic center="0.0 0.0 0.9" extent="2.5"/>',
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

    root_joint = stage.GetPrimAtPath("/P320_Max/Joint_00")
    lines.append('    <body name="robot_base" pos="0 0 0" quat="1 0 0 0">')
    lines.append('      <freejoint name="floating_base_joint"/>')
    lines.append('      <inertial pos="0 0 0" mass="1.0" diaginertia="0.05 0.05 0.05"/>')
    _emit_body_xml(root_joint, xcache, merged, lines, depth=3)
    lines.append('    </body>')

    lines.append('  </worldbody>')
    lines.append('</mujoco>')
    OUT_XML.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[convert] Wrote {OUT_XML}")

    # Validate in MuJoCo & compare Joint_00..15 world positions against OpenUSD
    model = mujoco.MjModel.from_xml_path(str(OUT_XML))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    print(f"[check] nq={model.nq}, nv={model.nv}, njnt={model.njnt}, ngeom={model.ngeom}, nmesh={model.nmesh}, nsite={model.nsite}")

    max_pos_diff = 0.0
    for jname in sorted(JOINT_DEFS.keys()):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, jname)
        mj_pos = data.xpos[bid]
        usd_prim = [p for p in stage.Traverse() if p.GetName() == jname][0]
        usd_pos = np.array(xcache.GetLocalToWorldTransform(usd_prim))[3, :3]
        diff = float(np.linalg.norm(mj_pos - usd_pos))
        max_pos_diff = max(max_pos_diff, diff)
        if jname in ("Joint_00", "Joint_01", "Joint_03", "Joint_07", "Joint_09"):
            print(f"  {jname}: MJ={np.round(mj_pos,4).tolist()} USD={np.round(usd_pos,4).tolist()} diff={diff:.6f}m")
    print(f"[check] Max joint origin discrepancy vs OpenUSD: {max_pos_diff:.6f} m")

    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "spray_tcp")
    print(f"[check] Zero-pose spray_tcp xpos={np.round(data.site_xpos[sid], 4).tolist()}, xmat={np.round(data.site_xmat[sid].reshape(3,3), 3).tolist()}")

    # Print Joint_07 nozzle tip bbox in Joint_07 local coords to double check exact spray_tcp position
    v7 = np.vstack([v for v, _ in merged["Joint_07"].values()])
    print(f"[check] Joint_07 merged local bbox: min={np.round(v7.min(axis=0),4).tolist()} max={np.round(v7.max(axis=0),4).tolist()}")

    # Render sanity check 720p image
    spec = mujoco.MjSpec.from_file(str(OUT_XML))
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.visual.headlight.ambient[:] = [0.38, 0.39, 0.42]
    spec.visual.headlight.diffuse[:] = [0.55, 0.54, 0.50]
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
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, pos=[0, 0, 0], size=[6, 6, 0.1], rgba=[0.76, 0.77, 0.76, 1.0], group=2, contype=0, conaffinity=0)
    wb.add_light(name="key", pos=[-2.0, -2.5, 4.0], dir=[0.4, 0.5, -0.76], diffuse=[0.85, 0.83, 0.78], castshadow=True)
    wb.add_light(name="fill", pos=[2.0, 2.0, 3.0], dir=[-0.4, -0.4, -0.8], diffuse=[0.35, 0.38, 0.42], castshadow=False)
    m_prev = spec.compile()
    d_prev = mujoco.MjData(m_prev)
    mujoco.mj_forward(m_prev, d_prev)
    r = mujoco.Renderer(m_prev, height=720, width=1280)
    eye = np.array([-2.35, -1.85, 1.75])
    tgt = np.array([-0.25, 0.0, 0.92])
    fwd = tgt - eye
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = tgt
    cam.distance = float(np.linalg.norm(fwd))
    cam.azimuth = math.degrees(math.atan2(fwd[1], fwd[0]))
    cam.elevation = math.degrees(math.atan2(fwd[2], math.hypot(fwd[0], fwd[1])))
    opt = mujoco.MjvOption()
    opt.geomgroup[2] = 1
    opt.geomgroup[3] = 0
    r.update_scene(d_prev, camera=cam, scene_option=opt)
    SANITY_PNG.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(r.render()).save(SANITY_PNG)
    r.close()
    print(f"[check] Saved sanity image: {SANITY_PNG}")


if __name__ == "__main__":
    convert()
