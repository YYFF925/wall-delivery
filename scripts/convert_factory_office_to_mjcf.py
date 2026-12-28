#!/usr/bin/env python3
"""Convert Factory.usd and Office.usd to MuJoCo MJCF assets (handling UsdGeom.Subset).

Outputs:
  - assets/scenes/factory_mjcf/factory_scene.xml
  - assets/scenes/office_mjcf/office_scene.xml
  - outputs/poc/scene_previews/factory_720p.png
  - outputs/poc/scene_previews/office_720p.png
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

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
SRC_DIR = ROOT / "assets" / "scenes" / "factory_office"
PREVIEW_DIR = ROOT / "outputs" / "poc" / "scene_previews"


def _extract_material_tex_and_color(stage: Usd.Stage) -> dict[str, tuple[str | None, list[float]]]:
    mat_info: dict[str, tuple[str | None, list[float]]] = {}
    for prim in stage.Traverse():
        if not prim.IsA(UsdShade.Material):
            continue
        tex_file: str | None = None
        rgba = [0.80, 0.80, 0.80, 1.0]
        for child in Usd.PrimRange(prim):
            if child.IsA(UsdShade.Shader):
                fa = child.GetAttribute("inputs:file")
                if fa and fa.Get():
                    raw = str(fa.Get().path).replace("\\", "/")
                    tex_file = Path(raw).name
                dc = child.GetAttribute("inputs:diffuseColor")
                if dc and dc.Get() is not None:
                    v = dc.Get()
                    rgba = [float(v[0]), float(v[1]), float(v[2]), 1.0]
        mat_info[str(prim.GetPath())] = (tex_file, rgba)
    return mat_info


def _write_obj(
    out_path: Path,
    verts: np.ndarray,
    tris_v: np.ndarray,
    uvs: np.ndarray | None = None,
    tris_uv: np.ndarray | None = None,
) -> None:
    lines: list[str] = [f"# Exported from USD"]
    for v in verts:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")

    has_uv = uvs is not None and tris_uv is not None and len(uvs) > 0
    if has_uv:
        for uv in uvs:
            lines.append(f"vt {float(uv[0]):.6f} {float(uv[1]):.6f}")

    v0 = verts[tris_v[:, 0]]
    v1 = verts[tris_v[:, 1]]
    v2 = verts[tris_v[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(fn, axis=1, keepdims=True)
    norms = np.where(norms < 1e-12, 1.0, norms)
    fn = fn / norms
    for n in fn:
        lines.append(f"vn {n[0]:.6f} {n[1]:.6f} {n[2]:.6f}")

    if has_uv:
        for i in range(len(tris_v)):
            a, b, c = tris_v[i] + 1
            ta, tb, tc = tris_uv[i] + 1
            ni = i + 1
            lines.append(f"f {a}/{ta}/{ni} {b}/{tb}/{ni} {c}/{tc}/{ni}")
    else:
        for i in range(len(tris_v)):
            a, b, c = tris_v[i] + 1
            ni = i + 1
            lines.append(f"f {a}//{ni} {b}//{ni} {c}//{ni}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _triangulate_mesh(mesh: UsdGeom.Mesh) -> tuple[np.ndarray, np.ndarray | None, list[int]]:
    fvc = np.array(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
    fvi = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
    pvapi = UsdGeom.PrimvarsAPI(mesh.GetPrim())
    uv_arr = None
    uv_idx = None
    uv_interp = None
    for pv in pvapi.GetPrimvars():
        if pv.GetPrimvarName().lower() in ("st", "uvmap", "uv"):
            vals = pv.Get()
            if vals is not None and len(vals) > 0:
                uv_arr = np.array(vals, dtype=np.float64)
                idx = pv.GetIndices()
                uv_idx = np.array(idx, dtype=np.int64) if idx is not None and len(idx) > 0 else None
                uv_interp = pv.GetInterpolation()
                break

    tris_v: list[list[int]] = []
    tris_uv: list[list[int]] = []
    tri_face_ids: list[int] = []
    off = 0
    for fi, count in enumerate(fvc):
        c = int(count)
        if c >= 3:
            for k in range(1, c - 1):
                i0, i1, i2 = int(fvi[off]), int(fvi[off + k]), int(fvi[off + k + 1])
                tris_v.append([i0, i1, i2])
                tri_face_ids.append(fi)
                if uv_arr is not None:
                    if uv_interp == "faceVarying":
                        if uv_idx is not None:
                            tris_uv.append([int(uv_idx[off]), int(uv_idx[off + k]), int(uv_idx[off + k + 1])])
                        else:
                            tris_uv.append([off, off + k, off + k + 1])
                    elif uv_interp == "vertex":
                        tris_uv.append([i0, i1, i2])
                    else:
                        tris_uv.append([0, 0, 0])
        off += c

    tv = np.array(tris_v, dtype=np.int64)
    tu = np.array(tris_uv, dtype=np.int64) if (uv_arr is not None and len(tris_uv) == len(tris_v)) else None
    return tv, (uv_arr if tu is not None else None), (tu.tolist() if tu is not None else []), tri_face_ids


def convert_scene(usd_name: str, out_folder_name: str, xml_name: str, tex_prefix: str) -> Path:
    usd_path = SRC_DIR / usd_name
    out_dir = ROOT / "assets" / "scenes" / out_folder_name
    mesh_dir = out_dir / "meshes"
    tex_dir = out_dir / "textures"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    tex_dir.mkdir(parents=True, exist_ok=True)

    for png in sorted((SRC_DIR / "textures").glob(f"{tex_prefix}_*.png")):
        shutil.copy2(png, tex_dir / png.name)

    stage = Usd.Stage.Open(str(usd_path))
    if stage is None:
        raise RuntimeError(f"Failed to open {usd_path}")

    xcache = UsdGeom.XformCache(Usd.TimeCode.Default())
    mat_info = _extract_material_tex_and_color(stage)

    # First compute min Z to ensure floor aligns at Z=0
    min_z = float("inf")
    mesh_prims = [p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
    for prim in mesh_prims:
        pts = np.array(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
        xf = np.array(xcache.GetLocalToWorldTransform(prim), dtype=np.float64)
        pts_w = pts @ xf[:3, :3] + xf[3, :3]
        min_z = min(min_z, float(pts_w[:, 2].min()))
    z_shift = min_z if abs(min_z) > 1e-4 else 0.0

    entries: list[dict[str, object]] = []
    used_textures: dict[str, str] = {}

    for prim in mesh_prims:
        mesh = UsdGeom.Mesh(prim)
        mname = prim.GetName()
        pts = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64)
        xf = np.array(xcache.GetLocalToWorldTransform(prim), dtype=np.float64)
        pts_w = pts @ xf[:3, :3] + xf[3, :3]
        pts_w[:, 2] -= z_shift

        fvc = np.array(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        fvi = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        pvapi = UsdGeom.PrimvarsAPI(prim)
        uv_arr = None
        uv_idx = None
        uv_interp = None
        for pv in pvapi.GetPrimvars():
            if pv.GetPrimvarName().lower() in ("st", "uvmap", "uv"):
                vals = pv.Get()
                if vals is not None and len(vals) > 0:
                    uv_arr = np.array(vals, dtype=np.float64)
                    idx = pv.GetIndices()
                    uv_idx = np.array(idx, dtype=np.int64) if idx is not None and len(idx) > 0 else None
                    uv_interp = pv.GetInterpolation()
                    break

        tris_v_list: list[list[int]] = []
        tris_uv_list: list[list[int]] = []
        tri_face_ids: list[int] = []
        off = 0
        for fi, count in enumerate(fvc):
            c = int(count)
            if c >= 3:
                for k in range(1, c - 1):
                    i0, i1, i2 = int(fvi[off]), int(fvi[off + k]), int(fvi[off + k + 1])
                    tris_v_list.append([i0, i1, i2])
                    tri_face_ids.append(fi)
                    if uv_arr is not None:
                        if uv_interp == "faceVarying":
                            if uv_idx is not None:
                                tris_uv_list.append([int(uv_idx[off]), int(uv_idx[off + k]), int(uv_idx[off + k + 1])])
                            else:
                                tris_uv_list.append([off, off + k, off + k + 1])
                        elif uv_interp == "vertex":
                            tris_uv_list.append([i0, i1, i2])
                        else:
                            tris_uv_list.append([0, 0, 0])
            off += c

        tv_all = np.array(tris_v_list, dtype=np.int64)
        tu_all = np.array(tris_uv_list, dtype=np.int64) if (uv_arr is not None and len(tris_uv_list) == len(tris_v_list)) else None
        fid_all = np.array(tri_face_ids, dtype=np.int64)

        subsets = [c for c in prim.GetChildren() if c.IsA(UsdGeom.Subset)]
        if subsets:
            for sub in subsets:
                sname = f"{mname}_{sub.GetName()}"
                face_indices = set(int(x) for x in UsdGeom.Subset(sub).GetIndicesAttr().Get() or [])
                mask = np.array([int(f) in face_indices for f in fid_all], dtype=bool)
                if not mask.any():
                    continue
                obj_path = mesh_dir / f"{sname}.obj"
                _write_obj(obj_path, pts_w, tv_all[mask], uvs=uv_arr, tris_uv=(tu_all[mask] if tu_all is not None else None))
                mb = UsdShade.MaterialBindingAPI(sub).ComputeBoundMaterial()[0]
                mpath = str(mb.GetPath()) if mb else ""
                tex_file, rgba = mat_info.get(mpath, (None, [0.8, 0.8, 0.8, 1.0]))
                if tex_file:
                    used_textures[tex_file] = Path(tex_file).stem
                entries.append({
                    "name": sname,
                    "obj": f"meshes/{sname}.obj",
                    "tex": tex_file,
                    "rgba": rgba,
                    "tris": int(mask.sum()),
                    "has_uv": tu_all is not None,
                })
        else:
            obj_path = mesh_dir / f"{mname}.obj"
            _write_obj(obj_path, pts_w, tv_all, uvs=uv_arr, tris_uv=tu_all)
            mb = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
            mpath = str(mb.GetPath()) if mb else ""
            tex_file, rgba = mat_info.get(mpath, (None, [0.8, 0.8, 0.8, 1.0]))
            if tex_file:
                used_textures[tex_file] = Path(tex_file).stem
            entries.append({
                "name": mname,
                "obj": f"meshes/{mname}.obj",
                "tex": tex_file,
                "rgba": rgba,
                "tris": len(tv_all),
                "has_uv": tu_all is not None,
            })

    xml_lines = [
        f'<mujoco model="{out_folder_name}">',
        f'  <!-- Converted from {usd_name} (z_shift={z_shift:.4f}m) -->',
        '  <asset>',
    ]
    for tfile, tstem in sorted(used_textures.items()):
        xml_lines.append(f'    <texture name="tex_{tstem}" type="2d" file="textures/{tfile}"/>')

    for e in entries:
        ename = str(e["name"])
        xml_lines.append(f'    <mesh name="scene_{ename}" file="{e["obj"]}" inertia="shell"/>')
        tex = e["tex"]
        if tex and e["has_uv"]:
            tstem = used_textures[str(tex)]
            xml_lines.append(
                f'    <material name="mat_scene_{ename}" texture="tex_{tstem}" '
                f'emission="0.35" specular="0.10" shininess="0.20"/>'
            )
        else:
            r, g, b, a = e["rgba"]
            xml_lines.append(
                f'    <material name="mat_scene_{ename}" rgba="{r:.3f} {g:.3f} {b:.3f} {a:.3f}" '
                f'specular="0.15" shininess="0.20"/>'
            )

    xml_lines.append('  </asset>')
    xml_lines.append('  <worldbody>')
    xml_lines.append('    <geom name="scene_floor_col" type="plane" pos="0 0 0" size="30 30 0.1" group="3" contype="1" conaffinity="1"/>')
    for e in entries:
        ename = str(e["name"])
        xml_lines.append(
            f'    <geom name="vis_scene_{ename}" type="mesh" mesh="scene_{ename}" '
            f'material="mat_scene_{ename}" group="2" contype="0" conaffinity="0"/>'
        )
    xml_lines.append('  </worldbody>')
    xml_lines.append('</mujoco>')

    xml_path = out_dir / xml_name
    xml_path.write_text("\n".join(xml_lines) + "\n", encoding="utf-8")
    print(f"[done] {usd_name} -> {xml_path} ({len(entries)} parts, {len(used_textures)} textures, z_shift={z_shift:.3f})")
    return xml_path


def render_preview(scene_xml: Path, out_png: Path, eye: list[float], target: list[float]) -> None:
    import xml.etree.ElementTree as ET
    import math

    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    spec = mujoco.MjSpec()
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.visual.headlight.ambient[:] = [0.42, 0.42, 0.44]
    spec.visual.headlight.diffuse[:] = [0.55, 0.54, 0.50]
    spec.add_texture(
        name="sky_day",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.86, 0.89, 0.93],
        rgb2=[0.60, 0.65, 0.72],
        width=256,
        height=256,
    )
    scene_dir = scene_xml.parent
    sroot = ET.parse(scene_xml).getroot()
    for t_el in sroot.findall("./asset/texture"):
        spec.add_texture(
            name=t_el.attrib["name"],
            type=mujoco.mjtTexture.mjTEXTURE_2D,
            file=str((scene_dir / t_el.attrib["file"]).resolve()),
        )
    for m_el in sroot.findall("./asset/mesh"):
        mm = spec.add_mesh(name=m_el.attrib["name"], file=str((scene_dir / m_el.attrib["file"]).resolve()))
        mm.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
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

    wb = spec.worldbody
    wb.add_light(name="key", pos=[1.0, 1.0, 6.0], dir=[-0.2, -0.3, -0.9], diffuse=[0.8, 0.78, 0.75], castshadow=True)
    for g_el in sroot.findall("./worldbody/geom"):
        if g_el.attrib["type"] == "mesh":
            wb.add_geom(
                name=g_el.attrib["name"],
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=g_el.attrib["mesh"],
                material=g_el.attrib["material"],
                group=2,
                contype=0,
                conaffinity=0,
            )

    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    renderer = mujoco.Renderer(model, height=720, width=1280)
    eye_v, tgt_v = np.array(eye, dtype=np.float64), np.array(target, dtype=np.float64)
    fwd = tgt_v - eye_v
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = tgt_v
    cam.distance = float(np.linalg.norm(fwd))
    cam.azimuth = math.degrees(math.atan2(fwd[1], fwd[0]))
    cam.elevation = math.degrees(math.atan2(fwd[2], math.hypot(fwd[0], fwd[1])))
    opt = mujoco.MjvOption()
    opt.geomgroup[2] = 1
    opt.geomgroup[3] = 0
    renderer.update_scene(data, camera=cam, scene_option=opt)
    Image.fromarray(renderer.render()).save(out_png)
    renderer.close()
    print(f"[preview] Saved {out_png}")


def main() -> None:
    fac_xml = convert_scene("Factory.usd", "factory_mjcf", "factory_scene.xml", "Factory")
    off_xml = convert_scene("Office.usd", "office_mjcf", "office_scene.xml", "Office")
    render_preview(fac_xml, PREVIEW_DIR / "factory_720p.png", eye=[-3.0, -6.2, 2.4], target=[1.2, 2.5, 1.8])
    render_preview(off_xml, PREVIEW_DIR / "office_720p.png", eye=[-1.6, -3.2, 1.9], target=[0.8, 1.5, 1.3])


if __name__ == "__main__":
    main()
