#!/usr/bin/env python3
"""Convert assets/scenes/interior_baked/无标题.usdc to MuJoCo MJCF + OBJ + textures.

Preserves:
  - World-space vertex transforms (shifted so floor Z = 0.00 m, subtracting 4.90 m)
  - faceVarying UVMap coordinates (fan-triangulated cleanly)
  - All 8 *_CompleteMap.png baked textures
  - Distinct visual materials for smoked glass (boli), silver mullions (lhj),
    graphite rails (buhognbeilangan), and porcelain caps (buhongbei01)
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
try:
    from pxr import Usd, UsdGeom, UsdShade
except ImportError as _exc:
    raise ImportError(
        "Optional dependency 'usd-core' (pxr) is not installed. "
        'Install it with: pip install -e ".[usd]" or uv sync --extra usd'
    ) from _exc

ROOT = Path(__file__).resolve().parent.parent
SRC_USD = ROOT / "assets" / "scenes" / "interior_baked" / "无标题.usdc"
SRC_TEX_DIR = ROOT / "assets" / "scenes" / "interior_baked" / "textures"

OUT_DIR = ROOT / "assets" / "scenes" / "interior_baked_mjcf"
OUT_MESH_DIR = OUT_DIR / "meshes"
OUT_TEX_DIR = OUT_DIR / "textures"
OUT_XML = OUT_DIR / "interior_baked_scene.xml"

FLOOR_Z_OFFSET = 4.90  # Shift so hbdimian floor top aligns at Z = 0.00 m


def _write_obj(
    out_path: Path,
    verts: np.ndarray,
    tris_v: np.ndarray,
    uvs: np.ndarray | None = None,
    tris_uv: np.ndarray | None = None,
    flip_v: bool = False,
) -> None:
    """Write a triangulated Wavefront OBJ with optional per-corner UVs and flat normals."""
    lines: list[str] = [f"# Exported from {SRC_USD.name} (Z offset = -{FLOOR_Z_OFFSET:.2f}m)"]
    for v in verts:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")

    has_uv = uvs is not None and tris_uv is not None and len(uvs) > 0
    if has_uv:
        for uv in uvs:
            u = float(uv[0])
            vv = (1.0 - float(uv[1])) if flip_v else float(uv[1])
            lines.append(f"vt {u:.6f} {vv:.6f}")

    # Compute face normals for crisp architectural shading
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


def _extract_texture_map(stage: Usd.Stage) -> dict[str, str]:
    """Return mapping: material_prim_path -> texture_filename (relative)."""
    mat_to_tex: dict[str, str] = {}
    for prim in stage.Traverse():
        if prim.IsA(UsdShade.Shader):
            file_attr = prim.GetAttribute("inputs:file")
            if file_attr and file_attr.Get():
                raw = str(file_attr.Get().path).replace("\\", "/")
                fname = Path(raw).name
                # Walk up to Material prim
                cur = prim.GetParent()
                while cur and cur.IsValid() and not cur.IsA(UsdShade.Material):
                    cur = cur.GetParent()
                if cur and cur.IsValid():
                    mat_to_tex[str(cur.GetPath())] = fname
    return mat_to_tex


def convert(flip_v: bool = False) -> None:
    OUT_MESH_DIR.mkdir(parents=True, exist_ok=True)
    OUT_TEX_DIR.mkdir(parents=True, exist_ok=True)

    # Copy all textures
    for png in sorted(SRC_TEX_DIR.glob("*.png")):
        shutil.copy2(png, OUT_TEX_DIR / png.name)

    stage = Usd.Stage.Open(str(SRC_USD))
    if stage is None:
        raise RuntimeError(f"Failed to open {SRC_USD}")

    xcache = UsdGeom.XformCache(Usd.TimeCode.Default())
    mat_to_tex = _extract_texture_map(stage)

    mesh_entries: list[dict[str, object]] = []

    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        name = prim.GetName()
        pts = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64)
        xf = np.array(xcache.GetLocalToWorldTransform(prim), dtype=np.float64)
        pts_w = pts @ xf[:3, :3] + xf[3, :3]
        pts_w[:, 2] -= FLOOR_Z_OFFSET

        fvc = np.array(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        fvi = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)

        # Look for UVMap primvar
        pvapi = UsdGeom.PrimvarsAPI(prim)
        uv_arr = None
        uv_idx = None
        uv_interp = None
        for pv in pvapi.GetPrimvars():
            if pv.GetPrimvarName().lower() in ("uvmap", "st", "uv"):
                vals = pv.Get()
                if vals is not None and len(vals) > 0:
                    uv_arr = np.array(vals, dtype=np.float64)
                    idx = pv.GetIndices()
                    uv_idx = np.array(idx, dtype=np.int64) if idx is not None and len(idx) > 0 else None
                    uv_interp = pv.GetInterpolation()
                    break

        tris_v: list[list[int]] = []
        tris_uv: list[list[int]] = []
        off = 0
        for count in fvc:
            c = int(count)
            if c >= 3:
                for k in range(1, c - 1):
                    i0, i1, i2 = int(fvi[off]), int(fvi[off + k]), int(fvi[off + k + 1])
                    tris_v.append([i0, i1, i2])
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

        tris_v_np = np.array(tris_v, dtype=np.int64)
        tris_uv_np = np.array(tris_uv, dtype=np.int64) if (uv_arr is not None and len(tris_uv) == len(tris_v)) else None

        obj_path = OUT_MESH_DIR / f"{name}.obj"
        _write_obj(obj_path, pts_w, tris_v_np, uvs=uv_arr, tris_uv=tris_uv_np, flip_v=flip_v)

        mat_binding = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        mat_path = str(mat_binding.GetPath()) if mat_binding else ""
        tex_file = mat_to_tex.get(mat_path)

        mesh_entries.append({
            "name": name,
            "obj": f"meshes/{name}.obj",
            "tex": f"textures/{tex_file}" if tex_file else None,
            "tris": len(tris_v_np),
            "has_uv": tris_uv_np is not None,
        })
        print(f"  [obj] {name:18s} tris={len(tris_v_np):6d} uv={tris_uv_np is not None!s:5s} tex={tex_file}")

    # Write MuJoCo XML scene snippet
    xml_lines = [
        '<mujoco model="interior_baked_scene">',
        '  <!-- Converted from assets/scenes/interior_baked/无标题.usdc (Z shifted by -4.90m so floor = Z=0) -->',
        '  <asset>',
    ]

    # Add textures and materials
    for e in sorted(mesh_entries, key=lambda x: str(x["name"])):
        name = str(e["name"])
        tex = e["tex"]
        xml_lines.append(f'    <mesh name="scene_{name}" file="{e["obj"]}"/>')
        if tex and e["has_uv"]:
            xml_lines.append(f'    <texture name="tex_{name}" type="2d" file="{tex}"/>')
            # CompleteMap already has baked GI lighting; moderate emission preserves warm V-Ray look
            if name == "hbdimian":
                xml_lines.append(
                    f'    <material name="mat_scene_{name}" texture="tex_{name}" '
                    f'emission="0.48" specular="0.18" shininess="0.35" reflectance="0.06"/>'
                )
            else:
                xml_lines.append(
                    f'    <material name="mat_scene_{name}" texture="tex_{name}" '
                    f'emission="0.58" specular="0.06" shininess="0.12" reflectance="0.0"/>'
                )
        elif name == "boli":
            xml_lines.append(
                '    <material name="mat_scene_boli" rgba="0.16 0.22 0.26 0.30" '
                'specular="0.80" shininess="0.85" reflectance="0.18"/>'
            )
        elif name == "lhj":
            xml_lines.append(
                '    <material name="mat_scene_lhj" rgba="0.72 0.75 0.78 1.0" '
                'specular="0.65" shininess="0.60" reflectance="0.12"/>'
            )
        elif name == "buhognbeilangan":
            xml_lines.append(
                '    <material name="mat_scene_buhognbeilangan" rgba="0.22 0.24 0.27 1.0" '
                'specular="0.42" shininess="0.42"/>'
            )
        elif name == "buhongbei01":
            xml_lines.append(
                '    <material name="mat_scene_buhongbei01" rgba="0.86 0.86 0.85 1.0" '
                'specular="0.15" shininess="0.20"/>'
            )
        else:
            xml_lines.append(
                f'    <material name="mat_scene_{name}" rgba="0.80 0.80 0.80 1.0" specular="0.15"/>'
            )

    xml_lines.append('  </asset>')
    xml_lines.append('  <worldbody>')
    xml_lines.append('    <!-- Invisible collision floor at Z = 0 -->')
    xml_lines.append('    <geom name="scene_floor_col" type="plane" pos="10 8 0" size="80 50 0.1" group="3" contype="1" conaffinity="1"/>')

    # Render opaque meshes first, transparent glass (boli) last for proper alpha blending
    ordered = sorted(mesh_entries, key=lambda x: (1 if x["name"] == "boli" else 0, str(x["name"])))
    for e in ordered:
        name = str(e["name"])
        xml_lines.append(
            f'    <geom name="vis_scene_{name}" type="mesh" mesh="scene_{name}" '
            f'material="mat_scene_{name}" group="2" contype="0" conaffinity="0"/>'
        )
    xml_lines.append('  </worldbody>')
    xml_lines.append('</mujoco>')

    OUT_XML.write_text("\n".join(xml_lines) + "\n", encoding="utf-8")
    print(f"[done] Wrote {OUT_XML} (flip_v={flip_v})")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--flip-v", action="store_true", help="Flip V coordinate (1 - v)")
    args = parser.parse_args()
    convert(flip_v=args.flip_v)
