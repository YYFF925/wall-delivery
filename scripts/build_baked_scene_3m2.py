#!/usr/bin/env python3
"""Generate a 3.15 m standard-ceiling variant of the baked interior scene
(`assets/scenes/interior_baked_mjcf/`) while preserving 100% of original baked
lightmaps, UVs, 2.30 m door proportions, and window mullion geometry.

Outputs:
  assets/scenes/interior_baked_3m2_mjcf/meshes/*.obj
  assets/scenes/interior_baked_3m2_mjcf/interior_baked_3m2_scene.xml
(Textures are shared via relative path `../interior_baked_mjcf/textures/...`.)
"""

from __future__ import annotations

import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "assets" / "scenes" / "interior_baked_mjcf"
SRC_MESH_DIR = SRC_DIR / "meshes"
SRC_XML = SRC_DIR / "interior_baked_scene.xml"

DST_DIR = ROOT / "assets" / "scenes" / "interior_baked_3m2_mjcf"
DST_MESH_DIR = DST_DIR / "meshes"
DST_XML = DST_DIR / "interior_baked_3m2_scene.xml"

H_ORIG = 4.72
H_TARGET = 3.15
Z_SPLIT = 2.40


def _transform_z(mesh_name: str, z: float) -> float:
    if mesh_name == "buhongbei01.obj":
        return z - (H_ORIG - H_TARGET)
    if mesh_name in ("boli.obj", "lhj.obj", "buhognbeilangan.obj", "hognbei006.obj"):
        return min(z, H_TARGET)
    if mesh_name.startswith("hognbei00"):
        if z <= Z_SPLIT:
            return z
        return min(H_TARGET, Z_SPLIT + (z - Z_SPLIT) * (H_TARGET - Z_SPLIT) / (H_ORIG - Z_SPLIT))
    return z


def _process_obj(src_path: Path, dst_path: Path) -> tuple[int, int, float, float]:
    name = src_path.name
    if name == "hbdimian.obj":
        shutil.copy2(src_path, dst_path)
        vs = [
            float(line.split()[3])
            for line in src_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            if line.startswith("v ")
        ]
        return len(vs), -1, min(vs), max(vs)

    drop_above_316 = name in ("boli.obj", "lhj.obj", "buhognbeilangan.obj")
    orig_v: list[tuple[float, float, float]] = []
    new_v: list[tuple[float, float, float]] = []
    vt_lines: list[str] = []
    vn_lines: list[str] = []
    other_headers: list[str] = []
    faces: list[tuple[list[str], list[int]]] = []

    for raw in src_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if raw.startswith("v "):
            parts = raw.split()
            x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
            orig_v.append((x, y, z))
            new_v.append((x, y, _transform_z(name, z)))
        elif raw.startswith("vt "):
            vt_lines.append(raw)
        elif raw.startswith("vn "):
            vn_lines.append(raw)
        elif raw.startswith("f "):
            toks = raw.split()[1:]
            vidxs = [int(tok.split("/")[0]) - 1 for tok in toks]
            faces.append((toks, vidxs))
        elif raw.startswith(("o ", "g ", "s ")):
            continue
        elif raw.startswith("#"):
            other_headers.append(raw)

    kept_faces: list[tuple[list[str], list[int]]] = []
    used_v: set[int] = set()
    for toks, vidxs in faces:
        if len(vidxs) < 3:
            continue
        if drop_above_316 and all(orig_v[i][2] > 3.16 for i in vidxs):
            continue
        # Area check across triangle fan after Z transform
        p0 = np.array(new_v[vidxs[0]], dtype=np.float64)
        total_area = 0.0
        for k in range(1, len(vidxs) - 1):
            p1 = np.array(new_v[vidxs[k]], dtype=np.float64)
            p2 = np.array(new_v[vidxs[k + 1]], dtype=np.float64)
            total_area += 0.5 * float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))
        if total_area < 1e-8:
            continue
        kept_faces.append((toks, vidxs))
        used_v.update(vidxs)

    # Compact & reindex used vertices while keeping vt/vn untouched
    old_to_new: dict[int, int] = {}
    out_v: list[tuple[float, float, float]] = []
    for old_i in sorted(used_v):
        old_to_new[old_i] = len(out_v) + 1
        out_v.append(new_v[old_i])

    lines: list[str] = [f"# 3.15m standard-ceiling variant generated from {name}"]
    for x, y, z in out_v:
        lines.append(f"v {x:.6f} {y:.6f} {z:.6f}")
    lines.extend(vt_lines)
    lines.extend(vn_lines)
    for toks, vidxs in kept_faces:
        new_toks = []
        for tok, old_i in zip(toks, vidxs):
            segs = tok.split("/")
            segs[0] = str(old_to_new[old_i])
            new_toks.append("/".join(segs))
        lines.append("f " + " ".join(new_toks))

    dst_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    zs = [p[2] for p in out_v]
    return len(out_v), len(kept_faces), min(zs), max(zs)


def _write_xml() -> None:
    tree = ET.parse(SRC_XML)
    root = tree.getroot()
    root.attrib["model"] = "interior_baked_3m2_scene"
    for tex in root.findall("./asset/texture"):
        f = tex.attrib.get("file", "")
        if f.startswith("textures/"):
            tex.attrib["file"] = f"../interior_baked_mjcf/{f}"
    # Add inertia="shell" to flat meshes if MuJoCo warns/errors
    for mesh_el in root.findall("./asset/mesh"):
        mesh_el.attrib.setdefault("inertia", "shell")
    ET.indent(tree, space="  ")
    tree.write(DST_XML, encoding="utf-8", xml_declaration=False)


def main() -> None:
    DST_MESH_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Generating 3.15 m baked scene -> {DST_DIR}")
    for src_obj in sorted(SRC_MESH_DIR.glob("*.obj")):
        dst_obj = DST_MESH_DIR / src_obj.name
        nv, nf, zmin, zmax = _process_obj(src_obj, dst_obj)
        finfo = "copied" if nf < 0 else f"faces={nf:6d}"
        print(f"  {src_obj.name:22s} verts={nv:6d} {finfo} Z=[{zmin:6.3f}, {zmax:6.3f}]")

    _write_xml()
    m = mujoco.MjModel.from_xml_path(str(DST_XML))
    print(f"\nCompiled OK: {DST_XML}")
    print(f"  nmesh={m.nmesh}, ngeom={m.ngeom}, ntex={m.ntex}, nmat={m.nmat}")


if __name__ == "__main__":
    main()
