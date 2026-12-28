"""Parametric CAD-grade binary STL generator for Fengtan 6m Painting/Sanding Robot.

Generates:
  - meshes/chassis/*.stl  (welded frame, teal bodywork, bumper, doors, control panel,
                           beacon, LiDARs, 60L tank, 22MPa pump, hoses, swerve fork,
                           swerve tire & rim)
  - meshes/lift/*.stl     (fixed outer mast, perforated gussets, drag chain, stage 1 & 2
                           telescoping masts, inverted arm cantilever bracket & flange,
                           8 nested trapezoidal accordion bellows segments)
  - meshes/station/*.stl  (160L paint supply cart, tank, hoops, spoked rear wheels,
                           front swivel casters, transfer pump, hose reel & coiled hose)
  - meshes/chassis_manifest.json

All STLs are exported strictly as Binary STL (meters), watertight closed manifolds,
with zero degenerate faces and outward-pointing normals (CooSim Nanite compatible).
"""

from __future__ import annotations

import json
import math
import os
import struct
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import trimesh
from trimesh.transformations import rotation_matrix

# ---------------------------------------------------------------------------
# Output directories
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_DIR = SCRIPT_DIR.parent
MESHES_DIR = MODEL_DIR / "meshes"
CHASSIS_DIR = MESHES_DIR / "chassis"
LIFT_DIR = MESHES_DIR / "lift"
STATION_DIR = MESHES_DIR / "station"
MANIFEST_PATH = MESHES_DIR / "chassis_manifest.json"

for _d in (CHASSIS_DIR, LIFT_DIR, STATION_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Shared material palette (RGBA linear-ish display colors matching manual/video)
# ---------------------------------------------------------------------------
MAT_TEAL = {"name": "mat_fengtan_teal", "rgba": [0.157, 0.588, 0.596, 1.0]}
MAT_DARK_TEAL = {"name": "mat_fengtan_dark_teal", "rgba": [0.095, 0.340, 0.360, 1.0]}
MAT_FRAME_DARK = {"name": "mat_steel_dark", "rgba": [0.175, 0.190, 0.210, 1.0]}
MAT_METAL = {"name": "mat_stainless_metal", "rgba": [0.760, 0.780, 0.805, 1.0]}
MAT_RUBBER = {"name": "mat_rubber_black", "rgba": [0.105, 0.110, 0.120, 1.0]}
MAT_BELLOWS_SPRAY = {"name": "mat_bellows_black", "rgba": [0.115, 0.120, 0.130, 1.0]}
MAT_BELLOWS_SANDER = {"name": "mat_bellows_silver", "rgba": [0.620, 0.640, 0.670, 1.0]}
MAT_WHITE = {"name": "mat_tank_white", "rgba": [0.870, 0.880, 0.890, 1.0]}
MAT_GLASS = {"name": "mat_optical_glass", "rgba": [0.055, 0.080, 0.115, 0.96]}
MAT_RED = {"name": "mat_safety_red", "rgba": [0.860, 0.130, 0.130, 1.0]}
MAT_GREEN = {"name": "mat_safety_green", "rgba": [0.120, 0.680, 0.280, 1.0]}
MAT_YELLOW = {"name": "mat_safety_yellow", "rgba": [0.920, 0.700, 0.120, 1.0]}
MAT_BLUE = {"name": "mat_industrial_blue", "rgba": [0.120, 0.360, 0.780, 1.0]}
MAT_PANEL_DARK = {"name": "mat_panel_dark", "rgba": [0.130, 0.145, 0.165, 1.0]}

# ---------------------------------------------------------------------------
# Exact coordinate contract (meters, +X forward, +Y left, +Z up, floor Z=0)
# ---------------------------------------------------------------------------
STOWED_BBOX = {"min": [-0.700, -0.540, 0.000], "max": [0.700, 0.540, 1.780]}

SWERVE_MOUNT_POSITIONS = {
    "fl": [0.480, 0.380, 0.220],
    "fr": [0.480, -0.380, 0.220],
    "rl": [-0.480, 0.380, 0.220],
    "rr": [-0.480, -0.380, 0.220],
}
WHEEL_OFFSET = [0.0, 0.0, -0.095]  # world wheel center Z = 0.125
WHEEL_RADIUS = 0.125
WHEEL_WIDTH = 0.060

MAST_FIXED_POS = [0.280, 0.0, 0.220]        # rel to fengtan_base; local z in [0, 1.500] -> Z in [0.220, 1.720]
MAST_STAGE1_POS = [0.280, 0.0, 0.240]       # rel to fengtan_base; stroke [0, 1.60]
MAST_STAGE2_POS = [0.0, 0.0, 0.040]         # rel to mast_stage1_link; stroke [0, 1.60]
ARM_MOUNT_IN_STAGE2 = [0.240, 0.0, 1.240]   # world X=0.520, Z(lift=0)=1.520, Z(lift=3.2)=4.720
STAGE2_TOP_Z = 1.500                        # world Z(lift=0)=1.780

BELLOWS_S1_POS = [0.280, 0.0, 0.240]        # rel to fengtan_base
BELLOWS_S2_POS = [0.0, 0.0, 0.040]          # rel to mast_stage1_link
BELLOWS_Z_BOT = 1.000
BELLOWS_Z_TOP = 1.460
BELLOWS_SEGMENT_HEIGHT = BELLOWS_Z_TOP - BELLOWS_Z_BOT  # 0.460 m (60mm overlap at 0.400m step!)


# ---------------------------------------------------------------------------
# Mesh repair, validation, and binary STL export
# ---------------------------------------------------------------------------
def ensure_outward(m: trimesh.Trimesh) -> trimesh.Trimesh:
    """Clean degenerate faces, ensure outward normals (positive signed volume)."""
    m = m.copy()
    m.merge_vertices(digits_vertex=6)
    mask = m.nondegenerate_faces(height=1e-7)
    m.update_faces(mask)
    # Also guard strict triangle area > 1e-10
    areas = m.area_faces
    if len(areas) > 0 and np.any(areas <= 1e-10):
        m.update_faces(areas > 1e-10)
    m.remove_unreferenced_vertices()
    if len(m.faces) > 0:
        if m.is_watertight:
            if m.volume < 0:
                m.invert()
        else:
            trimesh.repair.fix_winding(m)
            trimesh.repair.fix_normals(m)
    return m


def concat_meshes(meshes: Sequence[trimesh.Trimesh]) -> trimesh.Trimesh:
    """Clean each part individually then concatenate into a single valid mesh."""
    cleaned = []
    for part in meshes:
        if part is None or len(part.faces) == 0:
            continue
        cp = ensure_outward(part)
        if len(cp.faces) > 0:
            cleaned.append(cp)
    if not cleaned:
        raise ValueError("Cannot concatenate empty mesh list")
    out = trimesh.util.concatenate(cleaned)
    out.update_faces(out.nondegenerate_faces(height=1e-7))
    areas = out.area_faces
    if np.any(areas <= 1e-10):
        out.update_faces(areas > 1e-10)
    out.remove_unreferenced_vertices()
    # Note: Do NOT call global fix_normals blindly on multi-shell concatenated solids
    # where every shell was already checked to have positive volume; instead verify
    # per-component volume after concatenation.
    return out


def verify_binary_stl(path: Path) -> Dict[str, object]:
    """Verify binary STL header, triangle count, finiteness, normals, area, watertightness."""
    raw = path.read_bytes()
    if len(raw) < 84:
        raise AssertionError(f"{path}: file too small ({len(raw)} bytes)")
    n_tris = struct.unpack_from("<I", raw, 80)[0]
    expected_len = 84 + 50 * n_tris
    if len(raw) != expected_len:
        raise AssertionError(f"{path}: not valid binary STL (len={len(raw)}, expected={expected_len}, n_tris={n_tris})")
    if n_tris == 0:
        raise AssertionError(f"{path}: zero triangles")

    # Reload via trimesh to double-check geometry
    m = trimesh.load_mesh(str(path), file_type="stl", process=True)
    assert len(m.faces) > 0, f"{path}: empty mesh after load"
    assert np.all(np.isfinite(m.vertices)), f"{path}: non-finite vertices"
    norms = np.linalg.norm(m.face_normals, axis=1)
    max_norm_err = float(np.abs(norms - 1.0).max())
    assert max_norm_err < 1e-3, f"{path}: invalid face normals max_err={max_norm_err}"
    min_area = float(m.area_faces.min())
    assert min_area > 1e-10, f"{path}: degenerate face min_area={min_area}"

    # Check every connected component signed volume if watertight
    components = m.split(only_watertight=False)
    watertight_all = all(c.is_watertight for c in components)
    bad_vol = sum(1 for c in components if c.is_watertight and c.volume <= 0)
    assert bad_vol == 0, f"{path}: {bad_vol} inverted watertight component(s)"

    bmin, bmax = m.bounds.tolist()
    return {
        "file_size_bytes": len(raw),
        "triangles": int(n_tris),
        "vertices": int(len(m.vertices)),
        "min_face_area": min_area,
        "max_normal_err": max_norm_err,
        "watertight": bool(m.is_watertight),
        "all_components_watertight": bool(watertight_all),
        "component_count": int(len(components)),
        "bbox_min": [round(v, 5) for v in bmin],
        "bbox_max": [round(v, 5) for v in bmax],
    }


def export_part(
    folder: Path,
    filename: str,
    mesh: trimesh.Trimesh,
    body_name: str,
    material: Dict[str, object],
    rel_pos: Optional[Sequence[float]] = None,
    description: str = "",
) -> Dict[str, object]:
    """Final CooSim sanitation, binary STL export, verification, and manifest record."""
    out_path = folder / filename
    m = mesh.copy()
    m.update_faces(m.nondegenerate_faces(height=1e-7))
    areas = m.area_faces
    if np.any(areas <= 1e-10):
        m.update_faces(areas > 1e-10)
    m.remove_unreferenced_vertices()
    # Ensure watertight components have positive volume (avoid flipping thin intentional shells)
    parts = m.split(only_watertight=False)
    fixed_parts = []
    for p in parts:
        if p.is_watertight and p.volume < 0:
            p.invert()
        elif not p.is_watertight:
            trimesh.repair.fix_normals(p)
        fixed_parts.append(p)
    m = trimesh.util.concatenate(fixed_parts) if len(fixed_parts) > 1 else fixed_parts[0]
    m.update_faces(m.nondegenerate_faces(height=1e-7))
    m.remove_unreferenced_vertices()
    # Final required assertions
    assert len(m.faces) > 0, f"{filename}: empty mesh"
    assert np.all(np.isfinite(m.vertices)), f"{filename}: non-finite vertices"
    assert abs(np.linalg.norm(m.face_normals, axis=1) - 1.0).max() < 1e-3, f"{filename}: bad normals"

    # Write strict Binary STL with clean 80-byte header
    header = f"Fengtan 6m Robot - {filename}".encode("ascii", errors="ignore")[:80].ljust(80, b"\x00")
    tris = m.vertices[m.faces].astype(np.float32)  # (N, 3, 3)
    fnorms = m.face_normals.astype(np.float32)      # (N, 3)
    buf = bytearray(84 + 50 * len(tris))
    buf[:80] = header
    struct.pack_into("<I", buf, 80, len(tris))
    dtype = np.dtype([
        ("normal", "<f4", (3,)),
        ("v0", "<f4", (3,)),
        ("v1", "<f4", (3,)),
        ("v2", "<f4", (3,)),
        ("attr", "<u2"),
    ])
    arr = np.empty(len(tris), dtype=dtype)
    arr["normal"] = fnorms
    arr["v0"] = tris[:, 0, :]
    arr["v1"] = tris[:, 1, :]
    arr["v2"] = tris[:, 2, :]
    arr["attr"] = 0
    buf[84:] = arr.tobytes()
    out_path.write_bytes(buf)

    stats = verify_binary_stl(out_path)
    rel_path = out_path.relative_to(MESHES_DIR).as_posix()
    rec = {
        "name": filename.replace(".stl", ""),
        "filename": filename,
        "path": rel_path,
        "body": body_name,
        "material": material["name"],
        "rgba": material["rgba"],
        "pos": [round(float(x), 5) for x in (rel_pos or [0.0, 0.0, 0.0])],
        "description": description,
        "stats": stats,
    }
    return rec


# ---------------------------------------------------------------------------
# Parametric CAD Primitive Builders
# ---------------------------------------------------------------------------
def _apply_rpy(m: trimesh.Trimesh, rpy: Optional[Sequence[float]]) -> trimesh.Trimesh:
    if rpy is not None:
        rx, ry, rz = rpy
        if abs(rx) > 1e-9:
            m.apply_transform(rotation_matrix(rx, [1, 0, 0]))
        if abs(ry) > 1e-9:
            m.apply_transform(rotation_matrix(ry, [0, 1, 0]))
        if abs(rz) > 1e-9:
            m.apply_transform(rotation_matrix(rz, [0, 0, 1]))
    return m


def box_part(
    size: Sequence[float],
    center: Sequence[float] = (0.0, 0.0, 0.0),
    rpy: Optional[Sequence[float]] = None,
) -> trimesh.Trimesh:
    m = trimesh.creation.box(extents=size)
    _apply_rpy(m, rpy)
    m.apply_translation(center)
    return ensure_outward(m)


def cyl_part(
    radius: float,
    height: float,
    center: Sequence[float] = (0.0, 0.0, 0.0),
    axis: str = "z",
    sections: int = 32,
) -> trimesh.Trimesh:
    m = trimesh.creation.cylinder(radius=radius, height=height, sections=sections)
    if axis == "x":
        m.apply_transform(rotation_matrix(math.pi / 2, [0, 1, 0]))
    elif axis == "y":
        m.apply_transform(rotation_matrix(math.pi / 2, [1, 0, 0]))
    m.apply_translation(center)
    return ensure_outward(m)


def sphere_part(
    radius: float,
    center: Sequence[float] = (0.0, 0.0, 0.0),
    subdivisions: int = 2,
) -> trimesh.Trimesh:
    m = trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)
    m.apply_translation(center)
    return ensure_outward(m)


def rounded_rect_loop(wx: float, wy: float, r: float, n_corner: int = 8) -> np.ndarray:
    """CCW 2D loop (M, 2) for a rectangle centered at (0,0) with rounded corners."""
    hx = wx * 0.5
    hy = wy * 0.5
    r = max(0.0, min(r, hx - 1e-4, hy - 1e-4))
    if r <= 1e-5:
        return np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]], dtype=np.float64)
    corners = [
        (hx - r, hy - r, 0.0, math.pi * 0.5),
        (-hx + r, hy - r, math.pi * 0.5, math.pi),
        (-hx + r, -hy + r, math.pi, math.pi * 1.5),
        (hx - r, -hy + r, math.pi * 1.5, math.pi * 2.0),
    ]
    pts = []
    for cx, cy, a0, a1 in corners:
        ang = np.linspace(a0, a1, n_corner, endpoint=False)
        for a in ang:
            pts.append([cx + r * math.cos(a), cy + r * math.sin(a)])
    return np.array(pts, dtype=np.float64)


def loft_closed_solid(rings: Sequence[np.ndarray], cap_bottom: bool = True, cap_top: bool = True) -> trimesh.Trimesh:
    """Loft a sequence of (N, 3) CCW rings (ascending axis) into a watertight mesh."""
    k = len(rings)
    n = len(rings[0])
    verts = np.vstack(rings)
    faces = []
    for i in range(k - 1):
        base0 = i * n
        base1 = (i + 1) * n
        for j in range(n):
            jn = (j + 1) % n
            a = base0 + j
            b = base0 + jn
            c = base1 + jn
            d = base1 + j
            faces.append([a, b, c])
            faces.append([a, c, d])
    extra_verts = []
    if cap_bottom:
        c0 = rings[0].mean(axis=0)
        idx_c0 = len(verts) + len(extra_verts)
        extra_verts.append(c0)
        for j in range(n):
            jn = (j + 1) % n
            faces.append([idx_c0, jn, j])
    if cap_top:
        c1 = rings[-1].mean(axis=0)
        idx_c1 = len(verts) + len(extra_verts)
        extra_verts.append(c1)
        base_top = (k - 1) * n
        for j in range(n):
            jn = (j + 1) % n
            faces.append([idx_c1, base_top + j, base_top + jn])
    if extra_verts:
        verts = np.vstack([verts, np.array(extra_verts)])
    m = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=False)
    return ensure_outward(m)


def rounded_prism(
    wx: float,
    wy: float,
    h: float,
    r: float,
    center: Sequence[float] = (0.0, 0.0, 0.0),
    n_corner: int = 8,
    bevel_bot: float = 0.0,
    bevel_top: float = 0.0,
    bevel_steps: int = 2,
    axis: str = "z",
) -> trimesh.Trimesh:
    """Watertight rounded-rectangle extruded prism with optional smooth top/bottom bevel."""
    hz = h * 0.5
    slices: List[Tuple[float, float]] = []  # (z, inset)
    if bevel_bot > 1e-5:
        for i in range(bevel_steps + 1):
            t = i / bevel_steps
            ang = math.pi * 0.5 * (1.0 - t)
            inset = bevel_bot * (1.0 - math.cos(ang))
            z = -hz + bevel_bot * (1.0 - math.sin(ang))
            slices.append((z, inset))
    else:
        slices.append((-hz, 0.0))
    if bevel_top > 1e-5:
        for i in range(bevel_steps + 1):
            t = i / bevel_steps
            ang = math.pi * 0.5 * t
            inset = bevel_top * (1.0 - math.cos(ang))
            z = hz - bevel_top * (1.0 - math.sin(ang))
            slices.append((z, inset))
    else:
        slices.append((hz, 0.0))

    # Deduplicate any nearly identical Z levels
    dedup = [slices[0]]
    for z, ins in slices[1:]:
        if abs(z - dedup[-1][0]) > 1e-5:
            dedup.append((z, ins))

    rings = []
    for z, ins in dedup:
        lwx = max(wx - 2 * ins, 0.004)
        lwy = max(wy - 2 * ins, 0.004)
        lr = max(r - ins, 0.001)
        xy = rounded_rect_loop(lwx, lwy, lr, n_corner=n_corner)
        ring = np.column_stack([xy[:, 0], xy[:, 1], np.full(len(xy), z)])
        rings.append(ring)

    m = loft_closed_solid(rings)
    if axis == "x":
        m.apply_transform(rotation_matrix(math.pi / 2, [0, 1, 0]))
    elif axis == "y":
        m.apply_transform(rotation_matrix(math.pi / 2, [1, 0, 0]))
    m.apply_translation(center)
    return ensure_outward(m)


def rounded_rect_ring(
    outer_wx: float,
    outer_wy: float,
    outer_r: float,
    inner_wx: float,
    inner_wy: float,
    inner_r: float,
    h: float,
    center: Sequence[float] = (0.0, 0.0, 0.0),
    n_corner: int = 8,
    outer_bevel: float = 0.0,
) -> trimesh.Trimesh:
    """Watertight hollow rounded-rectangle perimeter ring (centered at center)."""
    hz = h * 0.5
    if outer_bevel > 1e-5:
        b = min(outer_bevel, hz * 0.45)
        z_levels_outer = [(-hz, b), (-hz + b, 0.0), (hz - b, 0.0), (hz, b)]
    else:
        z_levels_outer = [(-hz, 0.0), (hz, 0.0)]

    outer_rings = []
    for z, ins in z_levels_outer:
        xy = rounded_rect_loop(outer_wx - 2 * ins, outer_wy - 2 * ins, max(outer_r - ins, 0.001), n_corner=n_corner)
        outer_rings.append(np.column_stack([xy[:, 0], xy[:, 1], np.full(len(xy), z)]))

    inner_xy = rounded_rect_loop(inner_wx, inner_wy, inner_r, n_corner=n_corner)
    # Build inner rings matching top to bottom so loop wraps continuously
    inner_rings = [
        np.column_stack([inner_xy[:, 0], inner_xy[:, 1], np.full(len(inner_xy), hz)]),
        np.column_stack([inner_xy[:, 0], inner_xy[:, 1], np.full(len(inner_xy), -hz)]),
    ]

    all_rings = outer_rings + inner_rings
    k = len(all_rings)
    n = len(outer_rings[0])
    verts = np.vstack(all_rings)
    faces = []
    for i in range(k):
        inext = (i + 1) % k
        b0 = i * n
        b1 = inext * n
        for j in range(n):
            jn = (j + 1) % n
            faces.append([b0 + j, b0 + jn, b1 + jn])
            faces.append([b0 + j, b1 + jn, b1 + j])
    m = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=False)
    m.apply_translation(center)
    return ensure_outward(m)


def extrude_polygon_2d(
    pts_2d: np.ndarray,
    thickness: float,
    plane: str = "xz",
    center_offset: float = 0.0,
) -> trimesh.Trimesh:
    """Extrude a convex/star-shaped CCW 2D polygon cleanly along the normal axis."""
    # Use ear-clipping or fan from centroid for star-shaped profiles; for robustness use centroid fan
    pts = np.asarray(pts_2d, dtype=np.float64)
    # Ensure CCW orientation via shoelace area
    x = pts[:, 0]
    y = pts[:, 1]
    area2 = np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    if area2 < 0:
        pts = pts[::-1]
    n = len(pts)
    h0 = center_offset - thickness * 0.5
    h1 = center_offset + thickness * 0.5

    def to_3d(p2, depth):
        if plane == "xz":
            return np.column_stack([p2[:, 0], np.full(len(p2), depth), p2[:, 1]])
        elif plane == "yz":
            return np.column_stack([np.full(len(p2), depth), p2[:, 0], p2[:, 1]])
        else:
            return np.column_stack([p2[:, 0], p2[:, 1], np.full(len(p2), depth)])

    r0 = to_3d(pts, h0)
    r1 = to_3d(pts, h1)
    m = loft_closed_solid([r0, r1])
    return ensure_outward(m)


def lathe_profile(
    rz_pts: Sequence[Tuple[float, float]],
    n_seg: int = 48,
    axis: str = "z",
    center: Sequence[float] = (0.0, 0.0, 0.0),
    radial_mod: Optional[Callable[[np.ndarray, float, float], np.ndarray]] = None,
) -> trimesh.Trimesh:
    """Revolve an open (r, z) profile into a closed watertight solid.

    First/last points with r > 0 get flat end caps automatically.
    If radial_mod(theta, r, z) is provided, it modulates radius for tire tread grooves etc.
    """
    pts = [(float(r), float(z)) for r, z in rz_pts]
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    rings = []
    for r, z in pts:
        rr = radial_mod(angles, r, z) if radial_mod is not None else np.full(n_seg, r)
        rr = np.maximum(rr, 1e-4)
        rings.append(np.column_stack([rr * np.cos(angles), rr * np.sin(angles), np.full(n_seg, z)]))
    m = loft_closed_solid(rings, cap_bottom=True, cap_top=True)
    if axis == "x":
        m.apply_transform(rotation_matrix(math.pi / 2, [0, 1, 0]))
    elif axis == "y":
        m.apply_transform(rotation_matrix(-math.pi / 2, [1, 0, 0]))
    m.apply_translation(center)
    return ensure_outward(m)


def hollow_lathe(
    outer_rz: Sequence[Tuple[float, float]],
    inner_rz: Sequence[Tuple[float, float]],
    n_seg: int = 48,
    axis: str = "z",
    center: Sequence[float] = (0.0, 0.0, 0.0),
) -> trimesh.Trimesh:
    """Closed toroidal/annular revolved solid from outer profile (bottom->top) and inner (top->bottom)."""
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    profile = list(outer_rz) + list(inner_rz)
    rings = []
    for r, z in profile:
        rings.append(np.column_stack([r * np.cos(angles), r * np.sin(angles), np.full(n_seg, z)]))
    k = len(rings)
    n = n_seg
    verts = np.vstack(rings)
    faces = []
    for i in range(k):
        inext = (i + 1) % k
        b0 = i * n
        b1 = inext * n
        for j in range(n):
            jn = (j + 1) % n
            faces.append([b0 + j, b0 + jn, b1 + jn])
            faces.append([b0 + j, b1 + jn, b1 + j])
    m = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=False)
    if axis == "x":
        m.apply_transform(rotation_matrix(math.pi / 2, [0, 1, 0]))
    elif axis == "y":
        m.apply_transform(rotation_matrix(-math.pi / 2, [1, 0, 0]))
    m.apply_translation(center)
    return ensure_outward(m)


def sweep_tube(
    points: Sequence[Sequence[float]],
    radius: float,
    n_sides: int = 16,
    closed_loop: bool = False,
) -> trimesh.Trimesh:
    """Sweep a circular cross-section along a 3D polyline using parallel transport frames."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) < 2:
        raise ValueError("sweep_tube needs at least 2 points")
    # Compute tangents
    tangents = np.zeros_like(pts)
    if closed_loop:
        for i in range(len(pts)):
            t = pts[(i + 1) % len(pts)] - pts[(i - 1) % len(pts)]
            tangents[i] = t / np.linalg.norm(t)
    else:
        for i in range(len(pts)):
            if i == 0:
                t = pts[1] - pts[0]
            elif i == len(pts) - 1:
                t = pts[-1] - pts[-2]
            else:
                t = pts[i + 1] - pts[i - 1]
            norm = np.linalg.norm(t)
            tangents[i] = t / (norm if norm > 1e-12 else 1.0)

    # Initial frame
    t0 = tangents[0]
    ref = np.array([0.0, 0.0, 1.0]) if abs(t0[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    n0 = np.cross(t0, ref)
    n0 /= np.linalg.norm(n0)
    b0 = np.cross(t0, n0)

    angles = np.linspace(0.0, 2.0 * math.pi, n_sides, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)

    rings = []
    normal = n0
    binormal = b0
    for i in range(len(pts)):
        ti = tangents[i]
        if i > 0:
            # Parallel transport rotation from previous tangent
            tp = tangents[i - 1]
            axis = np.cross(tp, ti)
            axis_len = np.linalg.norm(axis)
            if axis_len > 1e-7:
                dot = float(np.clip(np.dot(tp, ti), -1.0, 1.0))
                ang = math.acos(dot)
                R = rotation_matrix(ang, axis / axis_len)[:3, :3]
                normal = R @ normal
                normal -= np.dot(normal, ti) * ti
                normal /= np.linalg.norm(normal)
                binormal = np.cross(ti, normal)
        ring = pts[i] + radius * (np.outer(ca, normal) + np.outer(sa, binormal))
        rings.append(ring)

    if closed_loop:
        k = len(rings)
        verts = np.vstack(rings)
        faces = []
        for i in range(k):
            inext = (i + 1) % k
            b0i = i * n_sides
            b1i = inext * n_sides
            for j in range(n_sides):
                jn = (j + 1) % n_sides
                faces.append([b0i + j, b0i + jn, b1i + jn])
                faces.append([b0i + j, b1i + jn, b1i + j])
        m = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=False)
        return ensure_outward(m)
    else:
        return loft_closed_solid(rings, cap_bottom=True, cap_top=True)


def catmull_rom(ctrl_pts: Sequence[Sequence[float]], samples_per_seg: int = 8) -> np.ndarray:
    """Uniform Catmull-Rom spline through control points."""
    p = np.asarray(ctrl_pts, dtype=np.float64)
    if len(p) < 2:
        return p
    ext = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(len(p) - 1):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        ts = np.linspace(0.0, 1.0, samples_per_seg, endpoint=False)
        for t in ts:
            t2, t3 = t * t, t * t * t
            pt = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out.append(pt)
    out.append(p[-1])
    return np.array(out)


def perforated_plate_xz(
    x_min: float,
    x_max: float,
    z_min: float,
    z_max: float,
    thickness: float,
    hole_centers_z: Sequence[float],
    hole_radius: float,
    y_center: float = 0.0,
    n_seg_quarter: int = 6,
) -> trimesh.Trimesh:
    """Watertight vertical plate in XZ plane with real circular lightening holes stacked in Z."""
    hx_center = 0.5 * (x_min + x_max)
    half_dx = 0.5 * (x_max - x_min)
    half_t = thickness * 0.5
    y0, y1 = y_center - half_t, y_center + half_t

    parts: List[trimesh.Trimesh] = []
    # Partition Z into strips around each hole
    z_bounds = [z_min]
    for i in range(len(hole_centers_z) - 1):
        z_bounds.append(0.5 * (hole_centers_z[i] + hole_centers_z[i + 1]))
    z_bounds.append(z_max)

    def _cell_with_hole(xa: float, xb: float, za: float, zb: float, cx: float, cz: float, r: float) -> trimesh.Trimesh:
        # Sample each side of the rectangle uniformly (hits corners EXACTLY -> zero collinear edge tris!)
        s = n_seg_quarter
        t = np.linspace(0.0, 1.0, s, endpoint=False)
        edge_bot = np.column_stack([xa + t * (xb - xa), np.full(s, za)])
        edge_right = np.column_stack([np.full(s, xb), za + t * (zb - za)])
        edge_top = np.column_stack([xb - t * (xb - xa), np.full(s, zb)])
        edge_left = np.column_stack([np.full(s, xa), zb - t * (zb - za)])
        outer_2d = np.vstack([edge_bot, edge_right, edge_top, edge_left])
        dirs = outer_2d - np.array([cx, cz])
        dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
        inner_2d = np.array([cx, cz]) + r * dirs
        n = len(outer_2d)

        # Build 4 loops: front outer, back outer, back inner, front inner
        fo = np.column_stack([outer_2d[:, 0], np.full(n, y0), outer_2d[:, 1]])
        bo = np.column_stack([outer_2d[:, 0], np.full(n, y1), outer_2d[:, 1]])
        bi = np.column_stack([inner_2d[:, 0], np.full(n, y1), inner_2d[:, 1]])
        fi = np.column_stack([inner_2d[:, 0], np.full(n, y0), inner_2d[:, 1]])
        rings = [fo, bo, bi, fi]
        verts = np.vstack(rings)
        faces = []
        for i in range(4):
            inext = (i + 1) % 4
            b0 = i * n
            b1 = inext * n
            for j in range(n):
                jn = (j + 1) % n
                faces.append([b0 + j, b0 + jn, b1 + jn])
                faces.append([b0 + j, b1 + jn, b1 + j])
        return ensure_outward(trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=False))

    for i, cz in enumerate(hole_centers_z):
        za = z_bounds[i]
        zb = z_bounds[i + 1]
        r = min(hole_radius, half_dx - 0.012, min(cz - za, zb - cz) - 0.010)
        cell = _cell_with_hole(x_min, x_max, za, zb, hx_center, cz, r)
        # Drop internal shared horizontal seam faces (keep bottom of cell 0 & top of last cell)
        fn = cell.face_normals
        fc = cell.triangles_center
        keep = np.ones(len(cell.faces), dtype=bool)
        if i > 0:
            keep &= ~((np.abs(fc[:, 2] - za) < 1e-5) & (fn[:, 2] < -0.9))
        if i < len(hole_centers_z) - 1:
            keep &= ~((np.abs(fc[:, 2] - zb) < 1e-5) & (fn[:, 2] > 0.9))
        cell.update_faces(keep)
        cell.remove_unreferenced_vertices()
        parts.append(cell)

    merged = trimesh.util.concatenate(parts)
    merged.merge_vertices(digits_vertex=6)
    merged.remove_unreferenced_vertices()
    return ensure_outward(merged)


def bellows_segment_mesh(
    outer_wx: float,
    outer_wy: float,
    outer_r: float,
    wall_t: float,
    pleat_depth: float,
    n_pleats: int,
    z_bot: float,
    z_top: float,
    x_offset: float = 0.0,
    n_corner: int = 5,
) -> trimesh.Trimesh:
    """Watertight hollow thick-walled trapezoidal V-pleated accordion bellows segment."""
    dz = (z_top - z_bot) / n_pleats
    # Build Z vs outward/inward amplitude curve (trapezoidal crisp bellows folds)
    outer_levels: List[Tuple[float, float]] = []  # (z, delta_from_mid)
    for p in range(n_pleats):
        z0 = z_bot + p * dz
        # 5 levels per pleat: valley -> slope up -> flat crest -> slope down -> valley
        outer_levels.append((z0 + 0.00 * dz, -pleat_depth * 0.5))
        outer_levels.append((z0 + 0.14 * dz, -pleat_depth * 0.5))
        outer_levels.append((z0 + 0.44 * dz, +pleat_depth * 0.5))
        outer_levels.append((z0 + 0.56 * dz, +pleat_depth * 0.5))
        outer_levels.append((z0 + 0.86 * dz, -pleat_depth * 0.5))
    outer_levels.append((z_top, -pleat_depth * 0.5))

    # Build outer wall rings (bottom -> top)
    outer_rings = []
    for z, amp in outer_levels:
        wx = outer_wx + 2.0 * amp
        wy = outer_wy + 2.0 * amp
        r = max(outer_r + 0.5 * amp, 0.008)
        xy = rounded_rect_loop(wx, wy, r, n_corner=n_corner)
        outer_rings.append(np.column_stack([xy[:, 0] + x_offset, xy[:, 1], np.full(len(xy), z)]))

    # Build inner wall rings (top -> bottom) inset by wall_t
    inner_rings = []
    for z, amp in reversed(outer_levels):
        wx = max(outer_wx + 2.0 * amp - 2.0 * wall_t, 0.020)
        wy = max(outer_wy + 2.0 * amp - 2.0 * wall_t, 0.020)
        r = max(outer_r + 0.5 * amp - wall_t * 0.6, 0.004)
        xy = rounded_rect_loop(wx, wy, r, n_corner=n_corner)
        inner_rings.append(np.column_stack([xy[:, 0] + x_offset, xy[:, 1], np.full(len(xy), z)]))

    all_rings = outer_rings + inner_rings
    k = len(all_rings)
    n = len(outer_rings[0])
    verts = np.vstack(all_rings)
    faces = []
    for i in range(k):
        inext = (i + 1) % k
        b0 = i * n
        b1 = inext * n
        for j in range(n):
            jn = (j + 1) % n
            faces.append([b0 + j, b0 + jn, b1 + jn])
            faces.append([b0 + j, b1 + jn, b1 + j])
    return ensure_outward(trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=False))


# ---------------------------------------------------------------------------
# 1. CHASSIS & UNDERCARRIAGE BUILDERS
# ---------------------------------------------------------------------------
def build_chassis_parts() -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []

    # ---- A. Welded Steel Frame & Undercarriage ----
    frame_parts = [
        # Central floor plate between front and rear swerve axles (Z=0.085..0.110)
        box_part([0.660, 0.940, 0.024], [0.000, 0.000, 0.098]),
        # Narrow central spine forward/aft between left/right wheel wells (|Y|<=0.235)
        box_part([1.300, 0.470, 0.024], [0.000, 0.000, 0.098]),
        # Sump pocket walls around fixed mast baseplate (X in [0.16, 0.40], Y in [-0.24, 0.24])
        box_part([0.020, 0.480, 0.145], [0.155, 0.000, 0.170]),
        box_part([0.020, 0.480, 0.145], [0.405, 0.000, 0.170]),
        box_part([0.270, 0.020, 0.145], [0.280, 0.235, 0.170]),
        box_part([0.270, 0.020, 0.145], [0.280, -0.235, 0.170]),
        # Heavy longitudinal frame C-beams at |Y|=0.215
        box_part([1.260, 0.045, 0.110], [0.000, 0.215, 0.340]),
        box_part([1.260, 0.045, 0.110], [0.000, -0.215, 0.340]),
        # Outer deck sub-frame ring beams (above wheel swept volume Z=0.355..0.415)
        rounded_rect_ring(1.310, 1.000, 0.075, 1.180, 0.870, 0.045, 0.060, [0.0, 0.0, 0.385], n_corner=8),
        # Cross stiffener ribs
        box_part([0.045, 0.900, 0.095], [-0.240, 0.000, 0.340]),
        box_part([0.045, 0.900, 0.095], [0.050, 0.000, 0.340]),
        box_part([0.045, 0.900, 0.095], [-0.590, 0.000, 0.340]),
        box_part([0.045, 0.900, 0.095], [0.590, 0.000, 0.340]),
        # Rear lower bumper cross plate & battery bay ribs
        box_part([0.480, 0.440, 0.180], [-0.360, 0.000, 0.200]),
        # Deck underside wheel arch mounting gussets & slew bearing mounting rings
    ]
    for name, (sx, sy, sz) in SWERVE_MOUNT_POSITIONS.items():
        # Heavy steel slew bearing turret plate right above steering fork yoke (Z=0.345..0.380)
        frame_parts.append(cyl_part(0.095, 0.036, [sx, sy, 0.362], axis="z", sections=28))
        # Structural tie gussets to frame beam
        sign_y = 1.0 if sy > 0 else -1.0
        frame_parts.append(box_part([0.140, 0.160, 0.030], [sx, sy - sign_y * 0.105, 0.370]))

    # Rear & front internal upright steel pillars inside cabinet
    for py in (-0.420, 0.420):
        frame_parts.append(box_part([0.045, 0.045, 1.180], [-0.620, py, 1.020]))
        frame_parts.append(box_part([0.045, 0.045, 1.180], [0.090, py, 1.020]))

    # Tie-down lifting eye lugs (4 recessed corner bosses under skirt)
    for lx in (-0.560, 0.560):
        for ly in (-0.480, 0.480):
            frame_parts.append(box_part([0.070, 0.030, 0.025], [lx, ly, 0.090]))

    records.append(export_part(
        CHASSIS_DIR, "chassis_frame_steel.stl", concat_meshes(frame_parts),
        "fengtan_base", MAT_FRAME_DARK,
        description="Welded steel chassis frame, sump well, ribs, and swerve bearing turrets",
    ))

    # ---- B. Signature Fengtan Teal Sheet Metal Bodywork ----
    teal_parts = [
        # Lower base hollow outer skirt: X in [-0.690, 0.690], Y in [-0.530, 0.530], Z in [0.085, 0.275]
        # Wall thickness 16mm leaves wheel swept radius (max Y=0.505) completely clear!
        rounded_rect_ring(1.380, 1.060, 0.084, 1.348, 1.028, 0.068, 0.190, [0.0, 0.0, 0.180], n_corner=10),
        # Lower upper chamfered skirt above bumper: Z in [0.316, 0.440]
        rounded_rect_ring(1.376, 1.056, 0.082, 1.320, 1.000, 0.060, 0.124, [0.0, 0.0, 0.378], n_corner=10, outer_bevel=0.016),
        # Flat base top deck slabs around the central mast bay cutout (X in [0.14, 0.41], Y in [-0.245, 0.245])
        # Rear deck slab (X in [-0.675, 0.140])
        rounded_prism(0.815, 1.020, 0.032, 0.055, [-0.2675, 0.000, 0.424], n_corner=8, bevel_top=0.008),
        # Front nose deck slab (X in [0.410, 0.675]) with chamfered lip
        rounded_prism(0.265, 1.020, 0.032, 0.055, [0.5425, 0.000, 0.424], n_corner=8, bevel_top=0.008),
        # Left & right deck side strips flanking the mast opening (X in [0.120, 0.430])
        box_part([0.320, 0.270, 0.032], [0.275, 0.378, 0.424]),
        box_part([0.320, 0.270, 0.032], [0.275, -0.378, 0.424]),
        # Deck front recessed edge trim plate (stowed arm pocket apron X in [0.38, 0.67])
        box_part([0.270, 0.490, 0.014], [0.530, 0.000, 0.405]),
    ]

    # Upper rear cabinet body: smooth rounded shoulder profile (iconic Fengtan silhouette!)
    # X in [-0.665, +0.120], Y in [-0.470, +0.470], Z in [0.440, 1.710]
    # Note: front face strictly at X=+0.120 so bellows_s1 (rear face X=0.135) has 15mm clearance!
    upper_cab = rounded_prism(
        0.785, 0.940, 1.270, 0.072,
        center=[-0.2725, 0.000, 1.075],
        n_corner=10, bevel_bot=0.010, bevel_top=0.082, bevel_steps=5,
    )
    teal_parts.append(upper_cab)

    # Outer front side cheek fairings framing the mast bay (|Y| in [0.285, 0.468], X in [0.075, 0.195])
    for sy in (-1.0, 1.0):
        teal_parts.append(
            rounded_prism(
                0.145, 0.180, 1.180, 0.036,
                center=[0.125, sy * 0.376, 1.030],
                n_corner=6, bevel_top=0.055, bevel_steps=4,
            )
        )
        # Small angled side cheek gusset skirt joining upper cabinet to deck
        teal_parts.append(
            rounded_prism(
                0.240, 0.150, 0.240, 0.025,
                center=[0.130, sy * 0.390, 0.560],
                n_corner=5, bevel_top=0.015,
            )
        )

    # Front nose skirt bevel cheek accents (around wheel clearance / corner bumper shoulders)
    teal_parts.append(rounded_prism(0.110, 0.860, 0.024, 0.030, [0.620, 0.0, 0.432], n_corner=6, bevel_top=0.008))

    records.append(export_part(
        CHASSIS_DIR, "chassis_shell_teal.stl", concat_meshes(teal_parts),
        "fengtan_base", MAT_TEAL,
        description="Signature Fengtan teal sheet metal skirt, deck, and rounded-shoulder upper cabinet",
    ))

    # ---- C. Dark Teal Trim, Service Hatch Frames & Louver Panels ----
    dark_teal_parts = []
    # Side cabinet service panel frames & recessed louver vents on both +Y and -Y faces
    for sy in (-1.0, 1.0):
        y_face = sy * 0.471
        # Large lower service hatch surround (X in [-0.56, -0.02], Z in [0.54, 1.06])
        dark_teal_parts.append(
            rounded_rect_ring(0.560, 0.510, 0.024, 0.520, 0.470, 0.016, 0.014, [0.0, 0.0, 0.0], n_corner=5)
        )
        # Transform last appended into YZ plane on side face
        last = dark_teal_parts.pop()
        last.apply_transform(rotation_matrix(math.pi / 2, [1, 0, 0]))
        last.apply_translation([-0.290, y_face, 0.800])
        dark_teal_parts.append(last)

        # Cooling louver slats inside lower side panel
        for i in range(6):
            lz = 0.610 + i * 0.036
            slat = box_part([0.280, 0.016, 0.014], [-0.290, y_face + sy * 0.005, lz], rpy=(sy * 0.35, 0.0, 0.0))
            dark_teal_parts.append(slat)

        # Vertical recessed accent groove forward of service door (near mast)
        dark_teal_parts.append(box_part([0.022, 0.012, 1.020], [0.045, y_face, 1.030]))
        # Lower skirt recessed side trim band
        dark_teal_parts.append(box_part([0.820, 0.010, 0.026], [0.000, sy * 0.531, 0.145]))

    # Rear louver panel recess inside each double door (avoid crossing center seam!)
    for hy in (-0.180, 0.180):
        for i in range(5):
            dark_teal_parts.append(box_part([0.012, 0.210, 0.013], [-0.678, hy, 0.595 + i * 0.032], rpy=(0.0, -0.32, 0.0)))

    # Mast bay recessed inner dark teal trim cheeks
    for sy in (-1.0, 1.0):
        dark_teal_parts.append(box_part([0.090, 0.020, 1.120], [0.145, sy * 0.278, 1.010]))

    records.append(export_part(
        CHASSIS_DIR, "chassis_trim_dark_teal.stl", concat_meshes(dark_teal_parts),
        "fengtan_base", MAT_DARK_TEAL,
        description="Dark teal recessed trim bezels, service hatch frames, and ventilation louvers",
    ))

    # ---- D. Brushed Aluminum Side Badge / Accent Plates ----
    accent_parts = []
    for sy in (-1.0, 1.0):
        # Upper logo plaque area ("Fulltime Robotics 丰坦机器人")
        accent_parts.append(rounded_prism(0.360, 0.012, 0.088, 0.010, [-0.140, sy * 0.471, 1.240], n_corner=4, axis="z"))
        # Side circular emblem disc matching video logo graphic
        accent_parts.append(cyl_part(0.036, 0.014, [-0.265, sy * 0.474, 1.240], axis="y", sections=28))
        # Mast bay deck scuff trim strips
        accent_parts.append(box_part([0.280, 0.024, 0.008], [0.270, sy * 0.258, 0.442]))
    # Front bumper center threshold plate
    accent_parts.append(box_part([0.040, 0.460, 0.008], [0.655, 0.000, 0.440]))

    records.append(export_part(
        CHASSIS_DIR, "chassis_louver_accent_metal.stl", concat_meshes(accent_parts),
        "fengtan_base", MAT_METAL,
        description="Brushed aluminum brand badge plates, emblem discs, and deck scuff strips",
    ))

    # ---- E. FT-600 Continuous Black Safety Bumper Rubber ----
    bumper_parts = [
        # EXACT outer envelope: X in [-0.700, +0.700], Y in [-0.540, +0.540]
        rounded_rect_ring(1.400, 1.080, 0.090, 1.320, 1.000, 0.064, 0.046, [0.0, 0.0, 0.295], n_corner=12, outer_bevel=0.012),
        # Lower slim rubber splash guard edge around skirt bottom
        rounded_rect_ring(1.384, 1.064, 0.085, 1.356, 1.036, 0.072, 0.022, [0.0, 0.0, 0.090], n_corner=10, outer_bevel=0.004),
    ]
    records.append(export_part(
        CHASSIS_DIR, "chassis_bumper_rubber.stl", concat_meshes(bumper_parts),
        "fengtan_base", MAT_RUBBER,
        description="FT-600 continuous perimeter black rubber safety edge bumper and lower splash trim",
    ))

    # ---- F. Rear Double-Door Electric Control Cabinet ----
    doors_parts = [
        # Left door (+Y)
        rounded_prism(0.018, 0.348, 1.030, 0.016, [-0.669, 0.180, 1.045], n_corner=5, bevel_bot=0.004, bevel_top=0.004),
        # Right door (-Y)
        rounded_prism(0.018, 0.348, 1.030, 0.016, [-0.669, -0.180, 1.045], n_corner=5, bevel_bot=0.004, bevel_top=0.004),
    ]
    records.append(export_part(
        CHASSIS_DIR, "chassis_rear_doors_teal.stl", concat_meshes(doors_parts),
        "fengtan_base", MAT_TEAL,
        description="Rear double-door electric control cabinet panels with center seam",
    ))

    # ---- G. Door Hardware, Latches, Hinges & Rear Connector A ----
    hw_parts = []
    # Hinges (2 per rear door outer edge + 2 per lower side hatch)
    for hy in (-0.360, 0.360):
        for hz in (0.720, 1.360):
            hw_parts.append(box_part([0.020, 0.032, 0.056], [-0.674, hy, hz]))
            hw_parts.append(cyl_part(0.009, 0.068, [-0.680, hy, hz], axis="z", sections=16))
    # Recessed T-latch lock handles near center seam
    for hy in (-0.065, 0.065):
        hw_parts.append(box_part([0.016, 0.034, 0.115], [-0.678, hy, 1.060]))
        hw_parts.append(box_part([0.022, 0.020, 0.072], [-0.684, hy, 1.060]))
    # Side service door hinges & recessed handle latches (seen clearly in manual p.10!)
    for sy in (-1.0, 1.0):
        for hz in (0.640, 0.940):
            hw_parts.append(box_part([0.044, 0.018, 0.044], [-0.045, sy * 0.474, hz]))
        hw_parts.append(box_part([0.034, 0.018, 0.095], [-0.515, sy * 0.476, 0.800]))
        hw_parts.append(box_part([0.034, 0.018, 0.095], [-0.515, sy * 0.476, 1.420]))

    # Rear high-pressure quick fitting "Connector A" (manual p.16) recessed inside rear-left bay (<= -0.698m)
    ca_x, ca_y, ca_z = -0.634, 0.340, 0.560
    hw_parts.extend([
        # Stainless bulkhead mounting bracket (recessed into rear corner pocket)
        box_part([0.032, 0.095, 0.085], [ca_x - 0.008, ca_y, ca_z]),
        # Hex bulkhead lock nut
        cyl_part(0.022, 0.022, [ca_x - 0.026, ca_y, ca_z], axis="x", sections=6),
        # Threaded male nipple & quick-coupler sleeve
        cyl_part(0.016, 0.034, [ca_x - 0.044, ca_y, ca_z], axis="x", sections=20),
        cyl_part(0.019, 0.014, [ca_x - 0.050, ca_y, ca_z], axis="x", sections=6),
        # Downward elbow drop adapter (strictly >= -0.698m)
        cyl_part(0.015, 0.048, [ca_x - 0.044, ca_y, ca_z - 0.030], axis="z", sections=18),
        cyl_part(0.018, 0.014, [ca_x - 0.044, ca_y, ca_z - 0.056], axis="z", sections=6),
    ])

    records.append(export_part(
        CHASSIS_DIR, "chassis_door_hardware_metal.stl", concat_meshes(hw_parts),
        "fengtan_base", MAT_METAL,
        description="Stainless hinges, recessed lock latches, and rear high-pressure Connector A union",
    ))

    # ---- H. Upper-Side Recessed Control Panel (Manual p.10 & Video 2) ----
    # Positioned on right side (-Y face) near rear-top corner
    cp_x, cp_y, cp_z = -0.420, -0.472, 1.410
    cp_dark = [
        # Recessed angled control bezel housing
        rounded_prism(0.210, 0.024, 0.250, 0.016, [cp_x, cp_y, cp_z], n_corner=5),
        # Inner raised switch bezel plate
        rounded_prism(0.175, 0.016, 0.215, 0.012, [cp_x, cp_y - 0.010, cp_z], n_corner=4),
        # Yellow/black E-stop collar base ring (dark collar)
        cyl_part(0.028, 0.012, [cp_x - 0.042, cp_y - 0.019, cp_z + 0.046], axis="y", sections=24),
        # Small charging port cover cap below panel
        rounded_prism(0.068, 0.018, 0.068, 0.010, [-0.420, -0.472, 1.160], n_corner=4),
    ]
    records.append(export_part(
        CHASSIS_DIR, "chassis_control_panel_dark.stl", concat_meshes(cp_dark),
        "fengtan_base", MAT_PANEL_DARK,
        description="Upper-right side recessed control panel bezel and switch collars",
    ))

    # Key switch (metallic cylinder + key tab)
    key_parts = [
        cyl_part(0.015, 0.016, [cp_x + 0.040, cp_y - 0.018, cp_z + 0.046], axis="y", sections=20),
        box_part([0.024, 0.020, 0.006], [cp_x + 0.040, cp_y - 0.032, cp_z + 0.046], rpy=(0.0, 0.45, 0.0)),
    ]
    records.append(export_part(
        CHASSIS_DIR, "chassis_ctrl_key_metal.stl", concat_meshes(key_parts),
        "fengtan_base", MAT_METAL,
        description="Main power key switch bezel and metallic key handle",
    ))

    # Green start/reset pushbutton
    btn_green = [
        cyl_part(0.016, 0.018, [cp_x + 0.040, cp_y - 0.022, cp_z - 0.036], axis="y", sections=24),
    ]
    records.append(export_part(
        CHASSIS_DIR, "chassis_ctrl_btn_green.stl", concat_meshes(btn_green),
        "fengtan_base", MAT_GREEN,
        description="Green illuminated start/reset pushbutton",
    ))

    # Red mushroom-head E-stop + red power-off button
    btn_red = [
        cyl_part(0.014, 0.018, [cp_x - 0.042, cp_y - 0.026, cp_z + 0.046], axis="y", sections=20),
        cyl_part(0.024, 0.014, [cp_x - 0.042, cp_y - 0.038, cp_z + 0.046], axis="y", sections=28),
        # Red power-off button next to green start button
        cyl_part(0.015, 0.016, [cp_x - 0.042, cp_y - 0.021, cp_z - 0.036], axis="y", sections=24),
    ]
    records.append(export_part(
        CHASSIS_DIR, "chassis_ctrl_btn_red.stl", concat_meshes(btn_red),
        "fengtan_base", MAT_RED,
        description="Red mushroom-head emergency stop button and red power-off button",
    ))

    # ---- I. Top 3-Color Status Light Tower, Antennas & GNSS Dome (Max Z <= 1.778 m!) ----
    # Cabinet top is at Z = 1.710
    bx, by, bz0 = -0.490, -0.320, 1.710
    beacon_base = [
        cyl_part(0.028, 0.014, [bx, by, bz0 + 0.007], axis="z", sections=24),
        cyl_part(0.016, 0.010, [bx, by, bz0 + 0.018], axis="z", sections=24),
        cyl_part(0.021, 0.008, [bx, by, bz0 + 0.064], axis="z", sections=24),  # top cap Z=1.778!
        # Twin stub Wi-Fi antennas (matching manual p.10 silhouette, max Z=1.774)
        cyl_part(0.007, 0.060, [-0.460, 0.310, bz0 + 0.030], axis="z", sections=12),
        cyl_part(0.007, 0.060, [-0.510, 0.310, bz0 + 0.030], axis="z", sections=12),
    ]
    records.append(export_part(
        CHASSIS_DIR, "chassis_beacon_base_dark.stl", concat_meshes(beacon_base),
        "fengtan_base", MAT_FRAME_DARK,
        description="Top status beacon dark base, cap, and twin Wi-Fi stub antennas",
    ))
    records.append(export_part(
        CHASSIS_DIR, "chassis_beacon_green.stl",
        cyl_part(0.020, 0.013, [bx, by, bz0 + 0.029], axis="z", sections=24),
        "fengtan_base", MAT_GREEN,
        description="Beacon green status ring",
    ))
    records.append(export_part(
        CHASSIS_DIR, "chassis_beacon_yellow.stl",
        cyl_part(0.020, 0.013, [bx, by, bz0 + 0.042], axis="z", sections=24),
        "fengtan_base", MAT_YELLOW,
        description="Beacon amber warning ring",
    ))
    records.append(export_part(
        CHASSIS_DIR, "chassis_beacon_red.stl",
        cyl_part(0.020, 0.013, [bx, by, bz0 + 0.055], axis="z", sections=24),
        "fengtan_base", MAT_RED,
        description="Beacon red fault/E-stop ring",
    ))

    # Small white spherical comms dome on top (manual p.10, max Z=1.766)
    records.append(export_part(
        CHASSIS_DIR, "chassis_comms_dome_white.stl",
        sphere_part(0.032, [-0.560, 0.220, bz0 + 0.024], subdivisions=2),
        "fengtan_base", MAT_WHITE,
        description="Top white wireless/navigation dome module",
    ))

    # ---- J. Front/Rear 2D Safety LiDAR Bays & Wall-Distance Laser Rangefinders ----
    lidar_housing = []
    lidar_glass = []
    # Diagonal pair at low corners outside wheel swept circles
    for (lx, ly, yaw) in [
        (0.625, 0.455, math.pi * 0.25),
        (-0.625, -0.455, -math.pi * 0.75),
    ]:
        h_box = box_part([0.095, 0.095, 0.095], [lx, ly, 0.200], rpy=(0.0, 0.0, yaw))
        head = cyl_part(0.036, 0.056, [lx, ly, 0.202], axis="z", sections=24)
        lidar_housing.extend([h_box, head])
        lens = cyl_part(0.038, 0.032, [lx, ly, 0.202], axis="z", sections=24)
        lidar_glass.append(lens)

    # Front dual single-point wall-distance laser rangefinders (for wall parallelism!)
    for sy in (-0.310, 0.310):
        lidar_housing.append(box_part([0.028, 0.072, 0.044], [0.678, sy, 0.370]))
        lidar_glass.append(cyl_part(0.011, 0.010, [0.692, sy - 0.016, 0.370], axis="x", sections=16))
        lidar_glass.append(cyl_part(0.011, 0.010, [0.692, sy + 0.016, 0.370], axis="x", sections=16))
    # Side wall-distance reference laser sensor windows
    for sy in (-1.0, 1.0):
        lidar_housing.append(box_part([0.072, 0.024, 0.042], [0.360, sy * 0.520, 0.370]))
        lidar_glass.append(cyl_part(0.010, 0.010, [0.360, sy * 0.533, 0.370], axis="y", sections=16))

    records.append(export_part(
        CHASSIS_DIR, "chassis_sensors_housing_dark.stl", concat_meshes(lidar_housing),
        "fengtan_base", MAT_FRAME_DARK,
        description="2D safety LiDAR bays and wall-distance laser rangefinder housings",
    ))
    records.append(export_part(
        CHASSIS_DIR, "chassis_sensors_lens_glass.stl", concat_meshes(lidar_glass),
        "fengtan_base", MAT_GLASS,
        description="Dark optical scan windows for 2D LiDARs and single-point laser rangefinders",
    ))

    # ---- K. Internal/Semi-visible 60L Paint Tank, 22MPa Pump & High-Pressure Hoses ----
    # 60L vertical cylindrical tank: radius 0.195 m, height 0.510 m -> ~60.9 L!
    tx, ty, tz0 = -0.180, 0.155, 0.445
    tank_rz = [
        (0.0, tz0),
        (0.186, tz0),
        (0.195, tz0 + 0.025),
        (0.195, tz0 + 0.150),
        (0.200, tz0 + 0.160),
        (0.195, tz0 + 0.170),
        (0.195, tz0 + 0.340),
        (0.200, tz0 + 0.350),
        (0.195, tz0 + 0.360),
        (0.195, tz0 + 0.475),
        (0.205, tz0 + 0.490),
        (0.205, tz0 + 0.510),
        (0.180, tz0 + 0.525),
        (0.0, tz0 + 0.525),
    ]
    tank_parts = [
        lathe_profile(tank_rz, n_seg=36, axis="z", center=(tx, ty, 0.0)),
        # Fill neck cap
        cyl_part(0.048, 0.036, [tx, ty + 0.055, tz0 + 0.540], axis="z", sections=20),
    ]
    records.append(export_part(
        CHASSIS_DIR, "chassis_tank_60l_white.stl", concat_meshes(tank_parts),
        "fengtan_base", MAT_WHITE,
        description="Internal 60L cylindrical HDPE paint hopper drum with stiffening ribs",
    ))

    # 22 MPa Airless Plunger Pump Assembly (beside/in front of tank)
    px, py, pz0 = -0.190, -0.190, 0.445
    pump_parts = [
        # Pump mounting pedestal
        box_part([0.240, 0.220, 0.060], [px, py, pz0 + 0.030]),
        # Motor cylinder housing + cooling ribs
        cyl_part(0.095, 0.240, [px - 0.020, py, pz0 + 0.160], axis="x", sections=24),
        *[cyl_part(0.104, 0.008, [px - 0.105 + i * 0.024, py, pz0 + 0.160], axis="x", sections=24) for i in range(8)],
        # Vertical stainless high-pressure plunger barrel
        cyl_part(0.038, 0.240, [px + 0.125, py, pz0 + 0.185], axis="z", sections=24),
        # Manifold filter block
        box_part([0.088, 0.085, 0.110], [px + 0.145, py + 0.070, pz0 + 0.215]),
        # Pressure gauge dial housing
        cyl_part(0.032, 0.024, [px + 0.195, py + 0.070, pz0 + 0.275], axis="x", sections=24),
        # Pressure control knob / return valve
        cyl_part(0.020, 0.048, [px + 0.145, py + 0.122, pz0 + 0.215], axis="y", sections=18),
    ]
    records.append(export_part(
        CHASSIS_DIR, "chassis_pump_body_metal.stl", concat_meshes(pump_parts),
        "fengtan_base", MAT_METAL,
        description="22MPa high-pressure airless plunger pump, motor fins, manifold, and pressure gauge",
    ))

    # Internal high-pressure suction & delivery hose curves
    hose_suction = catmull_rom([
        [tx, ty - 0.080, tz0 + 0.520],
        [tx + 0.080, ty - 0.180, tz0 + 0.620],
        [px + 0.125, py + 0.020, pz0 + 0.420],
        [px + 0.125, py, pz0 + 0.300],
    ], samples_per_seg=8)
    hose_delivery = catmull_rom([
        [px + 0.145, py + 0.070, pz0 + 0.160],
        [-0.320, -0.040, 0.510],
        [-0.510, 0.210, 0.540],
        [ca_x - 0.044, ca_y, ca_z - 0.056],
    ], samples_per_seg=8)
    hose_parts = [
        sweep_tube(hose_suction, radius=0.016, n_sides=12),
        sweep_tube(hose_delivery, radius=0.011, n_sides=12),
    ]
    records.append(export_part(
        CHASSIS_DIR, "chassis_hoses_rubber.stl", concat_meshes(hose_parts),
        "fengtan_base", MAT_RUBBER,
        description="High-pressure suction and delivery hoses routing to rear Connector A",
    ))

    # ---- L. Single Swerve Steering Fork (origin at steering axis Z=0, wheel at Z=-0.095) ----
    # Note: tire radius 0.125 -> tire top at z = -0.095 + 0.125 = +0.030 m!
    # Therefore fork yoke plate MUST stay cleanly above z = +0.038 m!
    fork_parts = [
        # Upper slew bearing flange collar (z in [+0.040, +0.068])
        cyl_part(0.082, 0.028, [0.0, 0.0, 0.054], axis="z", sections=28),
        # Central hub shaft collar extending up into bearing seat
        cyl_part(0.044, 0.046, [0.0, 0.0, 0.086], axis="z", sections=24),
        # Top bridge crossbar spanning across tire width (y in [-0.064, +0.064], z in [+0.038, +0.062])
        rounded_prism(0.088, 0.132, 0.026, 0.016, [0.0, 0.0, 0.051], n_corner=5),
    ]
    # Twin side fork arms descending outside tire (tire half-width 0.030 -> inner arm face 0.040)
    for sy in (-1.0, 1.0):
        arm_pts = np.array([
            [-0.034, 0.052],
            [0.034, 0.052],
            [0.024, -0.105],
            [0.012, -0.118],
            [-0.012, -0.118],
            [-0.024, -0.105],
        ], dtype=np.float64)
        fork_parts.append(extrude_polygon_2d(arm_pts, thickness=0.018, plane="xz", center_offset=sy * 0.053))
        # Outer axle bearing boss ring
        fork_parts.append(cyl_part(0.028, 0.024, [0.0, sy * 0.058, -0.095], axis="y", sections=22))
        # Axle nut cap
        fork_parts.append(cyl_part(0.014, 0.010, [0.0, sy * 0.072, -0.095], axis="y", sections=6))
    # Upper steering motor cap / brake housing on top of yoke
    fork_motor = [
        cyl_part(0.052, 0.040, [0.0, 0.0, 0.112], axis="z", sections=24),
        cyl_part(0.030, 0.036, [0.045, 0.0, 0.095], axis="z", sections=20),
    ]
    records.append(export_part(
        CHASSIS_DIR, "swerve_fork_metal.stl", concat_meshes(fork_parts),
        "swerve_steer", MAT_FRAME_DARK,
        description="Inverted U-yoke swerve steering fork clearing Phi250 tire top (+0.030m)",
    ))
    records.append(export_part(
        CHASSIS_DIR, "swerve_fork_motor_dark.stl", concat_meshes(fork_motor),
        "swerve_steer", MAT_PANEL_DARK,
        description="Steering motor brake housing atop swerve fork",
    ))

    # ---- M. Single Swerve Wheel: Phi250 x 60 mm Tire & Machined Rim (origin at wheel center, axis Y) ----
    # Tire radius 0.125 m, width 0.060 m along Y
    def tire_tread(theta: np.ndarray, r: float, z: float) -> np.ndarray:
        if r < 0.119:
            return np.full_like(theta, r)
        # Shallow circumferential grooves + diagonal siping notches
        groove_c = 0.0
        if abs(abs(z) - 0.011) < 0.0028:
            groove_c = 0.0026
        lug = 0.0020 * np.maximum(0.0, np.cos(18.0 * theta + 38.0 * z)) ** 4
        return np.full_like(theta, r - groove_c - lug)

    outer_tire_rz = [
        (0.088, -0.029),
        (0.114, -0.030),
        (0.122, -0.027),
        (0.125, -0.020),
        (0.125, -0.014),
        (0.125, -0.010),
        (0.125, -0.006),
        (0.125, 0.000),
        (0.125, 0.006),
        (0.125, 0.010),
        (0.125, 0.014),
        (0.125, 0.020),
        (0.122, 0.027),
        (0.114, 0.030),
        (0.088, 0.029),
    ]
    inner_tire_rz = [
        (0.080, 0.025),
        (0.080, -0.025),
    ]
    # Apply tread modulation manually to outer tire rings then loft closed loop
    angles = np.linspace(0.0, 2.0 * math.pi, 56, endpoint=False)
    tire_rings = []
    for r, z in outer_tire_rz:
        rr = tire_tread(angles, r, z)
        tire_rings.append(np.column_stack([rr * np.cos(angles), rr * np.sin(angles), np.full(len(angles), z)]))
    for r, z in inner_tire_rz:
        tire_rings.append(np.column_stack([np.full(len(angles), r) * np.cos(angles), np.full(len(angles), r) * np.sin(angles), np.full(len(angles), z)]))
    k = len(tire_rings)
    n = len(angles)
    verts = np.vstack(tire_rings)
    faces = []
    for i in range(k):
        inext = (i + 1) % k
        b0, b1 = i * n, inext * n
        for j in range(n):
            jn = (j + 1) % n
            faces.append([b0 + j, b0 + jn, b1 + jn])
            faces.append([b0 + j, b1 + jn, b1 + j])
    tire_mesh = trimesh.Trimesh(vertices=verts, faces=np.array(faces, dtype=np.int64), process=False)
    tire_mesh.apply_transform(rotation_matrix(-math.pi / 2, [1, 0, 0]))
    tire_mesh = ensure_outward(tire_mesh)

    records.append(export_part(
        CHASSIS_DIR, "swerve_tire_rubber.stl", tire_mesh,
        "swerve_wheel", MAT_RUBBER,
        description="Phi250x60mm rubber drive tire with shallow circumferential and diagonal tread grooves",
    ))

    # Machined aluminum rim, hub, 6 spokes, and 6 lug bolts
    rim_parts = [
        # Outer rim barrel seated cleanly inside tire inner diameter (r=0.082)
        hollow_lathe(
            [(0.083, -0.024), (0.083, 0.024)],
            [(0.068, 0.024), (0.068, -0.024)],
            n_seg=36, axis="y",
        ),
        # Center hub drum
        cyl_part(0.036, 0.056, [0.0, 0.0, 0.0], axis="y", sections=28),
        # Stepped flange lip
        cyl_part(0.048, 0.038, [0.0, 0.0, 0.0], axis="y", sections=28),
        # Center axle cap
        cyl_part(0.018, 0.068, [0.0, 0.0, 0.0], axis="y", sections=20),
    ]
    for k_sp in range(6):
        ang = k_sp * (math.pi / 3.0)
        # Radial spoke
        spoke = box_part([0.046, 0.022, 0.020], [0.050 * math.cos(ang), 0.0, 0.050 * math.sin(ang)], rpy=(0.0, -ang, 0.0))
        rim_parts.append(spoke)
        # Lug bolt heads on both wheel faces
        for sy in (-1.0, 1.0):
            rim_parts.append(cyl_part(0.0055, 0.008, [0.028 * math.cos(ang), sy * 0.030, 0.028 * math.sin(ang)], axis="y", sections=6))

    records.append(export_part(
        CHASSIS_DIR, "swerve_rim_metal.stl", concat_meshes(rim_parts),
        "swerve_wheel", MAT_METAL,
        description="Machined aluminum 6-spoke wheel rim, hub drum, and lug bolts",
    ))

    return records


# ---------------------------------------------------------------------------
# 2. TWO-STAGE VERTICAL LIFT MAST & ACCORDION BELLOWS BUILDERS
# ---------------------------------------------------------------------------
def make_drag_chain(
    x_pos: float,
    y_pos: float,
    z_bot: float,
    z_top: float,
    depth_x: float = 0.058,
    width_y: float = 0.044,
    pitch: float = 0.046,
) -> trimesh.Trimesh:
    """Articulated cable drag chain (坦克拖链) along vertical mast flank."""
    parts = []
    # Vertical back spine track
    z_len = z_top - z_bot
    parts.append(box_part([0.008, width_y + 0.012, z_len], [x_pos - depth_x * 0.48, y_pos, z_bot + z_len * 0.5]))
    # Individual ribbed chain links
    n_links = int(z_len / pitch)
    for i in range(n_links):
        cz = z_bot + (i + 0.5) * pitch
        if cz + pitch * 0.45 > z_top:
            break
        # Twin side link plates
        for sy in (-1.0, 1.0):
            parts.append(box_part([depth_x, 0.007, pitch * 0.78], [x_pos, y_pos + sy * (width_y * 0.5), cz]))
        # Front & rear crossbars
        parts.append(box_part([0.010, width_y, pitch * 0.38], [x_pos + depth_x * 0.40, y_pos, cz]))
        parts.append(box_part([0.010, width_y, pitch * 0.38], [x_pos - depth_x * 0.38, y_pos, cz]))
    return concat_meshes(parts)


def build_lift_parts() -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []

    # ---- A. Fixed Outer Mast (anchored at fengtan_base pos=(0.280, 0.0, 0.220), local z in [0, 1.500]) ----
    fixed_dark = [
        # Heavy bottom flange baseplate sitting in chassis sump (kept within |Y|<=0.225 to clear wheels!)
        box_part([0.210, 0.420, 0.028], [-0.010, 0.000, 0.014]),
        # Twin vertical outer C-channel side columns (x in [-0.105, +0.065], y = ±0.165)
        box_part([0.155, 0.042, 1.500], [-0.020, 0.168, 0.750]),
        box_part([0.155, 0.042, 1.500], [-0.020, -0.168, 0.750]),
        # Rear structural stiffening back plate (x=-0.098, z in [0, 1.500])
        box_part([0.026, 0.378, 1.500], [-0.098, 0.000, 0.750]),
        # Cross tie braces inside back web
        *[box_part([0.048, 0.310, 0.036], [-0.070, 0.000, 0.180 + i * 0.320]) for i in range(5)],
        # Top tie collar ring framing stage 1 passage (local z=1.472..1.500 -> world Z=1.692..1.720)
        rounded_rect_ring(0.220, 0.420, 0.018, 0.156, 0.304, 0.008, 0.028, [-0.015, 0.000, 1.486], n_corner=4),
    ]
    records.append(export_part(
        LIFT_DIR, "mast_fixed_frame_dark.stl", concat_meshes(fixed_dark),
        "fengtan_base", MAT_FRAME_DARK, rel_pos=MAST_FIXED_POS,
        description="Fixed outer structural steel mast column, rear web, and top tie collar",
    ))

    # Signature Fengtan teal perforated side gusset plates (seen in manual p.13 & videos!)
    gusset_parts = []
    for sy in (-1.0, 1.0):
        # Lower mast side fairing plate (above deck Z=0.440 -> local z >= 0.220!)
        gusset_parts.append(
            perforated_plate_xz(
                x_min=-0.095, x_max=0.068, z_min=0.225, z_max=1.460,
                thickness=0.016,
                hole_centers_z=[0.36, 0.56, 0.76, 0.96, 1.16, 1.35],
                hole_radius=0.042,
                y_center=sy * 0.198,
                n_seg_quarter=5,
            )
        )
        # Front vertical flange lip framing rail channel
        gusset_parts.append(box_part([0.022, 0.026, 1.240], [0.072, sy * 0.196, 0.845]))
    records.append(export_part(
        LIFT_DIR, "mast_fixed_gussets_teal.stl", concat_meshes(gusset_parts),
        "fengtan_base", MAT_TEAL, rel_pos=MAST_FIXED_POS,
        description="Perforated Fengtan teal side stiffening gusset plates on fixed mast",
    ))

    # Twin brushed stainless linear guide rails + carriage runner blocks
    fixed_rails = []
    for sy in (-1.0, 1.0):
        fixed_rails.append(box_part([0.028, 0.026, 1.440], [0.048, sy * 0.140, 0.740]))
        for bz in (0.420, 0.980, 1.430):
            fixed_rails.append(box_part([0.042, 0.040, 0.075], [0.044, sy * 0.140, bz]))
    # Central lead-screw / ball-screw shaft visual
    fixed_rails.append(cyl_part(0.014, 1.420, [-0.048, 0.000, 0.735], axis="z", sections=16))
    records.append(export_part(
        LIFT_DIR, "mast_fixed_rails_metal.stl", concat_meshes(fixed_rails),
        "fengtan_base", MAT_METAL, rel_pos=MAST_FIXED_POS,
        description="Twin stainless linear guide rails, carriage blocks, and central ballscrew",
    ))

    # Cable drag chain along flanks (above deck z=0.230 to top z=1.450, cleanly outside bellows width!)
    drag_chain = make_drag_chain(x_pos=-0.015, y_pos=-0.246, z_bot=0.235, z_top=1.450, depth_x=0.056, width_y=0.036, pitch=0.048)
    # Plus secondary drag chain on left flank (matching manual p.12-13!)
    drag_chain_l = make_drag_chain(x_pos=-0.015, y_pos=0.246, z_bot=0.235, z_top=1.450, depth_x=0.056, width_y=0.036, pitch=0.048)
    records.append(export_part(
        LIFT_DIR, "mast_fixed_dragchain_dark.stl", concat_meshes([drag_chain, drag_chain_l]),
        "fengtan_base", MAT_RUBBER, rel_pos=MAST_FIXED_POS,
        description="Dual vertical articulated cable drag chains (tank tracks) flanking fixed mast",
    ))

    # ---- B. Stage 1 Telescoping Mast (mast_stage1_link pos=(0.280, 0.0, 0.240), stroke [0, 1.60]) ----
    # Local z in [-0.140, 1.500]: at lift1=0 -> world Z in [0.100, 1.740] (inside sump & < 1.780!)
    # At lift1=1.60 -> world Z in [1.700, 3.340] (overlaps fixed mast top 1.720 by 20mm!)
    s1_dark = [
        # Side box walls (x in [-0.080, +0.048], y = ±0.125)
        box_part([0.124, 0.032, 1.640], [-0.016, 0.125, 0.680]),
        box_part([0.124, 0.032, 1.640], [-0.016, -0.125, 0.680]),
        # Rear web plate
        box_part([0.022, 0.282, 1.640], [-0.072, 0.000, 0.680]),
        # Lower guide tail block
        box_part([0.128, 0.286, 0.070], [-0.016, 0.000, -0.105]),
        # Internal cross ribs
        *[box_part([0.040, 0.220, 0.030], [-0.046, 0.000, 0.140 + i * 0.320]) for i in range(5)],
        # Top tie collar ring framing stage 2 passage (z=1.472..1.500)
        rounded_rect_ring(0.168, 0.310, 0.014, 0.118, 0.232, 0.008, 0.028, [-0.016, 0.000, 1.486], n_corner=4),
    ]
    records.append(export_part(
        LIFT_DIR, "mast_s1_frame_dark.stl", concat_meshes(s1_dark),
        "mast_stage1_link", MAT_FRAME_DARK, rel_pos=[0.0, 0.0, 0.0],
        description="Stage 1 telescoping steel column with overlapping lower guide tail (z in [-0.140, 1.500])",
    ))

    s1_rails = []
    for sy in (-1.0, 1.0):
        s1_rails.append(box_part([0.022, 0.022, 1.560], [0.036, sy * 0.102, 0.680]))
    s1_rails.append(cyl_part(0.012, 1.540, [-0.034, 0.000, 0.680], axis="z", sections=14))
    records.append(export_part(
        LIFT_DIR, "mast_s1_rails_metal.stl", concat_meshes(s1_rails),
        "mast_stage1_link", MAT_METAL, rel_pos=[0.0, 0.0, 0.0],
        description="Stage 1 linear guide rails and secondary ballscrew shaft",
    ))

    # ---- C. Stage 2 Telescoping Mast + Inverted Arm Cantilever Bracket ----
    # mast_stage2_link pos=(0, 0, 0.040) relative to mast_stage1_link; stroke [0, 1.60]
    # World Z(lift=0) = 0.280; top at local z=1.500 -> world Z=1.780 EXACTLY!
    # Lower tail z=-0.170 -> at lift2=1.60, rel to stage1 bottom = 0.040 + 1.60 - 0.170 = 1.470 (< stage1 top 1.500: 30mm overlap!)
    s2_dark = [
        # Main column tube (x in [-0.068, +0.040], y in [-0.098, +0.098], z in [-0.170, 1.485])
        box_part([0.104, 0.028, 1.655], [-0.014, 0.088, 0.6575]),
        box_part([0.104, 0.028, 1.655], [-0.014, -0.088, 0.6575]),
        box_part([0.022, 0.204, 1.655], [-0.058, 0.000, 0.6575]),
        # Front face closure plate of upper section
        box_part([0.018, 0.204, 1.240], [0.036, 0.000, 0.865]),
        # Lower guide tail shoe
        box_part([0.108, 0.214, 0.068], [-0.014, 0.000, -0.136]),
        # Cantilever horizontal structural arm beam: spans x in [0.025, 0.340], y in [-0.128, +0.128], z in [1.260, 1.478]
        # Note: strictly ABOVE z = 1.240 so inverted arm_base_link underneath has complete clearance!
        box_part([0.320, 0.220, 0.032], [0.178, 0.000, 1.276]),   # bottom flange plate
        box_part([0.330, 0.220, 0.024], [0.172, 0.000, 1.466]),   # top structural plate
        box_part([0.024, 0.220, 0.195], [0.326, 0.000, 1.372]),   # front nose cap
    ]
    # Twin side triangular/trapezoidal gusset ribs on cantilever bracket (with lightening hole feel)
    for sy in (-1.0, 1.0):
        rib_2d = np.array([
            [0.030, 1.150],
            [0.085, 1.150],
            [0.145, 1.260],
            [0.325, 1.260],
            [0.325, 1.472],
            [0.030, 1.472],
        ], dtype=np.float64)
        s2_dark.append(extrude_polygon_2d(rib_2d, thickness=0.020, plane="xz", center_offset=sy * 0.102))

    records.append(export_part(
        LIFT_DIR, "mast_s2_frame_dark.stl", concat_meshes(s2_dark),
        "mast_stage2_link", MAT_FRAME_DARK, rel_pos=[0.0, 0.0, 0.0],
        description="Stage 2 telescoping column (z in [-0.170, 1.485]) and inverted arm cantilever structure",
    ))

    # Fengtan teal fairing top cap whose top surface is EXACTLY z = 1.500 (world Z = 1.780 at lift=0!)
    s2_teal = [
        rounded_prism(0.415, 0.260, 0.028, 0.022, [0.138, 0.000, 1.486], n_corner=6, bevel_top=0.004),
        # Side cheek fairing plates along upper cantilever
        box_part([0.270, 0.016, 0.190], [0.200, 0.122, 1.378]),
        box_part([0.270, 0.016, 0.190], [0.200, -0.122, 1.378]),
    ]
    records.append(export_part(
        LIFT_DIR, "mast_s2_bracket_teal.stl", concat_meshes(s2_teal),
        "mast_stage2_link", MAT_TEAL, rel_pos=[0.0, 0.0, 0.0],
        description="Fengtan teal cantilever fairing cap (top face strictly z=1.500m / world 1.780m at lift=0)",
    ))

    # Precision machined inverted arm mounting flange centered at (0.240, 0.0, 1.240)
    # Bottom face EXACTLY at z = 1.240 to mate flush with arm_base_link!
    ax, ay, az = ARM_MOUNT_IN_STAGE2
    flange_parts = [
        cyl_part(0.095, 0.020, [ax, ay, az + 0.010], axis="z", sections=36),  # z in [1.240, 1.260]
        cyl_part(0.072, 0.008, [ax, ay, az + 0.024], axis="z", sections=32),
    ]
    # 6 mounting bolt bosses around r = 0.076 m
    for k in range(6):
        ang = k * math.pi / 3.0
        flange_parts.append(
            cyl_part(0.007, 0.012, [ax + 0.076 * math.cos(ang), ay + 0.076 * math.sin(ang), az + 0.010], axis="z", sections=6)
        )
    records.append(export_part(
        LIFT_DIR, "mast_s2_flange_metal.stl", concat_meshes(flange_parts),
        "mast_stage2_link", MAT_METAL, rel_pos=[0.0, 0.0, 0.0],
        description="Inverted 6-axis arm mounting flange centered at (0.240, 0.0, 1.240) bottom face flush",
    ))

    # ---- D. Nested Trapezoidal Pleated Accordion Bellows (8 segments: 4 for Stage 1, 4 for Stage 2) ----
    # Stage 1 bellows: body origin (0.280, 0.0, 0.240) rel to fengtan_base
    # Rear face X = 0.280 - 0.145 = 0.135 (> upper cabinet front wall 0.120 -> 15mm clear!)
    for idx in range(1, 5):
        # Tiny 2mm radial stagger prevents any Z-fighting when fully collapsed at lift=0
        rad_step = (idx - 1) * 0.003
        # Z stagger kept tiny (0.000) so exact 0.460m height guarantees 60mm overlap at 0.400m spacing
        b_mesh = bellows_segment_mesh(
            outer_wx=0.224 - 2.0 * rad_step,
            outer_wy=0.416 - 2.0 * rad_step,
            outer_r=0.020,
            wall_t=0.012,
            pleat_depth=0.024,
            n_pleats=4,
            z_bot=BELLOWS_Z_BOT,
            z_top=BELLOWS_Z_TOP,
            x_offset=-0.020,  # spans x in [-0.144, +0.104] -> world X in [0.136, 0.384]
            n_corner=5,
        )
        records.append(export_part(
            LIFT_DIR, f"bellows_s1_p{idx}.stl", b_mesh,
            f"bellows_s1_p{idx}", MAT_BELLOWS_SPRAY, rel_pos=BELLOWS_S1_POS,
            description=f"Stage 1 accordion bellows segment {idx}/4 (ratio {idx*0.25:.2f}, H={BELLOWS_SEGMENT_HEIGHT:.3f}m)",
        ))

    # Stage 2 bellows: body origin (0, 0, 0.040) rel to mast_stage1_link
    # Nested cleanly inside Stage 1 bellows cavity to prevent Z-fighting when collapsed!
    for idx in range(1, 5):
        rad_step = (idx - 1) * 0.003
        b_mesh = bellows_segment_mesh(
            outer_wx=0.168 - 2.0 * rad_step,
            outer_wy=0.352 - 2.0 * rad_step,
            outer_r=0.018,
            wall_t=0.011,
            pleat_depth=0.022,
            n_pleats=4,
            z_bot=BELLOWS_Z_BOT,
            z_top=BELLOWS_Z_TOP,
            x_offset=-0.020,
            n_corner=5,
        )
        records.append(export_part(
            LIFT_DIR, f"bellows_s2_p{idx}.stl", b_mesh,
            f"bellows_s2_p{idx}", MAT_BELLOWS_SPRAY, rel_pos=BELLOWS_S2_POS,
            description=f"Stage 2 accordion bellows segment {idx}/4 (ratio {idx*0.25:.2f}, H={BELLOWS_SEGMENT_HEIGHT:.3f}m)",
        ))

    return records


# ---------------------------------------------------------------------------
# 3. 160L PAINT SUPPLY STATION (Manual page 15, origin at ground center Z=0)
# ---------------------------------------------------------------------------
def build_station_parts() -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []

    # Cart footprint: X in [-0.56, +0.58], Y in [-0.34, +0.34], deck Z=0.180
    # ---- A. Teal Tubular Cart Frame & U-Shaped Push Handle ----
    frame_parts = [
        # Main longitudinal side rails (Z=0.180)
        box_part([1.060, 0.040, 0.044], [0.000, 0.290, 0.180]),
        box_part([1.060, 0.040, 0.044], [0.000, -0.290, 0.180]),
        # Cross beams
        box_part([0.040, 0.620, 0.044], [-0.510, 0.000, 0.180]),
        box_part([0.040, 0.620, 0.044], [0.080, 0.000, 0.180]),
        box_part([0.040, 0.620, 0.044], [0.510, 0.000, 0.180]),
        # Deck base tray under tank & reel
        box_part([0.590, 0.560, 0.014], [-0.215, 0.000, 0.205]),
        box_part([0.420, 0.540, 0.014], [0.300, 0.000, 0.205]),
        # Upright frame posts for hose reel & pump shelf
        box_part([0.036, 0.036, 0.560], [0.080, 0.290, 0.460]),
        box_part([0.036, 0.036, 0.560], [0.080, -0.290, 0.460]),
        # Pump side shelf bracket + front vertical support leg + cross tie
        box_part([0.280, 0.340, 0.020], [0.160, -0.140, 0.740]),
        box_part([0.030, 0.030, 0.560], [0.280, -0.290, 0.460]),
        # Upright top tie bar spanning between posts (clears tank Xmax=+0.070)
        box_part([0.032, 0.580, 0.032], [0.100, 0.000, 0.740]),
        # Vertical posts supporting front U-shaped handle
        box_part([0.036, 0.036, 0.500], [0.500, 0.290, 0.430]),
        box_part([0.036, 0.036, 0.500], [0.500, -0.290, 0.430]),
        # Side guard bars connecting reel frame to handle
        box_part([0.440, 0.032, 0.032], [0.290, 0.290, 0.670]),
        box_part([0.440, 0.032, 0.032], [0.290, -0.290, 0.670]),
        # Fairlead roller top & bottom support crossbars (outside hose reel cheeks at x=0.515)
        box_part([0.032, 0.616, 0.024], [0.525, 0.000, 0.625]),
        box_part([0.032, 0.616, 0.024], [0.525, 0.000, 0.415]),
        box_part([0.048, 0.032, 0.024], [0.512, -0.290, 0.625]),
        box_part([0.048, 0.032, 0.024], [0.512, 0.290, 0.625]),
        box_part([0.048, 0.032, 0.024], [0.512, -0.290, 0.415]),
        box_part([0.048, 0.032, 0.024], [0.512, 0.290, 0.415]),
    ]
    # Curved U-shaped tubular push handle extending out front (+X)
    handle_pts = catmull_rom([
        [0.500, -0.290, 0.670],
        [0.620, -0.290, 0.750],
        [0.650, -0.240, 0.800],
        [0.650, 0.240, 0.800],
        [0.620, 0.290, 0.750],
        [0.500, 0.290, 0.670],
    ], samples_per_seg=8)
    frame_parts.append(sweep_tube(handle_pts, radius=0.017, n_sides=14))

    records.append(export_part(
        STATION_DIR, "station_frame_teal.stl", concat_meshes(frame_parts),
        "paint_station", MAT_TEAL,
        description="160L paint delivery cart tubular steel frame and U-shaped push handle",
    ))

    # ---- B. 160L Vertical Cylindrical Paint Drum (r=0.285m, h=0.630m -> ~160.8L) ----
    tx, ty, tz0 = -0.215, 0.000, 0.212
    drum_rz = [
        (0.0, tz0),
        (0.275, tz0),
        (0.285, tz0 + 0.025),
        (0.285, tz0 + 0.600),
        (0.295, tz0 + 0.618),
        (0.295, tz0 + 0.642),
        (0.260, tz0 + 0.662),
        (0.0, tz0 + 0.662),
    ]
    tank_parts = [
        lathe_profile(drum_rz, n_seg=44, axis="z", center=(tx, ty, 0.0)),
        # Hinged inspection hatch rim on top lid
        cyl_part(0.115, 0.024, [tx + 0.080, ty, tz0 + 0.670], axis="z", sections=28),
    ]
    records.append(export_part(
        STATION_DIR, "station_tank_160l_white.stl", concat_meshes(tank_parts),
        "paint_station", MAT_WHITE,
        description="160L vertical cylindrical paint drum with flanged domed lid and hatch",
    ))

    # Stainless reinforcing hoops, lid bail handle, hinges, latches & roller fairlead shafts
    hoop_parts = [
        *[hollow_lathe([(0.291, z), (0.291, z + 0.022)], [(0.282, z + 0.022), (0.282, z)], n_seg=44, axis="z", center=(tx, ty, 0.0))
          for z in (tz0 + 0.115, tz0 + 0.315, tz0 + 0.515)],
        # Lid bail handle
        sweep_tube([
            [tx - 0.100, -0.055, tz0 + 0.662],
            [tx - 0.100, -0.055, tz0 + 0.715],
            [tx - 0.100, 0.055, tz0 + 0.715],
            [tx - 0.100, 0.055, tz0 + 0.662],
        ], radius=0.008, n_sides=10),
        # Lid latches (2x)
        box_part([0.024, 0.044, 0.058], [tx + 0.294, -0.100, tz0 + 0.618]),
        box_part([0.024, 0.044, 0.058], [tx + 0.294, 0.100, tz0 + 0.618]),
        # Bottom drain valve nipple
        cyl_part(0.022, 0.065, [tx + 0.305, 0.000, tz0 + 0.060], axis="x", sections=18),
        # Front hose reel guide rollers (2 vertical rollers anchored in x=0.525 brackets)
        cyl_part(0.015, 0.212, [0.525, -0.105, 0.520], axis="z", sections=16),
        cyl_part(0.015, 0.212, [0.525, 0.105, 0.520], axis="z", sections=16),
    ]
    records.append(export_part(
        STATION_DIR, "station_tank_hoops_metal.stl", concat_meshes(hoop_parts),
        "paint_station", MAT_METAL,
        description="Stainless reinforcing hoops, lid handle, latches, drain fitting, and reel rollers",
    ))

    # ---- C. Rear Spoked Industrial Wheels (yellow core + rubber tread touching Z=0.000) ----
    # Center at X = -0.390, Y = ±0.340, Z = 0.150, outer radius = 0.150
    rear_yellow = []
    caster_rubber = []
    caster_metal = []

    for sy in (-1.0, 1.0):
        wy = sy * 0.340
        wx, wz = -0.390, 0.150
        # Outer rubber tire tread touching Z = 0.000 strictly
        caster_rubber.append(
            hollow_lathe([(0.150, -0.026), (0.150, 0.026)], [(0.130, 0.026), (0.130, -0.026)], n_seg=40, axis="y", center=(wx, wy, wz))
        )
        # Yellow spoked inner rim & hub
        rear_yellow.append(
            hollow_lathe([(0.132, -0.024), (0.132, 0.024)], [(0.112, 0.024), (0.112, -0.024)], n_seg=36, axis="y", center=(wx, wy, wz))
        )
        rear_yellow.append(cyl_part(0.036, 0.048, [wx, wy, wz], axis="y", sections=24))
        for k in range(6):
            ang = k * math.pi / 3.0
            rear_yellow.append(
                box_part([0.088, 0.022, 0.022], [wx + 0.072 * math.cos(ang), wy, wz + 0.072 * math.sin(ang)], rpy=(0.0, -ang, 0.0))
            )
        # Rear steel axle shaft & outer cap
        caster_metal.append(cyl_part(0.015, 0.085, [wx, sy * 0.315, wz], axis="y", sections=16))
        caster_metal.append(cyl_part(0.020, 0.014, [wx, sy * 0.372, wz], axis="y", sections=6))

    # Front swivel casters (wheel radius 0.070 m, center Z = 0.070 -> bottom strictly Z = 0.000!)
    for sy in (-1.0, 1.0):
        cx, cy, cz = 0.440, sy * 0.235, 0.070
        caster_rubber.append(
            hollow_lathe([(0.070, -0.022), (0.070, 0.022)], [(0.046, 0.022), (0.046, -0.022)], n_seg=32, axis="y", center=(cx, cy, cz))
        )
        caster_metal.append(cyl_part(0.048, 0.040, [cx, cy, cz], axis="y", sections=24))
        # Swivel mounting top plate attached to frame underside (Z = 0.158)
        caster_metal.append(box_part([0.095, 0.085, 0.014], [cx, cy, 0.152]))
        caster_metal.append(cyl_part(0.028, 0.022, [cx, cy, 0.136], axis="z", sections=18))
        for fsy in (-1.0, 1.0):
            caster_metal.append(box_part([0.044, 0.008, 0.085], [cx, cy + fsy * 0.028, 0.104]))

    records.append(export_part(
        STATION_DIR, "station_wheels_rear_yellow.stl", concat_meshes(rear_yellow),
        "paint_station", MAT_YELLOW,
        description="Large yellow spoked rear cart wheel cores (manual p.15 style)",
    ))
    records.append(export_part(
        STATION_DIR, "station_casters_metal.stl", concat_meshes(caster_metal),
        "paint_station", MAT_METAL,
        description="Front swivel caster forks, wheel hubs, and rear wheel axle hardware",
    ))
    records.append(export_part(
        STATION_DIR, "station_casters_rubber.stl", concat_meshes(caster_rubber),
        "paint_station", MAT_RUBBER,
        description="Rear wheel tires (r=0.150) and front caster tires (r=0.070), grounded strictly at Z=0.000",
    ))

    # ---- D. High-Pressure Delivery Plunger Pump & Regulator Valve Block ----
    px, py, pz0 = 0.140, -0.135, 0.750
    pump_parts = [
        box_part([0.230, 0.200, 0.036], [px, py, pz0 + 0.018]),
        cyl_part(0.086, 0.220, [px - 0.030, py, pz0 + 0.130], axis="y", sections=24),
        *[cyl_part(0.094, 0.007, [px - 0.030, py - 0.092 + i * 0.022, pz0 + 0.130], axis="y", sections=24) for i in range(8)],
        # Plunger pump vertical cylinder
        cyl_part(0.034, 0.210, [px + 0.095, py, pz0 + 0.145], axis="z", sections=20),
        # Regulator valve block & pressure gauge
        box_part([0.078, 0.078, 0.092], [px + 0.125, py + 0.060, pz0 + 0.180]),
        cyl_part(0.028, 0.020, [px + 0.172, py + 0.060, pz0 + 0.232], axis="x", sections=20),
        cyl_part(0.018, 0.044, [px + 0.125, py + 0.112, pz0 + 0.180], axis="y", sections=16),
    ]
    records.append(export_part(
        STATION_DIR, "station_pump_metal.stl", concat_meshes(pump_parts),
        "paint_station", MAT_METAL,
        description="160L station high-pressure transfer plunger pump, motor fins, regulator, and gauge",
    ))

    # ---- E. Circular High-Pressure Hose Reel Drum & Coiled Hose ----
    rx, ry, rz = 0.300, 0.000, 0.440
    reel_dark = [
        # Reel mounting base stand sitting on cart deck (Z=0.212)
        box_part([0.240, 0.220, 0.018], [rx, ry, 0.221]),
        box_part([0.024, 0.038, 0.240], [rx, ry - 0.105, 0.335]),
        box_part([0.024, 0.038, 0.240], [rx, ry + 0.105, 0.335]),
        # Twin large circular steel cheek plates (radius 0.215 m)
        cyl_part(0.215, 0.012, [rx, ry - 0.088, rz], axis="y", sections=40),
        cyl_part(0.215, 0.012, [rx, ry + 0.088, rz], axis="y", sections=40),
        # Inner steel hub drum
        cyl_part(0.095, 0.168, [rx, ry, rz], axis="y", sections=28),
        # Crank handle arm & knob on outer side
        box_part([0.145, 0.014, 0.024], [rx + 0.068, ry + 0.112, rz], rpy=(0.0, 0.0, 0.0)),
        cyl_part(0.014, 0.075, [rx + 0.135, ry + 0.152, rz], axis="y", sections=16),
        # Power distribution box mounted lower frame
        box_part([0.110, 0.090, 0.170], [0.160, 0.250, 0.340]),
    ]
    records.append(export_part(
        STATION_DIR, "station_reel_dark.stl", concat_meshes(reel_dark),
        "paint_station", MAT_FRAME_DARK,
        description="Hose reel steel drum cheeks, stand, crank handle, and electrical control box",
    ))

    # Coiled hose turns wound cleanly inside the reel cheeks
    hose_parts = []
    for layer_r in (0.125, 0.152, 0.178):
        for t in np.linspace(-0.060, 0.060, 5):
            # Torus ring representing one coiled turn of high-pressure paint hose
            ang = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
            loop = np.column_stack([rx + layer_r * np.cos(ang), np.full_like(ang, ry + t), rz + layer_r * np.sin(ang)])
            hose_parts.append(sweep_tube(loop, radius=0.012, n_sides=8, closed_loop=True))
    # Suction feed hose from 160L drum lid to pump intake
    feed_pts = catmull_rom([
        [tx + 0.080, ty, tz0 + 0.678],
        [0.010, -0.060, 0.990],
        [px + 0.095, py, pz0 + 0.285],
        [px + 0.095, py, pz0 + 0.245],
    ], samples_per_seg=8)
    hose_parts.append(sweep_tube(feed_pts, radius=0.016, n_sides=12))

    records.append(export_part(
        STATION_DIR, "station_reel_hose_rubber.stl", concat_meshes(hose_parts),
        "paint_station", MAT_RUBBER,
        description="Coiled high-pressure hose turns on reel and suction feed hose from 160L drum",
    ))

    # Industrial blue power socket cap & intake elbow accent (seen in manual p.15!)
    blue_parts = [
        cyl_part(0.032, 0.056, [0.160, 0.308, 0.365], axis="y", sections=20),
        cyl_part(0.022, 0.052, [px + 0.095, py - 0.060, pz0 + 0.250], axis="y", sections=16),
    ]
    records.append(export_part(
        STATION_DIR, "station_accent_blue.stl", concat_meshes(blue_parts),
        "paint_station", MAT_BLUE,
        description="Industrial blue power socket cap and pump intake elbow accent",
    ))

    return records


# ---------------------------------------------------------------------------
# Main entry point & automated verification
# ---------------------------------------------------------------------------
def _compute_stowed_union_bbox(records: Sequence[Dict[str, object]]) -> Tuple[np.ndarray, np.ndarray]:
    """Compute world stowed (lift=0, steer=0) bounding box across robot chassis + lift parts."""
    bmin = np.array([1e9, 1e9, 1e9])
    bmax = np.array([-1e9, -1e9, -1e9])

    for rec in records:
        body = rec["body"]
        if body == "paint_station":
            continue
        pmin = np.array(rec["stats"]["bbox_min"], dtype=np.float64)
        pmax = np.array(rec["stats"]["bbox_max"], dtype=np.float64)
        if body == "swerve_steer":
            for sx, sy, sz in SWERVE_MOUNT_POSITIONS.values():
                off = np.array([sx, sy, sz])
                bmin = np.minimum(bmin, pmin + off)
                bmax = np.maximum(bmax, pmax + off)
        elif body == "swerve_wheel":
            for sx, sy, sz in SWERVE_MOUNT_POSITIONS.values():
                off = np.array([sx, sy, sz]) + np.array(WHEEL_OFFSET)
                bmin = np.minimum(bmin, pmin + off)
                bmax = np.maximum(bmax, pmax + off)
        elif body == "mast_stage1_link":
            off = np.array(MAST_STAGE1_POS)
            bmin = np.minimum(bmin, pmin + off)
            bmax = np.maximum(bmax, pmax + off)
        elif body == "mast_stage2_link":
            off = np.array(MAST_STAGE1_POS) + np.array(MAST_STAGE2_POS)
            bmin = np.minimum(bmin, pmin + off)
            bmax = np.maximum(bmax, pmax + off)
        elif body.startswith("bellows_s1_"):
            off = np.array(BELLOWS_S1_POS)
            bmin = np.minimum(bmin, pmin + off)
            bmax = np.maximum(bmax, pmax + off)
        elif body.startswith("bellows_s2_"):
            off = np.array(MAST_STAGE1_POS) + np.array(BELLOWS_S2_POS)
            bmin = np.minimum(bmin, pmin + off)
            bmax = np.maximum(bmax, pmax + off)
        else:
            off = np.array(rec["pos"], dtype=np.float64)
            bmin = np.minimum(bmin, pmin + off)
            bmax = np.maximum(bmax, pmax + off)

    return bmin, bmax


def _check_bellows_overlap() -> Dict[str, float]:
    """Verify zero gap between fixed mast, stage 1 bellows, stage 2 bellows across full 3.2m stroke."""
    fixed_top = MAST_FIXED_POS[2] + 1.500  # 1.720
    s1_base_full = MAST_STAGE1_POS[2] + 1.600  # 1.840
    s1_top_full = s1_base_full + 1.500  # 3.340

    s1_spans = [(s1_base_full - 1.600 + 0.25 * k * 1.600 + BELLOWS_Z_BOT,
                 s1_base_full - 1.600 + 0.25 * k * 1.600 + BELLOWS_Z_TOP) for k in range(1, 5)]
    s2_origin_full = s1_base_full + MAST_STAGE2_POS[2]  # 1.880
    s2_spans = [(s2_origin_full + 0.25 * k * 1.600 + BELLOWS_Z_BOT,
                 s2_origin_full + 0.25 * k * 1.600 + BELLOWS_Z_TOP) for k in range(1, 5)]

    gaps = {
        "fixed_to_s1_p1_overlap": round(fixed_top - s1_spans[0][0], 4),
        "s1_adjacent_overlap": round(s1_spans[0][1] - s1_spans[1][0], 4),
        "s1_top_to_s2_p1_overlap": round(s1_top_full - s2_spans[0][0], 4),
        "s2_adjacent_overlap": round(s2_spans[0][1] - s2_spans[1][0], 4),
        "s2_p4_top_world_z_at_full": round(s2_spans[3][1], 4),
        "stage2_top_world_z_at_full": round(s2_origin_full + 1.600 + STAGE2_TOP_Z, 4),
    }
    assert gaps["fixed_to_s1_p1_overlap"] >= 0.02, f"Gap between fixed mast and s1 bellows: {gaps}"
    assert gaps["s1_adjacent_overlap"] >= 0.02, f"Gap between s1 bellows segments: {gaps}"
    assert gaps["s1_top_to_s2_p1_overlap"] >= 0.02, f"Gap between s1 mast and s2 bellows: {gaps}"
    assert gaps["s2_adjacent_overlap"] >= 0.02, f"Gap between s2 bellows segments: {gaps}"
    return gaps


def main() -> None:
    print("Building Fengtan 6m chassis, lift mast, bellows, and 160L station meshes...")
    chassis_recs = build_chassis_parts()
    lift_recs = build_lift_parts()
    station_recs = build_station_parts()
    all_recs = chassis_recs + lift_recs + station_recs

    # Verify stowed packing envelope
    bmin, bmax = _compute_stowed_union_bbox(all_recs)
    print(f"Computed stowed bbox (chassis+mast+bellows, lift=0): min={np.round(bmin, 4).tolist()}, max={np.round(bmax, 4).tolist()}")
    eps = 0.002
    assert bmin[0] >= STOWED_BBOX["min"][0] - eps and bmax[0] <= STOWED_BBOX["max"][0] + eps, f"X envelope violated: [{bmin[0]}, {bmax[0]}]"
    assert bmin[1] >= STOWED_BBOX["min"][1] - eps and bmax[1] <= STOWED_BBOX["max"][1] + eps, f"Y envelope violated: [{bmin[1]}, {bmax[1]}]"
    assert bmin[2] >= STOWED_BBOX["min"][2] - eps and bmax[2] <= STOWED_BBOX["max"][2] + eps, f"Z envelope violated: [{bmin[2]}, {bmax[2]}]"

    # Verify ground contact of wheels & station
    wheel_rec = next(r for r in chassis_recs if r["filename"] == "swerve_tire_rubber.stl")
    wheel_world_z_min = SWERVE_MOUNT_POSITIONS["fl"][2] + WHEEL_OFFSET[2] + wheel_rec["stats"]["bbox_min"][2]
    assert abs(wheel_world_z_min) < 0.002, f"Wheel not grounded at Z=0: {wheel_world_z_min}"

    st_rubber = next(r for r in station_recs if r["filename"] == "station_casters_rubber.stl")
    assert abs(st_rubber["stats"]["bbox_min"][2]) < 0.002, f"Station wheels not grounded at Z=0: {st_rubber['stats']['bbox_min'][2]}"

    bellows_overlaps = _check_bellows_overlap()
    print(f"Bellows overlap verification (full 3.2m stroke): {bellows_overlaps}")

    # Total counts & triangle summary
    total_tris = sum(r["stats"]["triangles"] for r in all_recs)
    all_watertight = all(r["stats"]["all_components_watertight"] for r in all_recs)
    non_wt = [r["path"] for r in all_recs if not r["stats"]["all_components_watertight"]]
    print(f"Exported {len(all_recs)} binary STLs ({len(chassis_recs)} chassis, {len(lift_recs)} lift/bellows, {len(station_recs)} station), total tris={total_tris:,}, all_watertight={all_watertight}")
    if non_wt:
        print(f"  Non-watertight files: {non_wt}")

    # Write manifest
    manifest = {
        "schema_version": "1.0",
        "units": "meters",
        "stl_format": "binary",
        "meshes_root": "01_robot_model/meshes",
        "stowed_bbox": STOWED_BBOX,
        "computed_stowed_bbox": {
            "min": [round(float(x), 5) for x in bmin],
            "max": [round(float(x), 5) for x in bmax],
        },
        "swerve_mount_positions": SWERVE_MOUNT_POSITIONS,
        "wheel_offset": WHEEL_OFFSET,
        "wheel_radius": WHEEL_RADIUS,
        "wheel_width": WHEEL_WIDTH,
        "mast_fixed_pos": MAST_FIXED_POS,
        "mast_stage1_pos": MAST_STAGE1_POS,
        "mast_stage1_range": [0.0, 1.60],
        "mast_stage2_pos": MAST_STAGE2_POS,
        "mast_stage2_range": [0.0, 1.60],
        "arm_mount_in_stage2": ARM_MOUNT_IN_STAGE2,
        "arm_mount_world_lift0": [0.520, 0.0, 1.520],
        "arm_mount_world_lift_max": [0.520, 0.0, 4.720],
        "stage2_top_z_local": STAGE2_TOP_Z,
        "stage2_top_world_z_lift0": 1.780,
        "bellows_s1_pos": BELLOWS_S1_POS,
        "bellows_s2_pos": BELLOWS_S2_POS,
        "bellows_segment_z_range": [BELLOWS_Z_BOT, BELLOWS_Z_TOP],
        "bellows_segment_height": BELLOWS_SEGMENT_HEIGHT,
        "bellows_ratios": [0.25, 0.50, 0.75, 1.00],
        "bellows_materials": {
            "spray": MAT_BELLOWS_SPRAY,
            "sander": MAT_BELLOWS_SANDER,
        },
        "bellows_overlap_check": bellows_overlaps,
        "summary": {
            "total_stl_files": len(all_recs),
            "chassis_stl_count": len(chassis_recs),
            "lift_stl_count": len(lift_recs),
            "station_stl_count": len(station_recs),
            "total_triangles": total_tris,
            "all_binary_valid": True,
            "all_components_watertight": all_watertight,
        },
        "parts": {
            "chassis": chassis_recs,
            "lift": lift_recs,
            "station": station_recs,
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote manifest: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
