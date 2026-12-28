#!/usr/bin/env python3
"""
Parametric CAD-grade Binary STL mesh generator for the Fengtan 6m Robot:
  - Inverted 6-DOF collaborative robot arm (effective reach ~0.920 m)
  - FT-P320 airless spray end-effector (teal guard, 180KG servo, horn, AK47 gun, trigger, FT-011 duckbill, 827 nozzle)
  - Phi-225mm disc sander end-effector (dual guide rods, helical spring, dual lasers, 2-axis gimbal, vacuum shroud, brush skirt, perforated disc)

All meshes:
  - Binary STL format, units: meters
  - Strictly watertight/consistent outward normals (right-hand winding)
  - Zero degenerate triangles (area > 1e-10 m^2)
  - Split by material/color for independent CooSim Nanite UMaterials
  - Exact joint-center local origins matching the Fengtan kinematic contract

Outputs:
  - meshes/arm/*.stl
  - meshes/tools/*.stl
  - meshes/arm_manifest.json
"""

from __future__ import annotations

import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import trimesh
from trimesh.transformations import rotation_matrix, translation_matrix


SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_DIR = SCRIPT_DIR.parent
MESHES_DIR = MODEL_DIR / "meshes"
ARM_DIR = MESHES_DIR / "arm"
TOOLS_DIR = MESHES_DIR / "tools"
MANIFEST_PATH = MESHES_DIR / "arm_manifest.json"


# ---------------------------------------------------------------------------
# Color / Material Palette (calibrated to Fengtan manual & reference videos)
# ---------------------------------------------------------------------------
MATERIALS: Dict[str, List[float]] = {
    "mat_arm_body": [0.84, 0.86, 0.88, 1.0],         # Light cool grey-white cobot housing
    "mat_arm_sleeve": [0.91, 0.91, 0.89, 1.0],       # White/light-grey anti-paint protective sleeve
    "mat_arm_joint_ring": [0.20, 0.22, 0.25, 1.0],   # Dark graphite joint trim & end caps
    "mat_arm_clamp_black": [0.09, 0.095, 0.105, 1.0],# Black rubber hose, clamps, seals
    "mat_fengtan_teal": [0.157, 0.588, 0.596, 1.0],  # Signature Fengtan teal (#289698)
    "mat_nozzle_guard": [0.125, 0.490, 0.510, 1.0],  # Deeper teal FT-011 duckbill guard
    "mat_nozzle_tip": [0.15, 0.16, 0.18, 1.0],       # Tungsten/black 827 airless nozzle tip
    "mat_metal_stainless": [0.78, 0.80, 0.83, 1.0],  # Brushed stainless steel (AK47 gun, bolts)
    "mat_metal_chrome": [0.86, 0.88, 0.91, 1.0],     # Polished chrome (guide rods, spring)
    "mat_metal_dark_alu": [0.22, 0.24, 0.27, 1.0],   # Dark anodized aluminum (flange, servo, motor)
    "mat_metal_silver": [0.68, 0.71, 0.75, 1.0],     # Satin silver aluminum (horn, gimbal ring)
    "mat_brass_connector": [0.76, 0.62, 0.30, 1.0],  # Aviation plug / brass fitting accent
    "mat_brush_black": [0.07, 0.075, 0.085, 1.0],    # Nylon annular dust brush skirt
    "mat_hose_grey": [0.62, 0.64, 0.67, 1.0],        # Corrugated silver-grey vacuum hose
    "mat_laser_red": [0.95, 0.08, 0.08, 1.0],        # Red laser alignment emitter lens
    "mat_status_led": [0.10, 0.88, 0.58, 1.0],       # Green-teal end status indicator LED
    "mat_foam_pad": [0.20, 0.21, 0.23, 1.0],         # Dark grey foam backing pad
    "mat_sandpaper": [0.78, 0.73, 0.65, 1.0],        # Abrasive beige sandpaper face
}


# ---------------------------------------------------------------------------
# Transform & Cleanliness Utilities
# ---------------------------------------------------------------------------
def tf_matrix(
    pos: Sequence[float] = (0.0, 0.0, 0.0),
    rot_axis: Sequence[float] | None = None,
    rot_angle: float = 0.0,
) -> np.ndarray:
    T = translation_matrix(np.asarray(pos, dtype=np.float64))
    if rot_axis is not None and abs(rot_angle) > 1e-12:
        R = rotation_matrix(float(rot_angle), np.asarray(rot_axis, dtype=np.float64))
        T = T @ R
    return T


def axis_rotation_to_z(axis: str) -> np.ndarray:
    """Return 4x4 transform mapping local +Z to the requested axis ('x', 'y', 'z', '-x', '-y', '-z')."""
    if axis == "z":
        return np.eye(4)
    if axis == "-z":
        return rotation_matrix(math.pi, [1.0, 0.0, 0.0])
    if axis == "x":
        return rotation_matrix(math.pi / 2.0, [0.0, 1.0, 0.0])
    if axis == "-x":
        return rotation_matrix(-math.pi / 2.0, [0.0, 1.0, 0.0])
    if axis == "y":
        return rotation_matrix(-math.pi / 2.0, [1.0, 0.0, 0.0])
    if axis == "-y":
        return rotation_matrix(math.pi / 2.0, [1.0, 0.0, 0.0])
    raise ValueError(f"Unsupported axis: {axis}")


def apply_tf(mesh: trimesh.Trimesh, T: np.ndarray) -> trimesh.Trimesh:
    m = mesh.copy()
    m.apply_transform(T)
    return m


def clean_solid(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Clean a single closed solid and ensure outward right-hand winding."""
    m = mesh.copy()
    m.update_faces(m.nondegenerate_faces(height=1e-7))
    m.update_faces(m.unique_faces())
    m.remove_unreferenced_vertices()
    m.merge_vertices(merge_tex=False, merge_norm=False)
    trimesh.repair.fix_inversion(m)
    trimesh.repair.fix_normals(m)
    if m.is_watertight and m.volume < 0.0:
        m.invert()
    m.update_faces(m.nondegenerate_faces(height=1e-7))
    m.remove_unreferenced_vertices()
    return m


def combine_solids(parts: Sequence[trimesh.Trimesh]) -> trimesh.Trimesh:
    """Clean each sub-solid individually before concatenation to preserve exact outward normals."""
    cleaned = [clean_solid(p) for p in parts if p is not None and len(p.faces) > 0]
    if not cleaned:
        raise ValueError("No valid sub-solids to combine!")
    out = trimesh.util.concatenate(cleaned)
    out.update_faces(out.nondegenerate_faces(height=1e-7))
    out.remove_unreferenced_vertices()
    # Do NOT invert whole compound blindly; verify each component normal norm
    assert len(out.faces) > 0, "Combined mesh has 0 faces"
    assert np.all(np.isfinite(out.vertices)), "Non-finite vertices detected"
    assert float(out.area_faces.min()) > 1e-10, f"Degenerate face area: {out.area_faces.min()}"
    norm_err = float(np.abs(np.linalg.norm(out.face_normals, axis=1) - 1.0).max())
    assert norm_err < 1e-3, f"Bad face normal norm error: {norm_err}"
    return out


# ---------------------------------------------------------------------------
# Parametric CAD Geometry Primitives
# ---------------------------------------------------------------------------
def make_revolved_profile(
    profile_rz: Sequence[Tuple[float, float]],
    segments: int = 40,
    axis: str = "z",
    cap_bottom: bool = True,
    cap_top: bool = True,
    offset: Sequence[float] = (0.0, 0.0, 0.0),
) -> trimesh.Trimesh:
    """
    Revolve an (r, z) polyline around the Z axis (then orient to `axis`).
    Profile must advance monotonically (generally ascending z) with r > 0.
    Produces a strictly watertight mesh with outward normals.
    """
    pts = [(float(r), float(z)) for r, z in profile_rz]
    assert len(pts) >= 2
    angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    verts: List[List[float]] = []
    ring_indices: List[List[int]] = []
    for r, z in pts:
        r_safe = max(r, 1e-4)
        ring = []
        for k in range(segments):
            ring.append(len(verts))
            verts.append([r_safe * cos_a[k], r_safe * sin_a[k], z])
        ring_indices.append(ring)

    faces: List[List[int]] = []
    for i in range(len(pts) - 1):
        r0 = ring_indices[i]
        r1 = ring_indices[i + 1]
        for k in range(segments):
            kn = (k + 1) % segments
            # Right-hand outward winding for ascending z
            faces.append([r0[k], r0[kn], r1[kn]])
            faces.append([r0[k], r1[kn], r1[k]])

    if cap_bottom and pts[0][0] > 1e-4:
        c_idx = len(verts)
        verts.append([0.0, 0.0, pts[0][1]])
        r0 = ring_indices[0]
        for k in range(segments):
            kn = (k + 1) % segments
            faces.append([c_idx, r0[kn], r0[k]])

    if cap_top and pts[-1][0] > 1e-4:
        c_idx = len(verts)
        verts.append([0.0, 0.0, pts[-1][1]])
        rl = ring_indices[-1]
        for k in range(segments):
            kn = (k + 1) % segments
            faces.append([c_idx, rl[k], rl[kn]])

    m = trimesh.Trimesh(vertices=np.asarray(verts, dtype=np.float64), faces=np.asarray(faces, dtype=np.int64), process=False)
    m = clean_solid(m)
    T = translation_matrix(np.asarray(offset, dtype=np.float64)) @ axis_rotation_to_z(axis)
    return apply_tf(m, T)


def make_annulus(
    r_in: float,
    r_out: float,
    z0: float,
    z1: float,
    segments: int = 44,
    axis: str = "z",
    offset: Sequence[float] = (0.0, 0.0, 0.0),
) -> trimesh.Trimesh:
    """Closed hollow cylinder (ring/sleeve) from z0 to z1 with radial bounds [r_in, r_out]."""
    assert r_out > r_in > 0.0 and z1 > z0
    angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    c, s = np.cos(angles), np.sin(angles)

    verts = []
    # 4 rings: outer_bot, outer_top, inner_top, inner_bot
    rings = []
    for r, z in [(r_out, z0), (r_out, z1), (r_in, z1), (r_in, z0)]:
        ring = []
        for k in range(segments):
            ring.append(len(verts))
            verts.append([r * c[k], r * s[k], z])
        rings.append(ring)

    faces = []
    for ri in range(4):
        ra = rings[ri]
        rb = rings[(ri + 1) % 4]
        for k in range(segments):
            kn = (k + 1) % segments
            faces.append([ra[k], ra[kn], rb[kn]])
            faces.append([ra[k], rb[kn], rb[k]])

    m = trimesh.Trimesh(vertices=np.asarray(verts, dtype=np.float64), faces=np.asarray(faces, dtype=np.int64), process=False)
    m = clean_solid(m)
    T = translation_matrix(np.asarray(offset, dtype=np.float64)) @ axis_rotation_to_z(axis)
    return apply_tf(m, T)


def make_revolved_closed_cross_section(
    cross_rz: Sequence[Tuple[float, float]],
    segments: int = 48,
    axis: str = "z",
    offset: Sequence[float] = (0.0, 0.0, 0.0),
) -> trimesh.Trimesh:
    """Revolve a closed 2D loop in (r, z) with r > 0 (e.g. thick shroud dish, chamfered collar)."""
    pts = [(float(r), float(z)) for r, z in cross_rz]
    n_p = len(pts)
    angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    c, s = np.cos(angles), np.sin(angles)

    verts = []
    rings = []
    for r, z in pts:
        ring = []
        for k in range(segments):
            ring.append(len(verts))
            verts.append([r * c[k], r * s[k], z])
        rings.append(ring)

    faces = []
    for i in range(n_p):
        ra = rings[i]
        rb = rings[(i + 1) % n_p]
        for k in range(segments):
            kn = (k + 1) % segments
            faces.append([ra[k], ra[kn], rb[kn]])
            faces.append([ra[k], rb[kn], rb[k]])

    m = trimesh.Trimesh(vertices=np.asarray(verts, dtype=np.float64), faces=np.asarray(faces, dtype=np.int64), process=False)
    m = clean_solid(m)
    T = translation_matrix(np.asarray(offset, dtype=np.float64)) @ axis_rotation_to_z(axis)
    return apply_tf(m, T)


def make_cyl(
    radius: float,
    z0: float,
    z1: float,
    segments: int = 32,
    axis: str = "z",
    offset: Sequence[float] = (0.0, 0.0, 0.0),
) -> trimesh.Trimesh:
    return make_revolved_profile([(radius, z0), (radius, z1)], segments=segments, axis=axis, offset=offset)


def make_hex_bolt(
    radius: float,
    height: float,
    axis: str = "z",
    offset: Sequence[float] = (0.0, 0.0, 0.0),
) -> trimesh.Trimesh:
    return make_revolved_profile([(radius, 0.0), (radius, height)], segments=6, axis=axis, offset=offset)


def make_rounded_box(
    extents: Sequence[float],
    bevel: float = 0.005,
    center: Sequence[float] = (0.0, 0.0, 0.0),
    rot_axis: Sequence[float] | None = None,
    rot_angle: float = 0.0,
) -> trimesh.Trimesh:
    """Create a chamfered/rounded box using convex hull of 8 inset corner spheres."""
    sx, sy, sz = (float(v) for v in extents)
    r = min(float(bevel), 0.35 * min(sx, sy, sz))
    if r < 1e-4:
        m = trimesh.creation.box(extents=[sx, sy, sz])
    else:
        hx, hy, hz = max(sx * 0.5 - r, 1e-4), max(sy * 0.5 - r, 1e-4), max(sz * 0.5 - r, 1e-4)
        # Octant points sampled on small spheres (low poly for crisp bevels without tiny triangles)
        u = np.linspace(0, math.pi / 2, 3)
        v = np.linspace(0, math.pi / 2, 3)
        pts = []
        for sx_i in (-1.0, 1.0):
            for sy_i in (-1.0, 1.0):
                for sz_i in (-1.0, 1.0):
                    for ui in u:
                        for vi in v:
                            dx = math.sin(ui) * math.cos(vi)
                            dy = math.sin(ui) * math.sin(vi)
                            dz = math.cos(ui)
                            pts.append([
                                sx_i * (hx + r * dx),
                                sy_i * (hy + r * dy),
                                sz_i * (hz + r * dz),
                            ])
        hull = trimesh.convex.convex_hull(np.asarray(pts, dtype=np.float64))
        m = clean_solid(hull)
    return apply_tf(m, tf_matrix(center, rot_axis, rot_angle))


def make_box(
    extents: Sequence[float],
    center: Sequence[float] = (0.0, 0.0, 0.0),
    rot_axis: Sequence[float] | None = None,
    rot_angle: float = 0.0,
) -> trimesh.Trimesh:
    m = trimesh.creation.box(extents=np.asarray(extents, dtype=np.float64))
    return apply_tf(clean_solid(m), tf_matrix(center, rot_axis, rot_angle))


def make_extruded_polygon_2d(
    pts_2d: Sequence[Tuple[float, float]],
    t0: float,
    t1: float,
    axis: str = "y",
    offset: Sequence[float] = (0.0, 0.0, 0.0),
) -> trimesh.Trimesh:
    """
    Extrude a simple 2D polygon (CCW or CW) between t0 and t1 along `axis`
    using ear-clipping (pure Python, zero external deps).
    axis='y': 2D coords are (x, z), extrusion along y.
    axis='x': 2D coords are (y, z), extrusion along x.
    axis='z': 2D coords are (x, y), extrusion along z.
    """
    poly = [(float(p[0]), float(p[1])) for p in pts_2d]
    # Ensure CCW winding
    area2 = 0.0
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        area2 += x0 * y1 - x1 * y0
    if area2 < 0.0:
        poly.reverse()

    def _cross(a, b, c):
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    def _in_tri(p, a, b, c):
        c1 = _cross(a, b, p)
        c2 = _cross(b, c, p)
        c3 = _cross(c, a, p)
        return (c1 >= -1e-12) and (c2 >= -1e-12) and (c3 >= -1e-12)

    # Ear clip
    idx = list(range(n))
    tris_2d: List[Tuple[int, int, int]] = []
    guard = 0
    while len(idx) > 3 and guard < 1000:
        guard += 1
        clipped = False
        m = len(idx)
        for i in range(m):
            ia = idx[(i - 1) % m]
            ib = idx[i]
            ic = idx[(i + 1) % m]
            a, b, c = poly[ia], poly[ib], poly[ic]
            if _cross(a, b, c) <= 1e-12:
                continue
            inside = False
            for j in idx:
                if j in (ia, ib, ic):
                    continue
                if _in_tri(poly[j], a, b, c):
                    inside = True
                    break
            if not inside:
                tris_2d.append((ia, ib, ic))
                idx.pop(i)
                clipped = True
                break
        if not clipped:
            break
    if len(idx) == 3:
        tris_2d.append((idx[0], idx[1], idx[2]))

    def _map(u, v, t):
        if axis == "z":
            return [u, v, t]
        if axis == "y":
            return [u, t, v]
        if axis == "x":
            return [t, u, v]
        raise ValueError(axis)

    verts = [_map(u, v, t0) for u, v in poly] + [_map(u, v, t1) for u, v in poly]
    faces: List[List[int]] = []
    for a, b, c in tris_2d:
        faces.append([a, c, b])
        faces.append([a + n, b + n, c + n])
    for i in range(n):
        j = (i + 1) % n
        faces.append([i, j, j + n])
        faces.append([i, j + n, i + n])

    m = trimesh.Trimesh(vertices=np.asarray(verts, dtype=np.float64), faces=np.asarray(faces, dtype=np.int64), process=False)
    m = clean_solid(m)
    return apply_tf(m, translation_matrix(np.asarray(offset, dtype=np.float64)))


def make_lofted_tube(
    centers: np.ndarray,
    radii: np.ndarray | float,
    segments: int = 20,
    cap_ends: bool = True,
) -> trimesh.Trimesh:
    """Sweep a circular cross-section along a 3D curve using parallel-transport frames."""
    pts = np.asarray(centers, dtype=np.float64)
    n_s = len(pts)
    assert n_s >= 2
    if np.isscalar(radii):
        rads = np.full(n_s, float(radii), dtype=np.float64)
    else:
        rads = np.asarray(radii, dtype=np.float64)

    tangents = np.zeros_like(pts)
    tangents[0] = pts[1] - pts[0]
    tangents[-1] = pts[-1] - pts[-2]
    if n_s > 2:
        tangents[1:-1] = pts[2:] - pts[:-2]
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True) + 1e-12

    # Initial frame
    t0 = tangents[0]
    up = np.array([0.0, 0.0, 1.0]) if abs(t0[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    n0 = np.cross(t0, up)
    n0 /= np.linalg.norm(n0)
    b0 = np.cross(t0, n0)

    normals = [n0]
    binormals = [b0]
    for i in range(1, n_s):
        ti_prev = tangents[i - 1]
        ti = tangents[i]
        axis_rot = np.cross(ti_prev, ti)
        sin_a = np.linalg.norm(axis_rot)
        cos_a = float(np.clip(np.dot(ti_prev, ti), -1.0, 1.0))
        if sin_a < 1e-8:
            ni = normals[-1].copy()
        else:
            axis_rot /= sin_a
            angle = math.atan2(sin_a, cos_a)
            R = rotation_matrix(angle, axis_rot)[:3, :3]
            ni = R @ normals[-1]
        ni -= np.dot(ni, ti) * ti
        ni /= np.linalg.norm(ni) + 1e-12
        bi = np.cross(ti, ni)
        normals.append(ni)
        binormals.append(bi)

    angles = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    verts: List[np.ndarray] = []
    rings: List[List[int]] = []
    for i in range(n_s):
        ring = []
        p, r, nv, bv = pts[i], rads[i], normals[i], binormals[i]
        for k in range(segments):
            ring.append(len(verts))
            verts.append(p + r * (cos_a[k] * nv + sin_a[k] * bv))
        rings.append(ring)

    faces: List[List[int]] = []
    for i in range(n_s - 1):
        ra = rings[i]
        rb = rings[i + 1]
        for k in range(segments):
            kn = (k + 1) % segments
            faces.append([ra[k], ra[kn], rb[kn]])
            faces.append([ra[k], rb[kn], rb[k]])

    if cap_ends:
        c0 = len(verts)
        verts.append(pts[0])
        r0 = rings[0]
        for k in range(segments):
            kn = (k + 1) % segments
            faces.append([c0, r0[kn], r0[k]])

        c1 = len(verts)
        verts.append(pts[-1])
        rl = rings[-1]
        for k in range(segments):
            kn = (k + 1) % segments
            faces.append([c1, rl[k], rl[kn]])

    m = trimesh.Trimesh(vertices=np.asarray(verts, dtype=np.float64), faces=np.asarray(faces, dtype=np.int64), process=False)
    return clean_solid(m)


def make_bellows_sleeve(
    z0: float,
    z1: float,
    r_inner: float,
    r_outer: float,
    num_waves: int,
    segments: int = 36,
    axis: str = "z",
) -> trimesh.Trimesh:
    """Create a realistic crinkled/corrugated protective anti-paint sleeve around an arm tube."""
    profile: List[Tuple[float, float]] = [(r_inner - 0.004, z0)]
    dz = (z1 - z0) / num_waves
    for i in range(num_waves):
        zb = z0 + i * dz
        # Subtle organic variation so it reads like a fitted protective fabric bellows sleeve
        wave_mod = 0.002 * math.sin(i * 1.9 + 0.4)
        profile.append((r_inner + 0.002, zb + 0.10 * dz))
        profile.append((r_outer + wave_mod, zb + 0.38 * dz))
        profile.append((r_outer - 0.001 + wave_mod, zb + 0.62 * dz))
        profile.append((r_inner + 0.002, zb + 0.90 * dz))
    profile.append((r_inner - 0.004, z1))
    return make_revolved_profile(profile, segments=segments, axis=axis)


def make_perforated_sandpaper_disc(
    r_outer: float = 0.1125,
    x0: float = 0.012,
    x1: float = 0.016,
    inner_arbor_r: float = 0.014,
) -> trimesh.Trimesh:
    """
    Build a true 3D perforated Phi-225mm sandpaper disc (extruded along +X from x0 to x1)
    with center arbor hole + 8 inner holes + 12 outer holes.
    Uses exact analytical polar-cell annulus triangulation -> zero boolean deps, zero slivers!
    """
    verts: List[List[float]] = []
    faces: List[List[int]] = []

    def add_ring_strip(r_in: float, r_out: float, n_seg: int):
        ang = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
        idx_ib, idx_ob, idx_if, idx_of = [], [], [], []
        for a in ang:
            cy, cz = math.cos(a), math.sin(a)
            idx_ib.append(len(verts)); verts.append([x0, r_in * cy, r_in * cz])
            idx_ob.append(len(verts)); verts.append([x0, r_out * cy, r_out * cz])
            idx_if.append(len(verts)); verts.append([x1, r_in * cy, r_in * cz])
            idx_of.append(len(verts)); verts.append([x1, r_out * cy, r_out * cz])
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            # Front (+X)
            faces.append([idx_if[k], idx_of[k], idx_of[kn]])
            faces.append([idx_if[k], idx_of[kn], idx_if[kn]])
            # Back (-X)
            faces.append([idx_ib[k], idx_ob[kn], idx_ob[k]])
            faces.append([idx_ib[k], idx_ib[kn], idx_ob[kn]])
            # Outer rim
            faces.append([idx_ob[k], idx_ob[kn], idx_of[kn]])
            faces.append([idx_ob[k], idx_of[kn], idx_of[k]])
            # Inner bore
            faces.append([idx_ib[k], idx_if[kn], idx_ib[kn]])
            faces.append([idx_ib[k], idx_if[k], idx_if[kn]])

    def add_perforated_band(r_band_in: float, r_band_out: float, n_holes: int, hole_r: float, phase: float = 0.0):
        """
        For each polar wedge, bridge the EXACT polar wedge boundary (including all 4 corners
        and dense arc subdivisions along r_band_in/r_band_out) to the circular hole boundary.
        Zero corner gaps, zero sliver triangles, razor-sharp 3D holes.
        """
        r_mid = 0.5 * (r_band_in + r_band_out)
        d_theta = 2.0 * math.pi / n_holes
        n_arc = 8
        n_side = 3
        for hi in range(n_holes):
            th_c = phase + hi * d_theta
            hy = r_mid * math.cos(th_c)
            hz = r_mid * math.sin(th_c)
            p0 = np.array([hy, hz], dtype=np.float64)
            er = np.array([math.cos(th_c), math.sin(th_c)], dtype=np.float64)
            et = np.array([-math.sin(th_c), math.cos(th_c)], dtype=np.float64)

            th0 = th_c - 0.5 * d_theta
            th1 = th_c + 0.5 * d_theta

            # Build exact CCW perimeter of polar wedge [r_band_in, r_band_out] x [th0, th1]
            outer_pts: List[np.ndarray] = []
            # Inner arc: th0 -> th1 (exclude end corner duplicated by next edge)
            for k in range(n_arc):
                th = th0 + (th1 - th0) * (k / n_arc)
                outer_pts.append(np.array([r_band_in * math.cos(th), r_band_in * math.sin(th)]))
            # Right radial side at th1: r_band_in -> r_band_out
            for k in range(n_side):
                rr = r_band_in + (r_band_out - r_band_in) * (k / n_side)
                outer_pts.append(np.array([rr * math.cos(th1), rr * math.sin(th1)]))
            # Outer arc: th1 -> th0
            for k in range(n_arc):
                th = th1 + (th0 - th1) * (k / n_arc)
                outer_pts.append(np.array([r_band_out * math.cos(th), r_band_out * math.sin(th)]))
            # Left radial side at th0: r_band_out -> r_band_in
            for k in range(n_side):
                rr = r_band_out + (r_band_in - r_band_out) * (k / n_side)
                outer_pts.append(np.array([rr * math.cos(th0), rr * math.sin(th0)]))

            # Map each outer perimeter point radially onto the circular hole boundary around p0
            hole_pts: List[np.ndarray] = []
            for op in outer_pts:
                v = op - p0
                u_r = float(np.dot(v, er))
                u_t = float(np.dot(v, et))
                ra = math.atan2(u_t, u_r)
                hole_pts.append(p0 + hole_r * (math.cos(ra) * er + math.sin(ra) * et))

            n_cell_pts = len(outer_pts)
            hb, hf, ob, of = [], [], [], []
            for hp, op in zip(hole_pts, outer_pts):
                hb.append(len(verts)); verts.append([x0, float(hp[0]), float(hp[1])])
                hf.append(len(verts)); verts.append([x1, float(hp[0]), float(hp[1])])
                ob.append(len(verts)); verts.append([x0, float(op[0]), float(op[1])])
                of.append(len(verts)); verts.append([x1, float(op[0]), float(op[1])])
            for k in range(n_cell_pts):
                kn = (k + 1) % n_cell_pts
                # Note: outer_pts goes CCW around wedge in (Y,Z); radial strip from hole to outer
                # front (+X normal) needs (hf[k], hf[kn], of[kn]) / (hf[k], of[kn], of[k])
                # Verify via cross product in YZ plane -> positive X normal!
                faces.append([hf[k], hf[kn], of[kn]])
                faces.append([hf[k], of[kn], of[k]])
                # Back face (-X normal)
                faces.append([hb[k], ob[kn], hb[kn]])
                faces.append([hb[k], ob[k], ob[kn]])
                # Inner hole bore wall (normal pointing inward toward hole center)
                faces.append([hb[k], hf[k], hf[kn]])
                faces.append([hb[k], hf[kn], hb[kn]])
                # Outer boundary wall (normal pointing outward from wedge)
                faces.append([ob[k], ob[kn], of[kn]])
                faces.append([ob[k], of[kn], of[k]])

    # Exact radial layout covering [0.014, 0.1125] with matching arc segments (zero chord gaps):
    add_ring_strip(inner_arbor_r, 0.036, 64)
    add_perforated_band(0.036, 0.062, 8, 0.0058, phase=0.0)
    add_ring_strip(0.062, 0.072, 96)
    add_perforated_band(0.072, 0.098, 12, 0.0062, phase=math.pi / 12.0)
    add_ring_strip(0.098, r_outer, 96)

    m = trimesh.Trimesh(vertices=np.asarray(verts, dtype=np.float64), faces=np.asarray(faces, dtype=np.int64), process=False)
    return clean_solid(m)


# ---------------------------------------------------------------------------
# Export & Strict Binary STL Verification
# ---------------------------------------------------------------------------
def export_and_verify_stl(mesh: trimesh.Trimesh, path: Path) -> Dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Final hard guards before export
    m = mesh.copy()
    m.update_faces(m.nondegenerate_faces(height=1e-7))
    m.remove_unreferenced_vertices()
    # Keep per-component normals intact; verify norm=1 and zero degenerates
    assert len(m.faces) > 0, f"{path.name}: empty mesh"
    assert np.all(np.isfinite(m.vertices)), f"{path.name}: non-finite vertices"
    min_area = float(m.area_faces.min())
    assert min_area > 1e-10, f"{path.name}: degenerate face area {min_area:.3e}"
    norm_err = float(np.abs(np.linalg.norm(m.face_normals, axis=1) - 1.0).max())
    assert norm_err < 1e-3, f"{path.name}: normal norm err {norm_err:.3e}"

    # Export strictly Binary STL
    m.export(str(path), file_type="stl")

    # Independent raw Binary STL structural verification
    file_size = path.stat().st_size
    with open(path, "rb") as f:
        header = f.read(80)
        tri_count = struct.unpack("<I", f.read(4))[0]
    expected_size = 84 + 50 * tri_count
    assert file_size == expected_size, f"{path.name}: Binary STL size mismatch {file_size} != {expected_size}"
    assert tri_count == len(m.faces), f"{path.name}: tri count mismatch {tri_count} != {len(m.faces)}"
    assert not header.startswith(b"solid "), f"{path.name}: header starts with ASCII 'solid '"

    bounds = m.bounds.tolist()
    return {
        "file": path.name,
        "faces": int(tri_count),
        "vertices": int(len(m.vertices)),
        "size_bytes": int(file_size),
        "min_face_area": float(min_area),
        "max_normal_err": float(norm_err),
        "bbox_min": [round(v, 5) for v in bounds[0]],
        "bbox_max": [round(v, 5) for v in bounds[1]],
    }


def make_mesh_entry(rel_path: str, material: str, stats: Dict) -> Dict:
    return {
        "file": stats["file"],
        "path": rel_path,
        "material": material,
        "rgba": MATERIALS[material],
        "faces": stats["faces"],
        "bbox_min": stats["bbox_min"],
        "bbox_max": stats["bbox_max"],
    }


# ---------------------------------------------------------------------------
# 6-DOF Inverted Collaborative Arm Builders
# ---------------------------------------------------------------------------
def build_arm_base_link() -> List[Dict]:
    """Origin at inverted mounting flange face (0,0,0), extends along +Z to z=0.128 m."""
    body_parts = []
    ring_parts = []
    metal_parts = []
    brass_parts = []

    # Main bolted flange + tapered base pedestal
    base_profile = [
        (0.092, 0.000),
        (0.092, 0.016),
        (0.088, 0.020),
        (0.072, 0.022),
        (0.068, 0.078),
        (0.065, 0.118),
        (0.062, 0.122),
    ]
    body_parts.append(make_revolved_profile(base_profile, segments=48, axis="z"))

    # Flange counterbore ribs / gusset shoulder at mounting base
    for i in range(8):
        ang = i * (2.0 * math.pi / 8.0) + math.pi / 8.0
        bx, by = 0.080 * math.cos(ang), 0.080 * math.sin(ang)
        metal_parts.append(make_hex_bolt(0.0065, 0.009, axis="z", offset=(bx, by, 0.016)))

    # Dark graphite joint sealing ring at z=0.120..0.128
    ring_parts.append(make_revolved_profile(
        [(0.065, 0.118), (0.067, 0.120), (0.067, 0.126), (0.064, 0.128)],
        segments=48, axis="z"
    ))
    # Rear aviation connector housing block (facing -X)
    body_parts.append(make_rounded_box([0.044, 0.068, 0.046], bevel=0.005, center=(-0.062, 0.0, 0.062)))
    # Dual M23/M16 industrial aviation plugs
    for dy, rad in ((-0.016, 0.011), (0.016, 0.009)):
        metal_parts.append(make_cyl(rad + 0.002, -0.022, 0.0, segments=20, axis="x", offset=(-0.080, dy, 0.062)))
        brass_parts.append(make_cyl(rad - 0.001, -0.032, -0.020, segments=20, axis="x", offset=(-0.080, dy, 0.062)))

    out = []
    for suffix, mat, parts in [
        ("arm_base_body.stl", "mat_arm_body", body_parts),
        ("arm_base_ring.stl", "mat_arm_joint_ring", ring_parts),
        ("arm_base_hardware.stl", "mat_metal_stainless", metal_parts),
        ("arm_base_connectors.stl", "mat_brass_connector", brass_parts),
    ]:
        stats = export_and_verify_stl(combine_solids(parts), ARM_DIR / suffix)
        out.append(make_mesh_entry(f"arm/{suffix}", mat, stats))
    return out


def build_arm_link1() -> List[Dict]:
    """pos=[0,0,0.128], joint1 axis=[0,0,1]. Turret + lateral shoulder drum extending to y=+0.135."""
    body_parts = []
    ring_parts = []

    # Vertical turret hub mating cleanly to arm_base_link at z=0.000
    body_parts.append(make_revolved_profile([
        (0.063, 0.000),
        (0.064, 0.020),
        (0.063, 0.056),
        (0.056, 0.072),
        (0.038, 0.080),
    ], segments=44, axis="z"))

    # Sculpted curved shoulder transition sweeping along +Y to y=0.078 (mating face to arm_link2)
    t_vals = np.linspace(0.0, 1.0, 10)
    centers = np.column_stack([
        np.zeros_like(t_vals),
        0.005 + 0.073 * t_vals,
        0.026 * (1.0 - np.sin(0.5 * math.pi * t_vals)),
    ])
    radii = 0.055 - 0.004 * (t_vals ** 2)
    body_parts.append(make_lofted_tube(centers, radii, segments=36, cap_ends=True))

    # Shoulder drum centered strictly along Y axis at z=0, ending at y=+0.078
    body_parts.append(make_revolved_profile([
        (0.052, 0.032),
        (0.055, 0.044),
        (0.055, 0.072),
        (0.052, 0.078),
    ], segments=40, axis="y"))

    # Opposite rear motor dome cap (-Y side)
    ring_parts.append(make_revolved_profile([
        (0.053, -0.056),
        (0.049, -0.072),
        (0.036, -0.080),
    ], segments=36, axis="y"))
    body_parts.append(make_cyl(0.055, -0.058, -0.025, segments=36, axis="y"))

    # Dark grey decorative joint seam rings
    ring_parts.append(make_revolved_profile([(0.064, 0.000), (0.066, 0.003), (0.066, 0.009), (0.063, 0.011)], segments=44, axis="z"))
    ring_parts.append(make_revolved_profile([(0.054, 0.071), (0.056, 0.073), (0.056, 0.078), (0.052, 0.078)], segments=40, axis="y"))

    out = []
    for suffix, mat, parts in [
        ("arm_link1_body.stl", "mat_arm_body", body_parts),
        ("arm_link1_ring.stl", "mat_arm_joint_ring", ring_parts),
    ]:
        stats = export_and_verify_stl(combine_solids(parts), ARM_DIR / suffix)
        out.append(make_mesh_entry(f"arm/{suffix}", mat, stats))
    return out


def build_arm_link2() -> List[Dict]:
    """pos=[0, 0.135, 0], joint2 axis=[0,1,0]. Upper arm along +Z to z=0.435, top offsets to y=-0.120."""
    body_parts = []
    sleeve_parts = []
    ring_parts = []
    clamp_parts = []

    # Shoulder drum at z=0: mates flush to arm_link1 at y_local = -0.057 (0.135 - 0.057 = 0.078)
    body_parts.append(make_revolved_profile([
        (0.053, -0.057),
        (0.056, -0.050),
        (0.056, 0.052),
        (0.052, 0.060),
    ], segments=40, axis="y"))
    # Outer +Y motor end cap
    ring_parts.append(make_revolved_profile([
        (0.053, 0.059),
        (0.055, 0.064),
        (0.048, 0.076),
        (0.032, 0.082),
    ], segments=36, axis="y"))
    # Mating seam ring on -Y face
    ring_parts.append(make_annulus(0.049, 0.057, -0.057, -0.049, segments=40, axis="y"))

    # Upper arm structural core tube along +Z (0 -> 0.435)
    body_parts.append(make_revolved_profile([
        (0.046, 0.025),
        (0.048, 0.060),
        (0.046, 0.375),
        (0.044, 0.415),
    ], segments=36, axis="z"))

    # Crinkled anti-paint protective bellows sleeve along upper arm (matches Video 1 & 2)
    sleeve_parts.append(make_bellows_sleeve(0.072, 0.368, r_inner=0.050, r_outer=0.062, num_waves=14, segments=36, axis="z"))

    # Black hose clamps + side cable guide bosses
    for zc in (0.135, 0.295):
        clamp_parts.append(make_annulus(0.054, 0.065, zc - 0.011, zc + 0.011, segments=36, axis="z"))
        # Side clip loop on +X side for paint/vacuum hose routing
        clamp_parts.append(make_rounded_box([0.028, 0.026, 0.022], bevel=0.004, center=(0.068, 0.0, zc)))

    # Top elbow drum at z=0.435 extending along -Y to y=-0.066 (mates with arm_link3 at y=-0.120)
    body_parts.append(make_revolved_profile([
        (0.047, -0.066),
        (0.049, -0.058),
        (0.049, 0.046),
        (0.045, 0.054),
    ], segments=40, axis="y", offset=(0.0, 0.0, 0.435)))
    # Top outer (+Y) elbow end cap
    ring_parts.append(make_revolved_profile([
        (0.046, 0.052),
        (0.048, 0.056),
        (0.041, 0.067),
        (0.026, 0.072),
    ], segments=36, axis="y", offset=(0.0, 0.0, 0.435)))
    # Mating seam ring on -Y face
    ring_parts.append(make_annulus(0.042, 0.050, -0.066, -0.058, segments=40, axis="y", offset=(0.0, 0.0, 0.435)))

    out = []
    for suffix, mat, parts in [
        ("arm_link2_body.stl", "mat_arm_body", body_parts),
        ("arm_link2_sleeve.stl", "mat_arm_sleeve", sleeve_parts),
        ("arm_link2_ring.stl", "mat_arm_joint_ring", ring_parts),
        ("arm_link2_clamps.stl", "mat_arm_clamp_black", clamp_parts),
    ]:
        stats = export_and_verify_stl(combine_solids(parts), ARM_DIR / suffix)
        out.append(make_mesh_entry(f"arm/{suffix}", mat, stats))
    return out


def build_arm_link3() -> List[Dict]:
    """pos=[0, -0.120, 0.435], joint3 axis=[0,1,0]. Forearm along +Z to z=0.395."""
    body_parts = []
    sleeve_parts = []
    ring_parts = []
    clamp_parts = []

    # Lower elbow drum at z=0: mates flush to arm_link2 at y_local = +0.054 (-0.120 + 0.054 = -0.066)
    body_parts.append(make_revolved_profile([
        (0.045, -0.048),
        (0.048, -0.040),
        (0.048, 0.046),
        (0.045, 0.054),
    ], segments=40, axis="y"))
    # Outer -Y end cap
    ring_parts.append(make_revolved_profile([
        (0.030, -0.066),
        (0.042, -0.060),
        (0.047, -0.051),
        (0.046, -0.046),
    ], segments=36, axis="y"))
    # Mating seam ring on +Y face
    ring_parts.append(make_annulus(0.040, 0.049, 0.046, 0.054, segments=40, axis="y"))

    # Tapered forearm core tube (0 -> 0.395)
    body_parts.append(make_revolved_profile([
        (0.041, 0.025),
        (0.039, 0.140),
        (0.035, 0.310),
        (0.034, 0.375),
    ], segments=36, axis="z"))

    # Crinkled anti-paint protective sleeve along forearm
    sleeve_parts.append(make_bellows_sleeve(0.062, 0.338, r_inner=0.041, r_outer=0.052, num_waves=13, segments=36, axis="z"))

    # Black hose clamps + cable clips
    for zc in (0.130, 0.265):
        clamp_parts.append(make_annulus(0.045, 0.055, zc - 0.010, zc + 0.010, segments=36, axis="z"))
        clamp_parts.append(make_rounded_box([0.024, 0.024, 0.020], bevel=0.004, center=(0.058, 0.0, zc)))

    # Upper wrist-1 housing drum at z=0.395, mating face at y_local = +0.044
    body_parts.append(make_revolved_profile([
        (0.039, -0.042),
        (0.041, -0.034),
        (0.041, 0.038),
        (0.039, 0.044),
    ], segments=36, axis="y", offset=(0.0, 0.0, 0.395)))
    # Outer -Y cap
    ring_parts.append(make_revolved_profile([
        (0.024, -0.056),
        (0.035, -0.051),
        (0.040, -0.044),
        (0.039, -0.040),
    ], segments=32, axis="y", offset=(0.0, 0.0, 0.395)))
    # Seam ring on +Y face
    ring_parts.append(make_annulus(0.034, 0.042, 0.037, 0.044, segments=36, axis="y", offset=(0.0, 0.0, 0.395)))

    out = []
    for suffix, mat, parts in [
        ("arm_link3_body.stl", "mat_arm_body", body_parts),
        ("arm_link3_sleeve.stl", "mat_arm_sleeve", sleeve_parts),
        ("arm_link3_ring.stl", "mat_arm_joint_ring", ring_parts),
        ("arm_link3_clamps.stl", "mat_arm_clamp_black", clamp_parts),
    ]:
        stats = export_and_verify_stl(combine_solids(parts), ARM_DIR / suffix)
        out.append(make_mesh_entry(f"arm/{suffix}", mat, stats))
    return out


def build_arm_link4() -> List[Dict]:
    """pos=[0, 0, 0.395], joint4 axis=[0,1,0]. Compact wrist 1 bending to y=+0.115."""
    body_parts = []
    ring_parts = []

    # Joint-4 barrel mating flush to arm_link3 at y_local = +0.044
    body_parts.append(make_revolved_profile([
        (0.039, 0.044),
        (0.041, 0.050),
        (0.041, 0.095),
        (0.038, 0.115),
    ], segments=36, axis="y"))
    # Seam ring at y_local = 0.044
    ring_parts.append(make_annulus(0.034, 0.042, 0.044, 0.051, segments=36, axis="y"))

    # Compact elbow blend into Z-axis wrist turret at (0, 0.115, 0)
    body_parts.append(make_revolved_profile([
        (0.025, -0.042),
        (0.036, -0.034),
        (0.039, -0.020),
        (0.039, 0.030),
        (0.037, 0.036),
    ], segments=36, axis="z", offset=(0.0, 0.115, 0.0)))
    # Top seam ring on +Z mating face (kissing arm_link5 at z=0.036)
    ring_parts.append(make_annulus(0.032, 0.040, 0.029, 0.036, segments=36, axis="z", offset=(0.0, 0.115, 0.0)))

    out = []
    for suffix, mat, parts in [
        ("arm_link4_body.stl", "mat_arm_body", body_parts),
        ("arm_link4_ring.stl", "mat_arm_joint_ring", ring_parts),
    ]:
        stats = export_and_verify_stl(combine_solids(parts), ARM_DIR / suffix)
        out.append(make_mesh_entry(f"arm/{suffix}", mat, stats))
    return out


def build_arm_link5() -> List[Dict]:
    """pos=[0, 0.115, 0], joint5 axis=[0,0,1]. Wrist 2 cylindrical body along +Z to z=0.090."""
    body_parts = []
    ring_parts = []

    # Z-axis wrist turret mating cleanly with arm_link4 at z=0.036
    body_parts.append(make_revolved_profile([
        (0.037, 0.036),
        (0.039, 0.042),
        (0.039, 0.088),
        (0.036, 0.094),
    ], segments=36, axis="z"))
    ring_parts.append(make_annulus(0.032, 0.040, 0.036, 0.043, segments=36, axis="z"))

    # Y-axis side housing at z=0.090 meeting arm_link6
    body_parts.append(make_revolved_profile([
        (0.036, -0.038),
        (0.039, -0.030),
        (0.039, 0.032),
        (0.036, 0.040),
    ], segments=36, axis="y", offset=(0.0, 0.0, 0.090)))
    # Side caps
    ring_parts.append(make_revolved_profile([
        (0.022, -0.052),
        (0.034, -0.046),
        (0.038, -0.037),
    ], segments=32, axis="y", offset=(0.0, 0.0, 0.090)))
    ring_parts.append(make_revolved_profile([
        (0.037, 0.036),
        (0.034, 0.045),
        (0.022, 0.052),
    ], segments=32, axis="y", offset=(0.0, 0.0, 0.090)))

    out = []
    for suffix, mat, parts in [
        ("arm_link5_body.stl", "mat_arm_body", body_parts),
        ("arm_link5_ring.stl", "mat_arm_joint_ring", ring_parts),
    ]:
        stats = export_and_verify_stl(combine_solids(parts), ARM_DIR / suffix)
        out.append(make_mesh_entry(f"arm/{suffix}", mat, stats))
    return out


def build_arm_link6() -> List[Dict]:
    """
    pos=[0, 0, 0.090], joint6 axis=[0,1,0].
    Output flange face strictly at tool_flange_pos = [0.052, 0.0, 0.0],
    with tool_forward_axis_in_link6 = [1, 0, 0] (straight toward wall in working pose),
    local -Z = world UP when inverted arm is leveled.
    """
    body_parts = []
    flange_parts = []
    hardware_parts = []

    # Compact wrist hub at (0,0,0) (clears link5 barrel sides smoothly)
    body_parts.append(make_revolved_profile([
        (0.033, -0.032),
        (0.036, -0.026),
        (0.036, 0.026),
        (0.033, 0.032),
    ], segments=36, axis="y"))

    # Forward mounting neck extending along +X to x=0.038
    body_parts.append(make_revolved_profile([
        (0.035, 0.000),
        (0.034, 0.024),
        (0.038, 0.032),
        (0.040, 0.038),
    ], segments=36, axis="x"))

    # Dark anodized quick-change ISO output flange collar (face strictly at x=0.052)
    flange_parts.append(make_revolved_profile([
        (0.041, 0.038),
        (0.043, 0.041),
        (0.043, 0.050),
        (0.041, 0.052),
    ], segments=48, axis="x"))

    # 6 bolt socket bosses + 2 locating dowel pins on flange face (x=0.050..0.052)
    for i in range(6):
        ang = i * (2.0 * math.pi / 6.0)
        by, bz = 0.032 * math.cos(ang), 0.032 * math.sin(ang)
        hardware_parts.append(make_hex_bolt(0.0042, 0.004, axis="x", offset=(0.048, by, bz)))
    # 2 quick-change locating dowel pins at +/-Z
    for bz in (-0.022, 0.022):
        hardware_parts.append(make_cyl(0.0032, 0.049, 0.055, segments=16, axis="x", offset=(0.0, 0.0, bz)))

    # Subtle status LED collar strip on wrist neck (per manual note on end-effector LED)
    led_parts = [make_annulus(0.0345, 0.0370, 0.028, 0.033, segments=36, axis="x")]

    out = []
    for suffix, mat, parts in [
        ("arm_link6_body.stl", "mat_arm_body", body_parts),
        ("arm_link6_flange.stl", "mat_metal_dark_alu", flange_parts),
        ("arm_link6_hardware.stl", "mat_metal_stainless", hardware_parts),
        ("arm_link6_led.stl", "mat_status_led", led_parts),
    ]:
        stats = export_and_verify_stl(combine_solids(parts), ARM_DIR / suffix)
        out.append(make_mesh_entry(f"arm/{suffix}", mat, stats))
    return out


# ---------------------------------------------------------------------------
# End-Effector 1: FT-P320 Spray Tool (mounted in tool_mount frame at [0.052,0,0] in arm_link6)
# Frame convention: +X forward toward wall, -Z world UP, +Z world DOWN, +Y left in link6
# ---------------------------------------------------------------------------
SPRAY_SERVO_PIVOT = [0.095, 0.042, -0.052]
SPRAY_TRIGGER_PIVOT = [0.185, 0.0, 0.048]
SPRAY_TCP_IN_TOOL = [0.315, 0.0, 0.032]


def build_spray_tool() -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    Returns (fixed_body_meshes, servo_horn_meshes, trigger_meshes).
    `spray_servo_horn.stl` origin is strictly at SPRAY_SERVO_PIVOT.
    `spray_trigger.stl` origin is strictly at SPRAY_TRIGGER_PIVOT.
    """
    bracket_parts = []
    teal_parts = []
    servo_parts = []
    gun_parts = []
    hose_parts = []
    guard_parts = []
    tip_parts = []
    led_parts = []
    brass_parts = []

    # 1. Tool-side flange & L-cradle bracket
    bracket_parts.append(make_revolved_profile([
        (0.042, 0.000),
        (0.043, 0.004),
        (0.043, 0.015),
        (0.038, 0.018),
    ], segments=40, axis="x"))
    # Vertical backplate rising upward (-Z) and downward (+Z)
    bracket_parts.append(make_rounded_box([0.016, 0.078, 0.132], bevel=0.004, center=(0.024, 0.0, -0.026)))
    # Horizontal shelf supporting the servo above the gun
    bracket_parts.append(make_rounded_box([0.118, 0.068, 0.010], bevel=0.003, center=(0.080, 0.0, -0.014)))
    # Gun clamp block holding the AK47 body around x=0.080..0.135
    bracket_parts.append(make_rounded_box([0.056, 0.042, 0.026], bevel=0.004, center=(0.106, 0.0, 0.008)))
    # Rear brace ribs
    for dy in (-0.026, 0.026):
        bracket_parts.append(make_extruded_polygon_2d(
            [(0.030, -0.085), (0.082, -0.018), (0.030, -0.018)],
            dy - 0.004, dy + 0.004, axis="y"
        ))

    # 2. Iconic Fengtan teal protective hood/shroud covering upper servo & electronics (Video 1)
    # Build as open-bottom/front thin-walled sheet-metal canopy so gun & linkage remain clearly visible
    teal_parts.append(make_rounded_box([0.146, 0.128, 0.012], bevel=0.005, center=(0.094, 0.0, -0.112)))   # Top cover
    teal_parts.append(make_rounded_box([0.012, 0.124, 0.110], bevel=0.004, center=(0.026, 0.0, -0.058)))   # Rear wall
    teal_parts.append(make_rounded_box([0.132, 0.010, 0.104], bevel=0.004, center=(0.096, -0.061, -0.058))) # -Y side panel (inset from rear)
    teal_parts.append(make_rounded_box([0.094, 0.010, 0.062], bevel=0.004, center=(0.077, 0.061, -0.080)))  # +Y upper skirt (leaves horn clear)
    # Angled front chamfer visor lip
    teal_parts.append(make_rounded_box([0.030, 0.128, 0.042], bevel=0.005, center=(0.160, 0.0, -0.096), rot_axis=[0, 1, 0], rot_angle=0.35))
    # Cooling louver ribs on -Y side of teal hood
    for i in range(4):
        teal_parts.append(make_rounded_box([0.058, 0.006, 0.006], bevel=0.002, center=(0.088, -0.066, -0.084 + i * 0.016)))
    # Status LED strip on front top corner
    led_parts.append(make_rounded_box([0.012, 0.076, 0.008], bevel=0.002, center=(0.172, 0.0, -0.104)))

    # 3. 180KG high-torque servo motor body inside teal hood
    servo_parts.append(make_rounded_box([0.076, 0.044, 0.066], bevel=0.004, center=(0.088, 0.004, -0.054)))
    # Servo mounting ears
    servo_parts.append(make_rounded_box([0.100, 0.048, 0.010], bevel=0.002, center=(0.088, 0.004, -0.028)))
    # Side cooling fin ribs
    for iz in range(5):
        servo_parts.append(make_box([0.078, 0.048, 0.004], center=(0.088, 0.004, -0.074 + iz * 0.009)))
    # Brass/stainless output spline boss centered strictly at SPRAY_SERVO_PIVOT
    brass_parts.append(make_revolved_profile([
        (0.016, 0.022),
        (0.016, 0.036),
        (0.012, 0.038),
        (0.012, 0.042),
    ], segments=28, axis="y", offset=(SPRAY_SERVO_PIVOT[0], 0.0, SPRAY_SERVO_PIVOT[2])))

    # 4. AK47 high-pressure airless spray gun body (centerline z = +0.032, pointing +X)
    # Main stainless machined barrel block
    gun_parts.append(make_rounded_box([0.168, 0.028, 0.034], bevel=0.005, center=(0.146, 0.0, 0.030)))
    # Rear spring tension adjustment knob
    gun_parts.append(make_revolved_profile([
        (0.012, 0.038),
        (0.014, 0.044),
        (0.014, 0.060),
        (0.010, 0.064),
    ], segments=24, axis="x", offset=(0.0, 0.0, 0.030)))
    # Front cylindrical needle valve barrel
    gun_parts.append(make_revolved_profile([
        (0.015, 0.228),
        (0.014, 0.250),
        (0.018, 0.252),
        (0.018, 0.262),
    ], segments=28, axis="x", offset=(0.0, 0.0, 0.032)))
    # Ergonomic swept AK47 pistol grip + internal paint filter cylinder
    grip_poly = [
        (0.088, 0.042),
        (0.132, 0.042),
        (0.110, 0.145),
        (0.070, 0.145),
    ]
    gun_parts.append(make_extruded_polygon_2d(grip_poly, -0.014, 0.014, axis="y"))
    # Cylindrical inline filter housing under grip
    gun_parts.append(make_revolved_profile([
        (0.019, 0.138),
        (0.020, 0.146),
        (0.020, 0.174),
        (0.015, 0.180),
    ], segments=28, axis="z", offset=(0.090, 0.0, 0.0)))
    # High-pressure swivel elbow inlet fitting (turns toward -X)
    brass_parts.append(make_hex_bolt(0.013, 0.018, axis="z", offset=(0.090, 0.0, 0.176)))
    gun_parts.append(make_cyl(0.011, 0.056, 0.092, segments=20, axis="x", offset=(0.0, 0.0, 0.194)))
    # Lower trigger guard bow (curved around bottom of trigger area, open on +Y side for linkage)
    guard_pts = np.array([
        [0.110, 0.0, 0.128],
        [0.155, 0.0, 0.132],
        [0.192, 0.0, 0.126],
        [0.212, 0.0, 0.095],
        [0.214, 0.0, 0.048],
    ])
    gun_parts.append(make_lofted_tube(guard_pts, 0.0055, segments=14, cap_ends=True))
    # Rear stainless trigger hinge clevis pin boss
    brass_parts.append(make_cyl(0.006, -0.017, 0.017, segments=16, axis="y", offset=(SPRAY_TRIGGER_PIVOT[0], 0.0, SPRAY_TRIGGER_PIVOT[2])))

    # 5. Curved high-pressure 3/8" black paint feed hose sweeping gracefully back to wrist bracket (Video 1)
    t = np.linspace(0.0, 1.0, 28)
    # Cubic Bezier from inlet [0.056, 0.0, 0.194] curving back & up to strain-relief collar on lower bracket [0.018, -0.012, 0.036]
    p0 = np.array([0.056, 0.0, 0.194])
    p1 = np.array([-0.060, -0.008, 0.215])
    p2 = np.array([-0.085, -0.015, 0.095])
    p3 = np.array([0.018, -0.010, 0.034])
    hose_pts = ((1 - t)[:, None] ** 3) * p0 + 3 * ((1 - t)[:, None] ** 2) * t[:, None] * p1 + 3 * (1 - t)[:, None] * (t[:, None] ** 2) * p2 + (t[:, None] ** 3) * p3
    hose_parts.append(make_lofted_tube(hose_pts, 0.0105, segments=20, cap_ends=True))
    # Crimp ferrules at hose inlet & wrist anchor
    brass_parts.append(make_cyl(0.013, 0.040, 0.062, segments=18, axis="x", offset=(0.0, 0.0, 0.194)))
    brass_parts.append(make_cyl(0.013, 0.008, 0.026, segments=18, axis="x", offset=(0.0, -0.010, 0.034)))

    # 6. FT-011 duckbill nozzle guard (deeper teal plastic)
    # Knurled retaining collar nut
    guard_parts.append(make_revolved_profile([
        (0.022, 0.258),
        (0.024, 0.264),
        (0.024, 0.278),
        (0.019, 0.284),
    ], segments=20, axis="x", offset=(0.0, 0.0, 0.032)))
    # Iconic twin duckbill flared protective ears (top & bottom in Z leaving horizontal fan opening clear!)
    for sign_z in (-1.0, 1.0):
        wing_poly = [
            (0.280, 0.032 + sign_z * 0.010),
            (0.312, 0.032 + sign_z * 0.022),
            (0.312, 0.032 + sign_z * 0.015),
            (0.284, 0.032 + sign_z * 0.006),
        ]
        guard_parts.append(make_extruded_polygon_2d(wing_poly, -0.024, 0.024, axis="y"))

    # 7. Reversible 827 airless nozzle tip (tungsten/black T-handle perpendicular to spray axis)
    tip_parts.append(make_cyl(0.0085, -0.026, 0.026, segments=20, axis="y", offset=(0.286, 0.0, 0.032)))
    # Central spray tip cartridge cylinder pointing forward
    tip_parts.append(make_cyl(0.0075, 0.282, 0.300, segments=20, axis="x", offset=(0.0, 0.0, 0.032)))
    # End arrow tabs
    tip_parts.append(make_rounded_box([0.012, 0.008, 0.028], bevel=0.002, center=(0.286, 0.026, 0.032)))
    tip_parts.append(make_rounded_box([0.012, 0.008, 0.020], bevel=0.002, center=(0.286, -0.026, 0.032)))

    fixed_out = []
    for suffix, mat, parts in [
        ("spray_flange_bracket.stl", "mat_metal_dark_alu", bracket_parts),
        ("spray_teal_guard.stl", "mat_fengtan_teal", teal_parts),
        ("spray_servo_body.stl", "mat_metal_dark_alu", servo_parts),
        ("spray_gun_body.stl", "mat_metal_stainless", gun_parts),
        ("spray_gun_hose.stl", "mat_arm_clamp_black", hose_parts),
        ("spray_nozzle_guard.stl", "mat_nozzle_guard", guard_parts),
        ("spray_nozzle_tip.stl", "mat_nozzle_tip", tip_parts),
        ("spray_status_led.stl", "mat_status_led", led_parts),
        ("spray_fittings_brass.stl", "mat_brass_connector", brass_parts),
    ]:
        stats = export_and_verify_stl(combine_solids(parts), TOOLS_DIR / suffix)
        fixed_out.append(make_mesh_entry(f"tools/{suffix}", mat, stats))

    # 8. Movable servo horn (`spray_servo_horn.stl`, origin strictly at SPRAY_SERVO_PIVOT)
    # Extends downward (+Z) so joint axis [0, -1, 0] with positive angle pulls tip backward (-X)!
    horn_parts = []
    # Clamped spline hub
    horn_parts.append(make_revolved_profile([
        (0.014, -0.004),
        (0.014, 0.012),
        (0.011, 0.015),
    ], segments=24, axis="y"))
    # Tapered anodized lever arm hanging downward to z = +0.052
    horn_poly = [
        (-0.012, 0.000),
        (0.012, 0.000),
        (0.007, 0.054),
        (-0.007, 0.054),
    ]
    horn_parts.append(make_extruded_polygon_2d(horn_poly, 0.001, 0.010, axis="y"))
    # Clevis linkage pin boss at tip
    horn_parts.append(make_cyl(0.0055, 0.008, 0.020, segments=16, axis="y", offset=(0.0, 0.0, 0.048)))
    # Push-pull linkage rod plugged squarely into trigger side linkage lug
    # Trigger lug in tool coords: [0.181, 0.022, 0.074] -> relative to horn pivot [0.095, 0.042, -0.052] = [0.086, -0.020, 0.126]
    rod_pts = np.array([
        [0.0, 0.014, 0.048],
        [0.043, -0.002, 0.088],
        [0.086, -0.018, 0.126],
    ])
    horn_parts.append(make_lofted_tube(rod_pts, 0.0038, segments=14, cap_ends=True))
    # Spherical-like clevis pin boss at lower rod end meeting trigger lug
    horn_parts.append(make_cyl(0.0055, -0.025, -0.011, segments=16, axis="y", offset=(0.086, 0.0, 0.126)))
    horn_stats = export_and_verify_stl(combine_solids(horn_parts), TOOLS_DIR / "spray_servo_horn.stl")
    horn_out = [make_mesh_entry("tools/spray_servo_horn.stl", "mat_metal_silver", horn_stats)]

    # 9. Movable AK47 trigger lever (`spray_trigger.stl`, origin strictly at SPRAY_TRIGGER_PIVOT)
    # Hangs downward (+Z) so joint axis [0, -1, 0] with positive angle pulls trigger back (-X) into grip!
    trig_parts = []
    trig_poly = [
        (-0.008, -0.004),
        (0.008, -0.004),
        (0.006, 0.036),
        (0.000, 0.068),
        (-0.009, 0.068),
        (-0.006, 0.034),
    ]
    trig_parts.append(make_extruded_polygon_2d(trig_poly, -0.007, 0.007, axis="y"))
    # Side linkage lug reaching toward +Y for servo horn alignment
    trig_parts.append(make_rounded_box([0.014, 0.040, 0.014], bevel=0.003, center=(-0.004, 0.022, 0.026)))
    trig_stats = export_and_verify_stl(combine_solids(trig_parts), TOOLS_DIR / "spray_trigger.stl")
    trig_out = [make_mesh_entry("tools/spray_trigger.stl", "mat_metal_silver", trig_stats)]

    return fixed_out, horn_out, trig_out


# ---------------------------------------------------------------------------
# End-Effector 2: Phi-225mm Disc Sander (mounted in tool_mount frame at [0.052,0,0] in arm_link6)
# Nested kinematics:
#   sander_mount -> sander_compliance_carrier -> sander_gimbal_pitch_link
#                -> sander_gimbal_yaw_link    -> sander_disc_link
# ---------------------------------------------------------------------------
SANDER_CARRIER_POS = [0.095, 0.0, 0.0]       # relative to tool_mount
SANDER_GIMBAL_IN_CARRIER = [0.085, 0.0, 0.0] # -> [0.180, 0.0, 0.0] in tool_mount
SANDER_DISC_IN_YAW = [0.056, 0.0, 0.0]       # -> [0.236, 0.0, 0.0] in tool_mount
SANDER_DISC_RADIUS = 0.1125                  # strictly Phi-225mm
SANDER_DISC_THICKNESS = 0.016                # strictly 16mm -> front face at x=0.016 in disc_link


def build_sander_tool() -> Dict[str, List[Dict]]:
    # --- 1. Fixed mounting housing + guide rods + helical spring + dual red lasers ---
    flange_parts = []
    rod_parts = []
    teal_parts = []
    laser_body_parts = []
    laser_lens_parts = []

    flange_parts.append(make_revolved_profile([
        (0.044, 0.000),
        (0.045, 0.005),
        (0.045, 0.016),
        (0.038, 0.020),
    ], segments=40, axis="x"))
    # Machined compliance housing block
    flange_parts.append(make_rounded_box([0.068, 0.132, 0.092], bevel=0.006, center=(0.050, 0.0, 0.0)))
    # Dual linear bushing collars around guide rods (y = +/-0.044)
    for dy in (-0.044, 0.044):
        flange_parts.append(make_cyl(0.015, 0.018, 0.088, segments=24, axis="x", offset=(0.0, dy, 0.0)))
        # Precision chrome guide shafts extending forward to carrier
        rod_parts.append(make_cyl(0.0085, 0.022, 0.128, segments=20, axis="x", offset=(0.0, dy, 0.0)))
        # Rear shaft retainer cap (proud of x=0.016 backplate to avoid coplanar z-fighting)
        rod_parts.append(make_cyl(0.0115, 0.009, 0.0155, segments=20, axis="x", offset=(0.0, dy, 0.0)))

    # Central helical compression spring between x=0.040 and x=0.095 (6 turns)
    t_sp = np.linspace(0.0, 1.0, 96)
    turns = 6.0
    spring_r = 0.0185
    spring_pts = np.column_stack([
        0.040 + 0.055 * t_sp,
        spring_r * np.cos(2.0 * math.pi * turns * t_sp),
        spring_r * np.sin(2.0 * math.pi * turns * t_sp),
    ])
    rod_parts.append(make_lofted_tube(spring_pts, 0.0032, segments=10, cap_ends=True))
    # Spring seat washer
    rod_parts.append(make_annulus(0.012, 0.024, 0.036, 0.042, segments=24, axis="x"))

    # Fengtan teal side/top cowl over compliance block (matches Video 2)
    teal_parts.append(make_rounded_box([0.074, 0.144, 0.014], bevel=0.005, center=(0.052, 0.0, -0.050)))
    teal_parts.append(make_rounded_box([0.068, 0.012, 0.098], bevel=0.004, center=(0.050, -0.068, -0.002)))
    teal_parts.append(make_rounded_box([0.068, 0.012, 0.098], bevel=0.004, center=(0.050, 0.068, -0.002)))

    # Twin side-mounted red laser alignment modules (matches the two red dots on wall in Video 2)
    for dy in (-0.094, 0.094):
        sign_y = 1.0 if dy > 0 else -1.0
        # Mounting bracket arm
        flange_parts.append(make_rounded_box([0.028, 0.032, 0.022], bevel=0.003, center=(0.054, sign_y * 0.078, 0.022)))
        # Cylindrical black laser housing pointing +X
        laser_body_parts.append(make_revolved_profile([
            (0.012, 0.032),
            (0.013, 0.036),
            (0.013, 0.088),
            (0.011, 0.092),
        ], segments=24, axis="x", offset=(0.0, dy, 0.022)))
        # Bright red laser emitter lens
        laser_lens_parts.append(make_cyl(0.0075, 0.091, 0.095, segments=20, axis="x", offset=(0.0, dy, 0.022)))

    mount_out = []
    for suffix, mat, parts in [
        ("sander_base_flange.stl", "mat_metal_dark_alu", flange_parts),
        ("sander_guide_rods.stl", "mat_metal_chrome", rod_parts),
        ("sander_teal_cover.stl", "mat_fengtan_teal", teal_parts),
        ("sander_laser_housings.stl", "mat_arm_clamp_black", laser_body_parts),
        ("sander_laser_lenses.stl", "mat_laser_red", laser_lens_parts),
    ]:
        stats = export_and_verify_stl(combine_solids(parts), TOOLS_DIR / suffix)
        mount_out.append(make_mesh_entry(f"tools/{suffix}", mat, stats))

    # --- 2. Compliance carrier (origin at SANDER_CARRIER_POS = [0.095, 0, 0]) ---
    carrier_frame_parts = []
    carrier_hw_parts = []
    # Front floating tie plate bridging the dual guide shafts
    carrier_frame_parts.append(make_rounded_box([0.016, 0.146, 0.086], bevel=0.004, center=(0.008, 0.0, 0.0)))
    # Dual yoke arms reaching forward to pitch pivot center [0.085, +/-0.088, 0.0]
    for dy in (-0.088, 0.088):
        sign_y = 1.0 if dy > 0 else -1.0
        # Side shoulder extension
        carrier_frame_parts.append(make_rounded_box([0.016, 0.036, 0.038], bevel=0.004, center=(0.008, sign_y * 0.072, 0.0)))
        # Forward yoke arm
        arm_poly = [
            (0.014, -0.020),
            (0.085, -0.014),
            (0.096, 0.000),
            (0.085, 0.014),
            (0.014, 0.020),
        ]
        carrier_frame_parts.append(make_extruded_polygon_2d(arm_poly, dy - 0.007, dy + 0.007, axis="y"))
        # Stainless pitch pivot pin
        carrier_hw_parts.append(make_cyl(0.007, dy - 0.013, dy + 0.013, segments=18, axis="y", offset=(0.085, 0.0, 0.0)))
    # Bearing clamp collars on dual shafts
    for dy in (-0.044, 0.044):
        carrier_hw_parts.append(make_cyl(0.013, -0.004, 0.020, segments=20, axis="x", offset=(0.0, dy, 0.0)))

    carrier_out = []
    for suffix, mat, parts in [
        ("sander_carrier_frame.stl", "mat_metal_dark_alu", carrier_frame_parts),
        ("sander_carrier_bolts.stl", "mat_metal_stainless", carrier_hw_parts),
    ]:
        stats = export_and_verify_stl(combine_solids(parts), TOOLS_DIR / suffix)
        carrier_out.append(make_mesh_entry(f"tools/{suffix}", mat, stats))

    # --- 3. Gimbal pitch link (outer yoke ring, origin strictly at gimbal center) ---
    pitch_parts = []
    # Rigid outer gimbal ring lying in Y-Z plane (r_in=0.068, r_out=0.080, width x in [-0.014, +0.014])
    pitch_parts.append(make_annulus(0.068, 0.080, -0.014, 0.014, segments=48, axis="x"))
    # Outer pitch boss lugs at +/-Y
    for sign_y in (-1.0, 1.0):
        pitch_parts.append(make_cyl(0.012, sign_y * 0.072, sign_y * 0.084, segments=18, axis="y"))
    # Inner yaw pivot pins at +/-Z connecting into motor housing
    for sign_z in (-1.0, 1.0):
        pitch_parts.append(make_cyl(0.0065, sign_z * 0.056, sign_z * 0.074, segments=18, axis="z"))
    pitch_stats = export_and_verify_stl(combine_solids(pitch_parts), TOOLS_DIR / "sander_gimbal_ring.stl")
    pitch_out = [make_mesh_entry("tools/sander_gimbal_ring.stl", "mat_metal_silver", pitch_stats)]

    # --- 4. Gimbal yaw link (flat motor + Phi-225mm vacuum shroud + brush skirt + Phi-40mm vacuum nozzle) ---
    motor_parts = []
    shroud_parts = []
    brush_parts = []
    hose_parts = []

    # Flat pancake brushless drive motor centered inside gimbal ring (r=0.056 < r_in=0.068)
    motor_parts.append(make_revolved_profile([
        (0.044, -0.022),
        (0.054, -0.018),
        (0.056, -0.012),
        (0.056, 0.026),
        (0.052, 0.032),
    ], segments=40, axis="x"))
    # Radial motor cooling fins
    for i in range(12):
        ang = i * (2.0 * math.pi / 12.0)
        fy, fz = 0.055 * math.cos(ang), 0.055 * math.sin(ang)
        motor_parts.append(make_box([0.034, 0.004, 0.008], center=(0.007, fy, fz), rot_axis=[1, 0, 0], rot_angle=ang))
    # Rear motor cap bolt ring
    for i in range(6):
        ang = i * (2.0 * math.pi / 6.0)
        motor_parts.append(make_hex_bolt(0.004, 0.005, axis="x", offset=(-0.024, 0.032 * math.cos(ang), 0.032 * math.sin(ang))))

    # Phi-225mm dust extraction shroud (revolves around X axis, wraps around disc with clearance)
    # Cross-section in (r, x): back dish plate from r=0.048..0.128, rim skirt forward to x=0.056
    shroud_cross = [
        (0.048, 0.026),
        (0.095, 0.028),
        (0.126, 0.034),
        (0.129, 0.038),
        (0.129, 0.056),
        (0.120, 0.056),
        (0.120, 0.041),
        (0.090, 0.036),
        (0.048, 0.036),
    ]
    shroud_parts.append(make_revolved_closed_cross_section(shroud_cross, segments=56, axis="x"))
    # Stiffening radial ribs on back of shroud
    for i in range(8):
        ang = i * (2.0 * math.pi / 8.0)
        if abs(ang - 2.35) < 0.35:
            continue  # leave room for vacuum port
        ry, rz = 0.088 * math.cos(ang), 0.088 * math.sin(ang)
        shroud_parts.append(make_box([0.009, 0.068, 0.007], center=(0.028, ry, rz), rot_axis=[1, 0, 0], rot_angle=ang))

    # Side-angled Phi-40mm vacuum extraction port nozzle (branching backward -X and down/side +Z/-Y)
    port_p0 = np.array([0.038, -0.064, 0.072])
    port_dir = np.array([-0.68, -0.45, 0.58])
    port_dir /= np.linalg.norm(port_dir)
    port_pts = np.array([port_p0 + d * port_dir for d in np.linspace(0.0, 0.095, 8)])
    port_rads = np.array([0.021, 0.020, 0.020, 0.0215, 0.020, 0.0215, 0.020, 0.0195])
    shroud_parts.append(make_lofted_tube(port_pts, port_rads, segments=28, cap_ends=True))

    # Smoothly tangent-matched ribbed silver-grey Phi-40mm vacuum hose stub sweeping backward from the nozzle
    t_h = np.linspace(0.0, 1.0, 96)
    h0 = port_pts[-1]
    h1 = h0 + 0.065 * port_dir
    h2 = h0 + np.array([-0.140, -0.020, 0.065])
    h3 = h0 + np.array([-0.210, -0.010, 0.055])
    hose_pts = ((1 - t_h)[:, None] ** 3) * h0 + 3 * ((1 - t_h)[:, None] ** 2) * t_h[:, None] * h1 + 3 * (1 - t_h)[:, None] * (t_h[:, None] ** 2) * h2 + (t_h[:, None] ** 3) * h3
    hose_rads = 0.0205 + 0.0020 * np.sin(2.0 * math.pi * 10.0 * t_h)
    hose_parts.append(make_lofted_tube(hose_pts, hose_rads, segments=28, cap_ends=True))
    # Clean hose end cuff ring (black rubber, extends slightly past grey hose cap to avoid coplanar z-fighting)
    end_tan = hose_pts[-1] - hose_pts[-2]
    end_tan = end_tan / (np.linalg.norm(end_tan) + 1e-12)
    cuff_pts = np.vstack([hose_pts[-4:], hose_pts[-1] + 0.004 * end_tan])
    brush_parts.append(make_lofted_tube(cuff_pts, np.full(len(cuff_pts), 0.0235), segments=28, cap_ends=True))

    # Black annular nylon bristle skirt on shroud rim (x=0.056..0.074, wraps past disc front face x=0.072)
    brush_parts.append(make_annulus(0.118, 0.127, 0.056, 0.074, segments=56, axis="x"))
    # Subtle bristle tuft ridges around outer face for realistic texture
    for i in range(36):
        ang = i * (2.0 * math.pi / 36.0)
        by, bz = 0.1265 * math.cos(ang), 0.1265 * math.sin(ang)
        brush_parts.append(make_box([0.017, 0.004, 0.006], center=(0.065, by, bz), rot_axis=[1, 0, 0], rot_angle=ang))

    yaw_out = []
    for suffix, mat, parts in [
        ("sander_motor_housing.stl", "mat_metal_dark_alu", motor_parts),
        ("sander_vacuum_shroud.stl", "mat_fengtan_teal", shroud_parts),
        ("sander_brush_skirt.stl", "mat_brush_black", brush_parts),
        ("sander_vacuum_hose_stub.stl", "mat_hose_grey", hose_parts),
    ]:
        stats = export_and_verify_stl(combine_solids(parts), TOOLS_DIR / suffix)
        yaw_out.append(make_mesh_entry(f"tools/{suffix}", mat, stats))

    # --- 5. Rotating Phi-225mm perforated sanding disc (strictly OD=0.225m, thickness=0.016m) ---
    pad_parts = [
        # Foam backing pad from x=0.000 to x=0.012, radius strictly 0.1125 m
        make_revolved_profile([
            (SANDER_DISC_RADIUS - 0.004, 0.000),
            (SANDER_DISC_RADIUS, 0.003),
            (SANDER_DISC_RADIUS, 0.012),
        ], segments=60, axis="x"),
        # Rear mounting drive hub flange (seats cleanly up to motor face)
        make_cyl(0.026, -0.024, 0.002, segments=28, axis="x"),
    ]
    pad_stats = export_and_verify_stl(combine_solids(pad_parts), TOOLS_DIR / "sander_disc_pad.stl")

    # Perforated abrasive sandpaper layer strictly x=0.012..0.016, OD=0.225 m (total disc thickness = 0.016 m)
    paper_mesh = make_perforated_sandpaper_disc(r_outer=SANDER_DISC_RADIUS, x0=0.012, x1=0.016, inner_arbor_r=0.014)
    paper_stats = export_and_verify_stl(paper_mesh, TOOLS_DIR / "sander_disc_sandpaper.stl")

    disc_out = [
        make_mesh_entry("tools/sander_disc_pad.stl", "mat_foam_pad", pad_stats),
        make_mesh_entry("tools/sander_disc_sandpaper.stl", "mat_sandpaper", paper_stats),
    ]

    return {
        "mount": mount_out,
        "compliance_carrier": carrier_out,
        "gimbal_pitch_link": pitch_out,
        "gimbal_yaw_link": yaw_out,
        "disc_link": disc_out,
    }


# ---------------------------------------------------------------------------
# Main Build & Manifest Generation
# ---------------------------------------------------------------------------
def main() -> int:
    ARM_DIR.mkdir(parents=True, exist_ok=True)
    TOOLS_DIR.mkdir(parents=True, exist_ok=True)

    # Clear previously generated STLs in our exclusive folders to keep directory tidy
    for d in (ARM_DIR, TOOLS_DIR):
        for old in d.glob("*.stl"):
            old.unlink()

    print("=== Building Fengtan 6m Robot Inverted 6-DOF Arm Meshes ===")
    arm_links = [
        {
            "name": "arm_base_link",
            "parent": "mast_stage2_link",
            "pos": [0.240, 0.0, 1.240],
            "quat_wxyz": [0.0, 1.0, 0.0, 0.0],
            "joint_name": None,
            "joint_axis": None,
            "joint_range": None,
            "meshes": build_arm_base_link(),
        },
        {
            "name": "arm_link1",
            "parent": "arm_base_link",
            "pos": [0.0, 0.0, 0.128],
            "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            "joint_name": "arm_joint1",
            "joint_axis": [0.0, 0.0, 1.0],
            "joint_range": [-3.14159, 3.14159],
            "meshes": build_arm_link1(),
        },
        {
            "name": "arm_link2",
            "parent": "arm_link1",
            "pos": [0.0, 0.135, 0.0],
            "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            "joint_name": "arm_joint2",
            "joint_axis": [0.0, 1.0, 0.0],
            "joint_range": [-3.14159, 3.14159],
            "meshes": build_arm_link2(),
        },
        {
            "name": "arm_link3",
            "parent": "arm_link2",
            "pos": [0.0, -0.120, 0.435],
            "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            "joint_name": "arm_joint3",
            "joint_axis": [0.0, 1.0, 0.0],
            "joint_range": [-2.85, 2.85],
            "meshes": build_arm_link3(),
        },
        {
            "name": "arm_link4",
            "parent": "arm_link3",
            "pos": [0.0, 0.0, 0.395],
            "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            "joint_name": "arm_joint4",
            "joint_axis": [0.0, 1.0, 0.0],
            "joint_range": [-3.14159, 3.14159],
            "meshes": build_arm_link4(),
        },
        {
            "name": "arm_link5",
            "parent": "arm_link4",
            "pos": [0.0, 0.115, 0.0],
            "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            "joint_name": "arm_joint5",
            "joint_axis": [0.0, 0.0, 1.0],
            "joint_range": [-3.14159, 3.14159],
            "meshes": build_arm_link5(),
        },
        {
            "name": "arm_link6",
            "parent": "arm_link5",
            "pos": [0.0, 0.0, 0.090],
            "quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            "joint_name": "arm_joint6",
            "joint_axis": [0.0, 1.0, 0.0],
            "joint_range": [-3.14159, 3.14159],
            "tool_flange_pos": [0.052, 0.0, 0.0],
            "tool_forward_axis_in_link6": [1.0, 0.0, 0.0],
            "tool_up_axis_in_link6": [0.0, 0.0, -1.0],
            "meshes": build_arm_link6(),
        },
    ]

    print("=== Building FT-P320 Spray End-Effector Meshes ===")
    spray_fixed, spray_horn, spray_trigger = build_spray_tool()

    print("=== Building Phi-225mm Disc Sander End-Effector Meshes ===")
    sander_parts = build_sander_tool()

    # Exact verification of sanding disc dimensions
    disc_pad_bbox = sander_parts["disc_link"][0]
    disc_paper_bbox = sander_parts["disc_link"][1]
    actual_od_y = disc_paper_bbox["bbox_max"][1] - disc_paper_bbox["bbox_min"][1]
    actual_od_z = disc_paper_bbox["bbox_max"][2] - disc_paper_bbox["bbox_min"][2]
    actual_thick = disc_paper_bbox["bbox_max"][0] - disc_pad_bbox["bbox_min"][0]
    assert abs(actual_od_y - 0.225) < 1e-3, f"Sandpaper OD Y mismatch: {actual_od_y}"
    assert abs(actual_od_z - 0.225) < 1e-3, f"Sandpaper OD Z mismatch: {actual_od_z}"
    assert abs(disc_paper_bbox["bbox_max"][0] - 0.016) < 1e-4, f"Disc front face mismatch: {disc_paper_bbox['bbox_max'][0]}"

    tool_flange_in_link6 = [0.052, 0.0, 0.0]

    manifest = {
        "schema_version": "1.0",
        "units": "meters",
        "stl_format": "binary",
        "effective_reach_m": 0.920,
        "coordinate_convention": {
            "arm_base_mount_in_stage2_pos": [0.240, 0.0, 1.240],
            "arm_base_mount_in_stage2_quat_wxyz": [0.0, 1.0, 0.0, 0.0],
            "tool_flange_pos": tool_flange_in_link6,
            "tool_mount_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            "tool_forward_axis_in_link6": [1.0, 0.0, 0.0],
            "tool_up_axis_in_link6": [0.0, 0.0, -1.0],
            "notes": (
                "Because arm_base_link is mounted upside down (quat=[0,1,0,0]), "
                "when sum(q2+q3+q4+q6)=0 in arm_link6 local frame: "
                "+X points world forward (toward wall), -Z points world UP, +Z points world DOWN, +Y points world right."
            ),
        },
        "materials": MATERIALS,
        "arm_links": arm_links,
        "spray_tool": {
            "name": "ft_p320_spray_tool",
            "mount_parent": "arm_link6",
            "mount_pos_in_link6": tool_flange_in_link6,
            "mount_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            "tool_forward_axis_in_link6": [1.0, 0.0, 0.0],
            "tcp_name": "spray_tcp",
            "tcp_pos_in_tool": SPRAY_TCP_IN_TOOL,
            "tcp_pos_in_link6": [
                round(tool_flange_in_link6[0] + SPRAY_TCP_IN_TOOL[0], 5),
                round(tool_flange_in_link6[1] + SPRAY_TCP_IN_TOOL[1], 5),
                round(tool_flange_in_link6[2] + SPRAY_TCP_IN_TOOL[2], 5),
            ],
            "spray_direction_in_tool": [1.0, 0.0, 0.0],
            "servo": {
                "joint_name": "spray_servo_joint",
                "pivot_pos_in_tool": SPRAY_SERVO_PIVOT,
                "joint_axis": [0.0, -1.0, 0.0],
                "joint_range": [0.0, 0.85],
                "meshes": spray_horn,
            },
            "trigger": {
                "joint_name": "spray_trigger_joint",
                "pivot_pos_in_tool": SPRAY_TRIGGER_PIVOT,
                "joint_axis": [0.0, -1.0, 0.0],
                "joint_range": [0.0, 0.55],
                "coupling_ratio_to_servo": 0.60,
                "meshes": spray_trigger,
            },
            "meshes": spray_fixed,
        },
        "sander_tool": {
            "name": "phi225_disc_sander_tool",
            "mount_parent": "arm_link6",
            "mount_pos_in_link6": tool_flange_in_link6,
            "mount_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
            "tool_forward_axis_in_link6": [1.0, 0.0, 0.0],
            "compliance_axis": [-1.0, 0.0, 0.0],
            "compliance_range": [-0.005, 0.045],
            "gimbal_center_in_tool": [
                round(SANDER_CARRIER_POS[0] + SANDER_GIMBAL_IN_CARRIER[0], 5),
                0.0,
                0.0,
            ],
            "spin_axis": [1.0, 0.0, 0.0],
            "disc_radius": SANDER_DISC_RADIUS,
            "disc_diameter": round(SANDER_DISC_RADIUS * 2.0, 5),
            "disc_thickness": SANDER_DISC_THICKNESS,
            "disc_face_pos_in_disc_link": [SANDER_DISC_THICKNESS, 0.0, 0.0],
            "disc_face_pos_in_tool": [
                round(SANDER_CARRIER_POS[0] + SANDER_GIMBAL_IN_CARRIER[0] + SANDER_DISC_IN_YAW[0] + SANDER_DISC_THICKNESS, 5),
                0.0,
                0.0,
            ],
            "disc_face_pos_in_link6": [
                round(tool_flange_in_link6[0] + SANDER_CARRIER_POS[0] + SANDER_GIMBAL_IN_CARRIER[0] + SANDER_DISC_IN_YAW[0] + SANDER_DISC_THICKNESS, 5),
                0.0,
                0.0,
            ],
            "disc_normal_in_tool": [1.0, 0.0, 0.0],
            "tcp_name": "sander_tcp",
            "tcp_pos_in_disc_link": [SANDER_DISC_THICKNESS, 0.0, 0.0],
            "tcp_pos_in_tool": [
                round(SANDER_CARRIER_POS[0] + SANDER_GIMBAL_IN_CARRIER[0] + SANDER_DISC_IN_YAW[0] + SANDER_DISC_THICKNESS, 5),
                0.0,
                0.0,
            ],
            "links": {
                "sander_mount": {
                    "parent": "arm_link6",
                    "pos": tool_flange_in_link6,
                    "meshes": sander_parts["mount"],
                },
                "sander_compliance_carrier": {
                    "parent": "sander_mount",
                    "pos": SANDER_CARRIER_POS,
                    "joint_name": "sander_compliance_joint",
                    "joint_type": "slide",
                    "joint_axis": [-1.0, 0.0, 0.0],
                    "joint_range": [-0.005, 0.045],
                    "meshes": sander_parts["compliance_carrier"],
                },
                "sander_gimbal_pitch_link": {
                    "parent": "sander_compliance_carrier",
                    "pos": SANDER_GIMBAL_IN_CARRIER,
                    "joint_name": "sander_gimbal_pitch_joint",
                    "joint_type": "hinge",
                    "joint_axis": [0.0, 1.0, 0.0],
                    "joint_range": [-0.35, 0.35],
                    "meshes": sander_parts["gimbal_pitch_link"],
                },
                "sander_gimbal_yaw_link": {
                    "parent": "sander_gimbal_pitch_link",
                    "pos": [0.0, 0.0, 0.0],
                    "joint_name": "sander_gimbal_yaw_joint",
                    "joint_type": "hinge",
                    "joint_axis": [0.0, 0.0, 1.0],
                    "joint_range": [-0.35, 0.35],
                    "meshes": sander_parts["gimbal_yaw_link"],
                },
                "sander_disc_link": {
                    "parent": "sander_gimbal_yaw_link",
                    "pos": SANDER_DISC_IN_YAW,
                    "joint_name": "sander_spin_joint",
                    "joint_type": "hinge",
                    "joint_axis": [1.0, 0.0, 0.0],
                    "joint_range": None,
                    "meshes": sander_parts["disc_link"],
                },
            },
        },
    }

    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    # Full summary & final sanity scan across all generated STLs
    arm_stls = sorted(ARM_DIR.glob("*.stl"))
    tool_stls = sorted(TOOLS_DIR.glob("*.stl"))
    total_faces = 0
    for p in arm_stls + tool_stls:
        size = p.stat().st_size
        with open(p, "rb") as f:
            hdr = f.read(80)
            n = struct.unpack("<I", f.read(4))[0]
        assert size == 84 + 50 * n
        assert not hdr.startswith(b"solid ")
        total_faces += n
        print(f"  [OK] {p.parent.name}/{p.name:30s}  tris={n:6d}  bytes={size:8d}")

    print(
        f"\nDONE: arm_stls={len(arm_stls)}, tool_stls={len(tool_stls)}, "
        f"total_stls={len(arm_stls) + len(tool_stls)}, total_tris={total_faces}"
    )
    print(f"Sander disc OD: Y={actual_od_y:.4f}m, Z={actual_od_z:.4f}m, front_x={disc_paper_bbox['bbox_max'][0]:.4f}m (pad+paper={actual_thick:.4f}m)")
    print(f"Manifest written: {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
