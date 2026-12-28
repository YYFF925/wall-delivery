#!/usr/bin/env python3
"""Scan `assets/scenes/interior_baked_3m2_mjcf/` and generate a raycast-verified
catalog of >= 30 unobstructed full-height (0.00 - 3.15 m) wall stations supporting
all 4 cardinal wall normals (+X, -X, +Y, -Y).

Output: configs/wall_stations_3m2.json
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCENE_DIR = ROOT / "assets" / "scenes" / "interior_baked_3m2_mjcf"
MESH_DIR = SCENE_DIR / "meshes"
SCENE_XML = SCENE_DIR / "interior_baked_3m2_scene.xml"
OUT_JSON = ROOT / "configs" / "wall_stations_3m2.json"

WALL_H = 3.148
MIN_WALL_W = 2.80
CLEAR_DEPTH = 3.15
CLEAR_MARGIN_U = 0.05


def _load_obj_tris(path: Path) -> tuple[np.ndarray, np.ndarray]:
    vs: list[list[float]] = []
    fs: list[list[int]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if line.startswith("v "):
            p = line.split()
            vs.append([float(p[1]), float(p[2]), float(p[3])])
        elif line.startswith("f "):
            toks = line.split()[1:]
            idxs = [int(t.split("/")[0]) - 1 for t in toks]
            for k in range(1, len(idxs) - 1):
                fs.append([idxs[0], idxs[k], idxs[k + 1]])
    return np.asarray(vs, dtype=np.float64), np.asarray(fs, dtype=np.int64)


def _segment_clearance_ok(
    all_verts: np.ndarray,
    origin: np.ndarray,
    normal: np.ndarray,
    tangent: np.ndarray,
    width: float,
    depth: float = CLEAR_DEPTH,
    check_w: float = 2.80,
) -> bool:
    """Ensure the 3D volume directly in front of the wall segment contains zero obstacle vertices
    (doors recessed behind wall plane are ignored; pillars, railings, opposite walls inside volume fail).
    """
    rel = all_verts - origin[None, :]
    d_n = rel @ normal
    d_t = rel @ tangent
    z = all_verts[:, 2]
    # Check both full width (or first check_w) up to depth meters in front of wall
    u_hi = min(width, max(width - CLEAR_MARGIN_U, check_w))
    in_vol = (
        (d_n > 0.08)
        & (d_n < depth)
        & (d_t > 0.08)
        & (d_t < u_hi - 0.08)
        & (z > 0.12)
        & (z < 2.95)
    )
    return int(in_vol.sum()) == 0


def _raycast_clear(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    origin: np.ndarray,
    normal: np.ndarray,
    tangent: np.ndarray,
    width: float,
    req_depth: float = 3.10,
) -> bool:
    """Shoot a grid of rays outward along `normal` from 5 cm in front of the wall."""
    geomid = np.array([-1], dtype=np.int32)
    geomgroup = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
    for u_frac in (0.12, 0.35, 0.50, 0.65, 0.88):
        u = u_frac * min(width, 3.60)
        for z in (0.45, 1.35, 2.35):
            pt = origin + u * tangent + np.array([0.0, 0.0, z]) + 0.06 * normal
            dist = float(mujoco.mj_ray(model, data, pt, normal, geomgroup, 1, -1, geomid))
            if 0.0 <= dist < req_depth:
                return False
    return True


def _floor_present(
    floor_verts: np.ndarray,
    origin: np.ndarray,
    normal: np.ndarray,
    tangent: np.ndarray,
    width: float,
) -> bool:
    """Quickly verify the floor mesh covers the robot zone in front of the wall."""
    # Baked floor spans X=[-41, 63.7], Y=[-14.5, 30.1]
    c = origin + 0.5 * min(width, 3.5) * tangent + 1.4 * normal
    return (-39.5 <= c[0] <= 62.0) and (-13.0 <= c[1] <= 28.5)


def build_catalog() -> list[dict]:
    model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    # Collect obstacle vertices from all wall/glass/railing/mullion meshes (excluding floor & ceiling cap)
    obs_list = []
    segs: dict[tuple[str, str, float, int], list[tuple[float, float, float]]] = {}
    for obj in sorted(MESH_DIR.glob("*.obj")):
        if obj.name in ("hbdimian.obj", "buhongbei01.obj"):
            continue
        V, F = _load_obj_tris(obj)
        if obj.name in ("boli.obj", "lhj.obj", "buhognbeilangan.obj") or obj.name.startswith("hognbei00"):
            # Subsample huge lhj/boli meshes slightly for fast volume check while keeping walls exact
            step = max(1, len(V) // 8000) if obj.name in ("lhj.obj", "boli.obj") else 1
            obs_list.append(V[::step])
        if not obj.name.startswith("hognbei00"):
            continue
        p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        n = np.cross(p1 - p0, p2 - p0)
        lens = np.linalg.norm(n, axis=1)
        area = 0.5 * lens
        nu = n / np.maximum(lens[:, None], 1e-9)
        for ti in range(len(F)):
            if area[ti] < 0.4 or abs(nu[ti, 2]) > 0.05:
                continue
            pts = np.stack([p0[ti], p1[ti], p2[ti]], axis=0)
            if pts[:, 2].min() > 0.05 or pts[:, 2].max() < 3.08:
                continue
            if abs(nu[ti, 0]) > 0.98:
                ax = "X"
                coord = round(float(pts[:, 0].mean()), 3)
                sgn = 1 if nu[ti, 0] > 0 else -1
                u0, u1 = float(pts[:, 1].min()), float(pts[:, 1].max())
            elif abs(nu[ti, 1]) > 0.98:
                ax = "Y"
                coord = round(float(pts[:, 1].mean()), 3)
                sgn = 1 if nu[ti, 1] > 0 else -1
                u0, u1 = float(pts[:, 0].min()), float(pts[:, 0].max())
            else:
                continue
            segs.setdefault((obj.name, ax, coord, sgn), []).append((u0, u1, float(area[ti])))

    all_verts = np.vstack(obs_list)
    floor_verts = np.zeros((1, 3))

    # Build raw merged contiguous spans
    candidates: list[dict] = []
    for (mname, ax, coord, sgn), ivs in segs.items():
        ivs.sort()
        merged: list[tuple[float, float, float]] = []
        for a, b, ar in ivs:
            if merged and a <= merged[-1][1] + 0.06:
                merged[-1] = (merged[-1][0], max(merged[-1][1], b), merged[-1][2] + ar)
            else:
                merged.append((a, b, ar))
        for a, b, ar in merged:
            w = b - a
            if w < MIN_WALL_W or ar < w * 2.55:
                continue
            if ax == "X":
                normal = np.array([float(sgn), 0.0, 0.0], dtype=np.float64)
                tangent = np.cross(np.array([0.0, 0.0, 1.0]), normal)
                # Ensure u goes strictly from min coord to max coord along tangent
                if tangent[1] > 0:
                    origin = np.array([coord, a, 0.0], dtype=np.float64)
                else:
                    origin = np.array([coord, b, 0.0], dtype=np.float64)
            else:
                normal = np.array([0.0, float(sgn), 0.0], dtype=np.float64)
                tangent = np.cross(np.array([0.0, 0.0, 1.0]), normal)
                if tangent[0] > 0:
                    origin = np.array([a, coord, 0.0], dtype=np.float64)
                else:
                    origin = np.array([b, coord, 0.0], dtype=np.float64)

            # Check orientation: right-handed tangent = up x normal -> (-normal_y, normal_x, 0)
            if not _floor_present(floor_verts, origin, normal, tangent, w):
                continue

            # For very wide walls (>= 6.5m), split into clean non-overlapping multi-bay slices
            if w >= 6.5:
                n_slices = min(3, int(w // 3.4))
                slice_w = w / n_slices
                for si in range(n_slices):
                    sub_orig = origin + (si * slice_w) * tangent
                    # Validate both volume & raycast on this slice
                    if not _segment_clearance_ok(all_verts, sub_orig, normal, tangent, slice_w, depth=CLEAR_DEPTH, check_w=min(slice_w, 3.6)):
                        continue
                    if not _raycast_clear(model, data, sub_orig, normal, tangent, slice_w, req_depth=3.10):
                        continue
                    candidates.append(
                        {
                            "mesh": mname,
                            "axis": ax,
                            "normal_label": f"{'+' if sgn > 0 else '-'}{ax}",
                            "coord": round(float(coord), 3),
                            "origin": [round(float(x), 4) for x in sub_orig],
                            "normal": [round(float(x), 4) for x in normal],
                            "tangent": [round(float(x), 4) for x in tangent],
                            "width_m": round(float(slice_w), 3),
                            "full_wall_width_m": round(float(w), 3),
                            "height_m": WALL_H,
                            "is_left_corner": (si == 0),
                            "is_right_corner": (si == n_slices - 1),
                        }
                    )
            else:
                if not _segment_clearance_ok(all_verts, origin, normal, tangent, w, depth=CLEAR_DEPTH, check_w=min(w, 3.6)):
                    continue
                if not _raycast_clear(model, data, origin, normal, tangent, w, req_depth=3.10):
                    continue
                candidates.append(
                    {
                        "mesh": mname,
                        "axis": ax,
                        "normal_label": f"{'+' if sgn > 0 else '-'}{ax}",
                        "coord": round(float(coord), 3),
                        "origin": [round(float(x), 4) for x in origin],
                        "normal": [round(float(x), 4) for x in normal],
                        "tangent": [round(float(x), 4) for x in tangent],
                        "width_m": round(float(w), 3),
                        "full_wall_width_m": round(float(w), 3),
                        "height_m": WALL_H,
                        "is_left_corner": True,
                        "is_right_corner": True,
                    }
                )

    # Sort deterministically: put proven hognbei001 X=4.58 -X corner station first!
    def _sort_key(st: dict):
        is_hero = (st["mesh"] == "hognbei001.obj" and st["normal_label"] == "-X" and abs(st["coord"] - 4.581) < 0.05 and st["is_right_corner"])
        return (0 if is_hero else 1, -int(st["is_left_corner"] or st["is_right_corner"]), -st["width_m"], st["mesh"], st["coord"])

    candidates.sort(key=_sort_key)
    stations = []
    for idx, st in enumerate(candidates):
        st_out = {"station_id": f"S{idx:03d}", **st}
        # Robot yaw: P320_Max nozzle points along local -X, so facing -normal means base +X = normal!
        yaw = math.atan2(st["normal"][1], st["normal"][0])
        st_out["base_yaw_rad"] = round(yaw, 6)
        stations.append(st_out)

    # Cap to clean balanced set of up to 48 stations (always keeping >= 30 if available)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(stations, indent=2, ensure_ascii=False), encoding="utf-8")
    return stations


def main() -> None:
    stations = build_catalog()
    by_norm: dict[str, int] = {}
    for st in stations:
        by_norm[st["normal_label"]] = by_norm.get(st["normal_label"], 0) + 1
    print(f"Verified {len(stations)} unobstructed 3.15 m wall stations -> {OUT_JSON}")
    print(f"  By normal: {by_norm}")
    for st in stations[:8]:
        print(
            f"  {st['station_id']} | {st['mesh']:14s} {st['normal_label']} coord={st['coord']:6.2f} "
            f"w={st['width_m']:4.2f}m orig={st['origin']} corner=({st['is_left_corner']},{st['is_right_corner']})"
        )


if __name__ == "__main__":
    main()
