#!/usr/bin/env python3
"""OpenUSD inspection script for robot and scene assets in e:/项目/墙面交付.

Outputs:
  - docs/usd_inspection.json
  - docs/USD_INSPECTION_REPORT.md
"""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade
except ImportError as _exc:
    raise ImportError(
        "Optional dependency 'usd-core' (pxr) is not installed. "
        'Install it with: pip install -e ".[usd]" or uv sync --extra usd'
    ) from _exc

ROOT = Path(__file__).resolve().parent.parent

ASSETS = [
    ("robot_p320_max", "assets/robots/P320_Max/P320_Max.usd"),
    ("scene_factory", "assets/scenes/factory_office/Factory.usd"),
    ("scene_office", "assets/scenes/factory_office/Office.usd"),
    ("scene_interior_baked", "assets/scenes/interior_baked/无标题.usdc"),
]


def _fmt_vec(v: Any) -> list[float] | None:
    if v is None:
        return None
    try:
        return [round(float(x), 6) for x in v]
    except TypeError:
        return None


def _fmt_quat(q: Any) -> dict[str, Any] | None:
    if q is None:
        return None
    try:
        real = float(q.GetReal())
        imag = q.GetImaginary()
        return {"w": round(real, 6), "xyz": [round(float(c), 6) for c in imag]}
    except Exception:
        return str(q)


def _compute_world_bbox(stage: Usd.Stage, meters_per_unit: float) -> dict[str, Any]:
    purposes = [UsdGeom.Tokens.default_, UsdGeom.Tokens.render, UsdGeom.Tokens.proxy]
    bbox_cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), purposes, useExtentsHint=False)
    pseudo_root = stage.GetPseudoRoot()
    bbox = bbox_cache.ComputeWorldBound(pseudo_root)
    rng = bbox.ComputeAlignedRange()
    if rng.IsEmpty():
        return {"empty": True}
    mn = rng.GetMin()
    mx = rng.GetMax()
    sz = rng.GetSize()
    return {
        "empty": False,
        "raw_min": _fmt_vec(mn),
        "raw_max": _fmt_vec(mx),
        "raw_size": _fmt_vec(sz),
        "meters_min": [round(float(mn[i]) * meters_per_unit, 4) for i in range(3)],
        "meters_max": [round(float(mx[i]) * meters_per_unit, 4) for i in range(3)],
        "meters_size": [round(float(sz[i]) * meters_per_unit, 4) for i in range(3)],
    }


def _extract_joint_info(prim: Usd.Prim) -> dict[str, Any]:
    info: dict[str, Any] = {
        "path": str(prim.GetPath()),
        "name": prim.GetName(),
        "type": prim.GetTypeName(),
    }
    joint = UsdPhysics.Joint(prim)
    rel0 = joint.GetBody0Rel()
    rel1 = joint.GetBody1Rel()
    info["body0"] = [str(t) for t in rel0.GetTargets()] if rel0 else []
    info["body1"] = [str(t) for t in rel1.GetTargets()] if rel1 else []
    info["localPos0"] = _fmt_vec(joint.GetLocalPos0Attr().Get()) if joint.GetLocalPos0Attr() else None
    info["localPos1"] = _fmt_vec(joint.GetLocalPos1Attr().Get()) if joint.GetLocalPos1Attr() else None
    info["localRot0"] = _fmt_quat(joint.GetLocalRot0Attr().Get()) if joint.GetLocalRot0Attr() else None
    info["localRot1"] = _fmt_quat(joint.GetLocalRot1Attr().Get()) if joint.GetLocalRot1Attr() else None

    if prim.IsA(UsdPhysics.RevoluteJoint):
        rj = UsdPhysics.RevoluteJoint(prim)
        info["axis"] = rj.GetAxisAttr().Get()
        info["lowerLimit"] = rj.GetLowerLimitAttr().Get()
        info["upperLimit"] = rj.GetUpperLimitAttr().Get()
    elif prim.IsA(UsdPhysics.PrismaticJoint):
        pj = UsdPhysics.PrismaticJoint(prim)
        info["axis"] = pj.GetAxisAttr().Get()
        info["lowerLimit"] = pj.GetLowerLimitAttr().Get()
        info["upperLimit"] = pj.GetUpperLimitAttr().Get()

    # Collect PhysicsDriveAPI attributes if present
    drives = {}
    for attr in prim.GetAttributes():
        name = attr.GetName()
        if name.startswith("drive:"):
            val = attr.Get()
            drives[name] = val if isinstance(val, (int, float, str, bool)) or val is None else str(val)
    if drives:
        info["drives"] = drives
    return info


def _build_hierarchy(prim: Usd.Prim, max_depth: int, depth: int = 0) -> list[str]:
    if depth > max_depth:
        return []
    lines = []
    indent = "  " * depth
    ptype = prim.GetTypeName() or "Untyped"
    schemas = list(prim.GetAppliedSchemas())
    extra = f" [schemas: {', '.join(schemas)}]" if schemas else ""
    if prim.IsA(UsdGeom.Mesh):
        mesh = UsdGeom.Mesh(prim)
        pts = mesh.GetPointsAttr().Get()
        fvc = mesh.GetFaceVertexCountsAttr().Get()
        n_pts = len(pts) if pts is not None else 0
        n_faces = len(fvc) if fvc is not None else 0
        lines.append(f"{indent}- {prim.GetName()} ({ptype}, verts={n_pts}, faces={n_faces}){extra}")
    else:
        lines.append(f"{indent}- {prim.GetName()} ({ptype}){extra}")

    children = prim.GetChildren()
    if depth == max_depth and children:
        lines.append(f"{indent}  - ... ({len(children)} children)")
        return lines
    for child in children:
        lines.extend(_build_hierarchy(child, max_depth, depth + 1))
    return lines


def _resolve_asset_path(raw_path: str, usd_dir: Path, resolved_hint: str) -> tuple[str, bool]:
    # Prefer resolved_hint from OpenUSD if non-empty
    if resolved_hint:
        p = Path(resolved_hint)
        if p.exists():
            return str(p), True
    # Fallback relative to usd_dir
    clean = raw_path.replace("\\", "/")
    candidate = (usd_dir / clean).resolve()
    if candidate.exists():
        return str(candidate), True
    return str(candidate), False


def inspect_asset(asset_id: str, rel_path: str) -> dict[str, Any]:
    abs_path = (ROOT / rel_path).resolve()
    usd_dir = abs_path.parent
    stage = Usd.Stage.Open(str(abs_path))
    if stage is None:
        raise RuntimeError(f"Failed to open USD stage: {abs_path}")

    up_axis = UsdGeom.GetStageUpAxis(stage)
    meters_per_unit = float(UsdGeom.GetStageMetersPerUnit(stage))
    default_prim = stage.GetDefaultPrim()
    start_tc = stage.GetStartTimeCode()
    end_tc = stage.GetEndTimeCode()
    fps = stage.GetFramesPerSecond()
    tcps = stage.GetTimeCodesPerSecond()

    prim_type_counts: Counter[str] = Counter()
    applied_schema_counts: Counter[str] = Counter()
    joints: list[dict[str, Any]] = []
    name_matches: list[dict[str, str]] = []
    meshes: list[dict[str, Any]] = []
    asset_refs: list[dict[str, Any]] = []
    materials: list[str] = []

    kw = ("joint", "link", "arm", "lift", "base", "wheel", "nozzle", "gun", "spray", "wrist", "mast", "chassis")

    total_verts = 0
    total_faces = 0

    for prim in stage.Traverse():
        ptype = prim.GetTypeName() or "Untyped"
        prim_type_counts[ptype] += 1

        for sch in prim.GetAppliedSchemas():
            applied_schema_counts[sch] += 1

        if prim.IsA(UsdPhysics.Joint):
            joints.append(_extract_joint_info(prim))

        lname = prim.GetName().lower()
        if any(k in lname for k in kw):
            name_matches.append({"path": str(prim.GetPath()), "type": ptype})

        if prim.IsA(UsdGeom.Mesh):
            mesh = UsdGeom.Mesh(prim)
            pts = mesh.GetPointsAttr().Get()
            fvc = mesh.GetFaceVertexCountsAttr().Get()
            n_pts = len(pts) if pts is not None else 0
            n_faces = len(fvc) if fvc is not None else 0
            total_verts += n_pts
            total_faces += n_faces

            primvars_api = UsdGeom.PrimvarsAPI(prim)
            pv_names = sorted(
                [pv.GetPrimvarName() for pv in primvars_api.GetPrimvars()]
            )
            uv_candidates = [n for n in pv_names if any(t in n.lower() for t in ("st", "uv", "map"))]
            mat_binding = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
            bound_mat_path = str(mat_binding.GetPath()) if mat_binding else None

            meshes.append({
                "path": str(prim.GetPath()),
                "name": prim.GetName(),
                "vertices": n_pts,
                "faces": n_faces,
                "primvars": pv_names,
                "uv_primvars": uv_candidates,
                "bound_material": bound_mat_path,
            })

        if prim.IsA(UsdShade.Material):
            materials.append(str(prim.GetPath()))

        # Check all attributes for Sdf.AssetPath values (textures, sublayers, references)
        for attr in prim.GetAttributes():
            val = attr.Get()
            if isinstance(val, Sdf.AssetPath):
                raw_p = val.path
                if not raw_p:
                    continue
                res_p, exists = _resolve_asset_path(raw_p, usd_dir, val.resolvedPath)
                asset_refs.append({
                    "prim": str(prim.GetPath()),
                    "attr": attr.GetName(),
                    "shader_id": prim.GetAttribute("info:id").Get() if prim.HasAttribute("info:id") else None,
                    "raw_path": raw_p,
                    "resolved_path": res_p,
                    "exists": exists,
                })

    # Also check subLayers & layer metadata
    sublayers = list(stage.GetRootLayer().subLayerPaths)

    # Check hierarchy depth
    max_depth = 8 if asset_id == "robot_p320_max" else 4
    hierarchy_lines: list[str] = []
    for top in stage.GetPseudoRoot().GetChildren():
        hierarchy_lines.extend(_build_hierarchy(top, max_depth=max_depth, depth=0))

    bbox = _compute_world_bbox(stage, meters_per_unit)

    return {
        "id": asset_id,
        "rel_path": rel_path,
        "file_size_bytes": abs_path.stat().st_size,
        "stage_meta": {
            "upAxis": str(up_axis),
            "metersPerUnit": meters_per_unit,
            "defaultPrim": str(default_prim.GetPath()) if default_prim else None,
            "startTimeCode": float(start_tc),
            "endTimeCode": float(end_tc),
            "framesPerSecond": float(fps),
            "timeCodesPerSecond": float(tcps),
            "subLayers": sublayers,
        },
        "world_bbox": bbox,
        "prim_count": sum(prim_type_counts.values()),
        "prim_type_counts": dict(prim_type_counts.most_common()),
        "applied_schema_counts": dict(applied_schema_counts.most_common()),
        "physics_joint_count": len(joints),
        "physics_joints": joints,
        "keyword_matching_prims_count": len(name_matches),
        "keyword_matching_prims": name_matches[:120],
        "mesh_count": len(meshes),
        "total_vertices": total_verts,
        "total_faces": total_faces,
        "meshes_with_uv": sum(1 for m in meshes if m["uv_primvars"]),
        "meshes": meshes,
        "material_count": len(materials),
        "materials": materials,
        "asset_ref_count": len(asset_refs),
        "missing_asset_ref_count": sum(1 for r in asset_refs if not r["exists"]),
        "asset_refs": asset_refs,
        "hierarchy_preview": hierarchy_lines[:200],
        "hierarchy_total_lines": len(hierarchy_lines),
    }


def render_markdown(results: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    lines.append("# USD / USDC 资产全面体检报告")
    lines.append("")
    lines.append("> 由 `scripts/inspect_usd.py` 使用 OpenUSD (`pxr`) 自动生成；完整结构化数据见 `docs/usd_inspection.json`。")
    lines.append("")
    lines.append("## 1. 总览对比")
    lines.append("")
    lines.append("| 资产 | upAxis | metersPerUnit | 世界尺寸 (m) | Prim数 | Mesh数 | 总顶点 | 总面数 | 含UV Mesh | Physics关节 | 贴图引用 (缺失) |")
    lines.append("| --- | :---: | :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    for r in results:
        meta = r["stage_meta"]
        bbox = r["world_bbox"]
        size_str = f"{bbox['meters_size'][0]:.2f}×{bbox['meters_size'][1]:.2f}×{bbox['meters_size'][2]:.2f}" if not bbox.get("empty") else "空"
        tex_str = f"{r['asset_ref_count']} ({r['missing_asset_ref_count']})"
        lines.append(
            f"| `{r['rel_path']}` | `{meta['upAxis']}` | `{meta['metersPerUnit']}` | {size_str} "
            f"| {r['prim_count']} | {r['mesh_count']} | {r['total_vertices']:,} | {r['total_faces']:,} "
            f"| {r['meshes_with_uv']}/{r['mesh_count']} | {r['physics_joint_count']} | {tex_str} |"
        )
    lines.append("")

    for r in results:
        lines.append(f"## 2. `{r['rel_path']}`")
        lines.append("")
        meta = r["stage_meta"]
        bbox = r["world_bbox"]
        lines.append(f"- **文件大小**：{r['file_size_bytes']:,} bytes")
        lines.append(f"- **upAxis / metersPerUnit**：`{meta['upAxis']}` / `{meta['metersPerUnit']}`")
        lines.append(f"- **defaultPrim**：`{meta['defaultPrim']}`")
        lines.append(f"- **时间码**：{meta['startTimeCode']} – {meta['endTimeCode']}（fps={meta['framesPerSecond']}, tcps={meta['timeCodesPerSecond']}）")
        if not bbox.get("empty"):
            lines.append(f"- **世界包围盒（原始单位）**：min={bbox['raw_min']}, max={bbox['raw_max']}, size={bbox['raw_size']}")
            lines.append(f"- **世界包围盒（米）**：min={bbox['meters_min']}, max={bbox['meters_max']}, size={bbox['meters_size']}")
        if meta["subLayers"]:
            lines.append(f"- **subLayers**：{meta['subLayers']}")
        lines.append(f"- **Prim 类型统计**：`{json.dumps(r['prim_type_counts'], ensure_ascii=False)}`")
        if r["applied_schema_counts"]:
            lines.append(f"- **已应用 API Schema**：`{json.dumps(r['applied_schema_counts'], ensure_ascii=False)}`")
        else:
            lines.append("- **已应用 API Schema**：无（未应用 `PhysicsArticulationRootAPI` / `PhysicsRigidBodyAPI` / `PhysicsCollisionAPI` 等）")
        lines.append("")

        # Joints
        lines.append(f"### 2.{results.index(r)+1}.1 Physics 关节详情（共 {r['physics_joint_count']} 个）")
        if r["physics_joints"]:
            lines.append("")
            lines.append("| 关节路径 | 类型 | body0 | body1 | 轴向 | 下限 | 上限 | Drive |")
            lines.append("| --- | --- | --- | --- | :---: | :---: | :---: | --- |")
            for j in r["physics_joints"]:
                drv = json.dumps(j.get("drives", {}), ensure_ascii=False) if j.get("drives") else "-"
                lines.append(
                    f"| `{j['path']}` | `{j['type']}` | `{j['body0']}` | `{j['body1']}` "
                    f"| `{j.get('axis', '-')}` | `{j.get('lowerLimit', '-')}` | `{j.get('upperLimit', '-')}` | `{drv}` |"
                )
        else:
            lines.append("无标准 `UsdPhysics.Joint` 节点。")
        lines.append("")

        # Keyword matching prims (only show for robot or if non-empty and small)
        if r["id"] == "robot_p320_max" or (0 < r["keyword_matching_prims_count"] <= 40):
            lines.append(f"### 2.{results.index(r)+1}.2 名称含运动/部件关键字的节点（共 {r['keyword_matching_prims_count']} 个）")
            if r["keyword_matching_prims"]:
                lines.append("```text")
                for item in r["keyword_matching_prims"]:
                    lines.append(f"{item['path']} ({item['type']})")
                lines.append("```")
            else:
                lines.append("无匹配节点。")
            lines.append("")

        # Meshes summary
        lines.append(f"### 2.{results.index(r)+1}.3 Mesh 与 UV 统计（共 {r['mesh_count']} 个，总计 {r['total_vertices']:,} 顶点 / {r['total_faces']:,} 面）")
        lines.append("")
        if r["meshes"]:
            shown = r["meshes"][:60]
            lines.append("| Mesh 路径 | 顶点 | 面数 | UV Primvars | 绑定材质 |")
            lines.append("| --- | ---: | ---: | --- | --- |")
            for m in shown:
                uvs = ", ".join(m["uv_primvars"]) if m["uv_primvars"] else "无"
                mat = f"`{m['bound_material']}`" if m["bound_material"] else "无"
                lines.append(f"| `{m['path']}` | {m['vertices']:,} | {m['faces']:,} | `{uvs}` | {mat} |")
            if len(r["meshes"]) > len(shown):
                lines.append(f"\n> 仅展示前 {len(shown)} 个，完整 {len(r['meshes'])} 个见 `docs/usd_inspection.json`。")
        lines.append("")

        # Asset references / textures
        lines.append(f"### 2.{results.index(r)+1}.4 贴图与外部资源引用（共 {r['asset_ref_count']} 条，缺失 {r['missing_asset_ref_count']} 条）")
        lines.append("")
        if r["asset_refs"]:
            lines.append("| 节点 | 属性 | 原始路径 | 解析结果 | 存在 |")
            lines.append("| --- | --- | --- | --- | :---: |")
            for ref in r["asset_refs"]:
                status = "✅" if ref["exists"] else "❌"
                lines.append(
                    f"| `{ref['prim']}` | `{ref['attr']}` | `{ref['raw_path']}` | `{ref['resolved_path']}` | {status} |"
                )
        else:
            lines.append("无外部贴图/资源引用。")
        lines.append("")

        # Hierarchy preview
        lines.append(f"### 2.{results.index(r)+1}.5 层级树预览（展示 {len(r['hierarchy_preview'])}/{r['hierarchy_total_lines']} 行）")
        lines.append("```text")
        lines.extend(r["hierarchy_preview"])
        lines.append("```")
        lines.append("")

    return "\n".join(lines)


def main() -> None:
    results = []
    for asset_id, rel_path in ASSETS:
        print(f"[inspect] {rel_path} ...")
        info = inspect_asset(asset_id, rel_path)
        results.append(info)
        print(
            f"  upAxis={info['stage_meta']['upAxis']} mpu={info['stage_meta']['metersPerUnit']} "
            f"prims={info['prim_count']} meshes={info['mesh_count']} verts={info['total_vertices']} "
            f"faces={info['total_faces']} joints={info['physics_joint_count']} "
            f"refs={info['asset_ref_count']} missing={info['missing_asset_ref_count']}"
        )

    json_out = ROOT / "docs" / "usd_inspection.json"
    md_out = ROOT / "docs" / "USD_INSPECTION_REPORT.md"
    json_out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    md_out.write_text(render_markdown(results), encoding="utf-8")
    print(f"[done] Wrote {json_out} and {md_out}")


if __name__ == "__main__":
    main()
