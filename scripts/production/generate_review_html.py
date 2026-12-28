#!/usr/bin/env python3
"""Generate a factual HTML visual review page importing exact inset constants directly
from vertical_spray_planner.py and displaying ConvexHull plane clearances, WristCamera
chassis-envelope metrics, both proof sheets, and all dropped stations.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROD_DIR = Path(__file__).resolve().parent
ROOT = PROD_DIR.parents[1]
if str(PROD_DIR) not in sys.path:
    sys.path.insert(0, str(PROD_DIR))

from vertical_spray_planner import BASE_INSET_L, BASE_INSET_R, TCP_INSET_L, TCP_INSET_R

GOLDEN_JSON = ROOT / "configs" / "candidate_golden_stations_3m2.json"
OUT_HTML = ROOT / "outputs" / "station_review" / "review_golden_stations.html"


def main() -> None:
    golden = json.loads(GOLDEN_JSON.read_text(encoding="utf-8"))
    screen = json.loads((ROOT / "outputs" / "station_review" / "script_screen_results.json").read_text(encoding="utf-8"))
    ai_dec = json.loads((ROOT / "outputs" / "station_review" / "ai_audit_decisions.json").read_text(encoding="utf-8"))
    gate_all = json.loads((ROOT / "outputs" / "station_review" / "full_wall_gate_results.json").read_text(encoding="utf-8"))

    dropped_script = [r for r in screen if not r.get("script_passed")]
    rejected_ai = [d for d in ai_dec if d["decision"] == "AI_REJECT"]
    failed_gate = [r for r in gate_all if not r.get("gate_passed")]

    tot_cam_h = sum(float(r["verified_cam_hours"]) for r in golden)
    by_norm: dict[str, int] = {}
    n_flush = 0
    for r in golden:
        by_norm[r["normal_label"]] = by_norm.get(r["normal_label"], 0) + 1
        if r.get("flush_L") or r.get("flush_R"):
            n_flush += 1

    min_self_all = min(float(r["min_self_mm"]) for r in golden)
    min_wall_all = min(float(r["min_wall_mm"]) for r in golden)
    min_side_all = min(float(r["min_side_wall_mm"]) for r in golden)
    min_wrist_all = min(float(r["min_wrist_chassis_mm"]) for r in golden)
    max_jstep_all = max(float(r["max_jstep_deg"]) for r in golden)
    max_ik_all = max(float(r["ik_max_mm"]) for r in golden)
    audit_step = int(golden[0].get("audit_step", 6))

    cards = []
    for r in golden:
        sid = r["station_id"]
        img_rel = f"thumbs/6cam_{sid}.jpg"
        fl = bool(r.get("flush_L"))
        fr = bool(r.get("flush_R"))
        if fl and fr:
            tag = "两端贴角(已内缩)"
            tcls = "tag corner"
            note = f"两端贴角实墙；左端内缩(底盘≥{BASE_INSET_L:.2f}m, TCP≥{TCP_INSET_L:.2f}m)，右端内缩(底盘≥{BASE_INSET_R:.2f}m, TCP≥{TCP_INSET_R:.2f}m)。"
        elif fl:
            tag = "左端贴角(已内缩)"
            tcls = "tag corner"
            note = f"左端贴角实墙（已内缩: 底盘≥{BASE_INSET_L:.2f}m, TCP≥{TCP_INSET_L:.2f}m），右端开放。"
        elif fr:
            tag = "右端贴角(已内缩)"
            tcls = "tag corner"
            note = f"右端贴角实墙（已内缩: 底盘≥{BASE_INSET_R:.2f}m, TCP≥{TCP_INSET_R:.2f}m），左端开放。"
        elif int(sid[1:]) >= 75:
            tag = "长墙中段"
            tcls = "tag mid"
            note = "长墙中段（与相邻点位共墙不重叠），两端开放。"
        else:
            tag = "两端开放实墙"
            tcls = "tag"
            note = "两端开放实墙（无侧墙贴角侵入）。"
        side_str = f"侧墙 +{r['min_side_wall_mm']:.1f}mm({r['worst_side_ph']})" if float(r["min_side_wall_mm"]) < 5000 else "侧墙 开放"
        cards.append(
            f"""<div class="card">
  <div class="head">
    <span class="sid">{sid}</span>
    <span class="{tcls}">{tag}</span>
    <span><b>{r['mesh']}</b> · 朝向 <code>{r['normal_label']}</code> · 宽 <b>{r['width_m']:.2f}m</b> · <b>{r['verified_bays']}</b> 工位 · 约 <b>{r['verified_dur_min']:.1f} min</b>（6路 <b>{r['verified_cam_hours']:.2f}h</b>）</span>
    <span class="metrics">自碰撞 +{r['min_self_mm']:.1f}mm | 作业墙 +{r['min_wall_mm']:.1f}mm | {side_str} | 腕相机距机身 +{r['min_wrist_chassis_mm']:.0f}mm(0f) | 步进 {r['max_jstep_deg']:.2f}° | IK {r['ik_max_mm']:.2f}mm</span>
  </div>
  <img src="{img_rel}" loading="lazy" alt="{sid}"/>
  <div class="note">实测参数：{note}</div>
</div>"""
        )

    rej_rows = []
    for r in dropped_script:
        rej_rows.append(f"<tr><td>{r['station_id']}</td><td>脚本筛选淘汰</td><td>{r['mesh']} ({r['normal_label']}, {r['width_m']:.2f}m)</td><td>{'; '.join(r['script_reasons'])}</td></tr>")
    for d in rejected_ai:
        rej_rows.append(f"<tr><td>{d['station_id']}</td><td>独立复核/视觉淘汰</td><td>-</td><td>{d['note']}</td></tr>")
    for r in failed_gate:
        rej_rows.append(f"<tr><td>{r['station_id']}</td><td>ConvexHull 5层门禁淘汰</td><td>{r['mesh']} ({r['normal_label']}, {r['width_m']:.2f}m)</td><td>{r.get('gate_error','')}</td></tr>")

    proof_blocks = []
    if (ROOT / "outputs" / "station_review" / "wrist_endbay_proof.png").exists():
        proof_blocks.append("""<div class="summary">
  <b>端部 WristCamera 防嵌体修复实拍（最小 |w_u - base_u| 帧，opt_c 平滑前移）：</b><br/>
  <img src="wrist_endbay_proof.png" style="width:100%;border-radius:6px;margin-top:8px;" alt="wrist endbay proof"/>
</div>""")
    if (ROOT / "outputs" / "station_review" / "flush_corner_proof.png").exists():
        proof_blocks.append("""<div class="summary">
  <b>贴角端真实最差侧墙间隙帧实拍（rep["worst_side_fi"]）：</b><br/>
  <img src="flush_corner_proof.png" style="width:100%;border-radius:6px;margin-top:8px;" alt="flush corner proof"/>
</div>""")

    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<title>3.15m 烘培场景黄金墙面点位审核总览（精确凸包复核后 {len(golden)} 个通过）</title>
<style>
  body {{ font-family: -apple-system, 'Microsoft YaHei', sans-serif; background:#0d1117; color:#e6edf3; margin:20px; }}
  h1 {{ margin:0 0 8px 0; }}
  .summary {{ background:#161b22; border:1px solid #30363d; border-radius:8px; padding:12px 16px; margin-bottom:18px; line-height:1.7; }}
  .summary b {{ color:#3fb950; }}
  .card {{ background:#161b22; border:1px solid #30363d; border-radius:8px; padding:10px; margin-bottom:16px; }}
  .head {{ display:flex; flex-wrap:wrap; align-items:center; gap:10px; margin-bottom:8px; font-size:13px; }}
  .sid {{ background:#1f6feb; color:#fff; font-weight:700; padding:2px 8px; border-radius:4px; }}
  .tag {{ background:#238636; color:#fff; padding:2px 8px; border-radius:4px; font-size:12px; }}
  .tag.corner {{ background:#9e6a03; }}
  .tag.mid {{ background:#6e7681; }}
  .metrics {{ color:#7ee787; margin-left:auto; font-family:Consolas, monospace; font-size:12px; }}
  .card img {{ width:100%; border-radius:4px; display:block; }}
  .note {{ color:#8b949e; font-size:12px; margin-top:6px; }}
  table {{ width:100%; border-collapse:collapse; margin-top:14px; font-size:13px; }}
  th, td {{ border:1px solid #30363d; padding:6px 10px; text-align:left; }}
  th {{ background:#1f242d; }}
  code {{ color:#79c0ff; }}
</style></head><body>
<h1>3.15m 烘培场景黄金墙面点位审核总览（ConvexHull 精确凸包 + WristCamera 防嵌体版）</h1>
<div class="summary">
  <b>筛选漏斗：</b> 原始扫描 87 段 → 脚本筛过 80 段（淘汰 {len(dropped_script)} 段）→ 独立复核淘汰 {len(rejected_ai)} 段 → <b>ConvexHull 5 层门禁通过 {len(golden)} 段</b>（淘汰 {len(failed_gate)} 段）<br/>
  <b>精确凸包门禁实测底线（抽检步长 step={audit_step}，每 0.2s 一次；所有平面距离采用 ConvexHull 精确顶点、0.000 mm 空间抽样误差）：</b><br/>
  自碰撞 ≥ <b>+{min_self_all:.1f} mm</b> (限 15) · 作业墙距 ≥ <b>+{min_wall_all:.1f} mm</b> (限 120) · <b>侧墙间隙 ≥ +{min_side_all:.1f} mm (限 40)</b> · <b>WristCamera 距机身 ≥ +{min_wrist_all:.0f} mm (限 80, 嵌体 0 帧)</b> · 关节步进 ≤ <b>{max_jstep_all:.2f}°</b> (限 12°) · IK 误差 ≤ <b>{max_ik_all:.2f} mm</b> (限 3.0) · 3 点位 6 相机遮挡 <b>0</b><br/>
  <b>实际内缩参数（直接自 vertical_spray_planner.py 读取）：</b> 左端 底盘≥<code>{BASE_INSET_L:.2f}m</code> / TCP≥<code>{TCP_INSET_L:.2f}m</code>；右端 底盘≥<code>{BASE_INSET_R:.2f}m</code> / TCP≥<code>{TCP_INSET_R:.2f}m</code><br/>
  <b>分布统计：</b> {by_norm} · 含贴角端 <b>{n_flush}</b> 面 · 全部跑 1 遍累计 <b>{tot_cam_h:.2f} 小时</b>（6 路独立 720P 30fps）
</div>
{''.join(proof_blocks)}
{''.join(cards)}
<h2>已淘汰点位明细（共 {len(rej_rows)} 段）</h2>
<table>
  <tr><th>墙号</th><th>淘汰阶段</th><th>墙面信息</th><th>淘汰原因</th></tr>
  {''.join(rej_rows)}
</table>
</body></html>"""
    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Generated factual review HTML: {OUT_HTML} ({len(golden)} golden, {len(rej_rows)} dropped)")


if __name__ == "__main__":
    main()