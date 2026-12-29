#!/usr/bin/env python3
"""Zero-dependency LAN Web Monitor Dashboard for the Wall Delivery Cluster.

Features:
  - Live zero-flicker 5s `fetch('/api/status')` updates (no whole-page reload!)
  - Overall progress bar + per-PC progress bars + copy-ready v3 pack counts
  - Latest error alert column per PC
  - Clickable QC thumbnail gallery with fullscreen lightbox modal
  - Light / Dark theme toggle (saved in localStorage)
  - Background static snapshot export (`--snapshot-html cluster_dashboard.html`) every 5s
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import html as html_lib
import json
import os
import signal
import socket
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

_LOCK = threading.Lock()
_NODES: dict[str, dict] = {}
_STORAGE: dict = {}
_STORAGE_FILE: Path | None = None
_GOAL_HOURS = 2000.0
_STATE_FILE: Path | None = None
_SNAPSHOT_FILE: Path | None = None
_METRICS_FILE: Path | None = None
_METRICS: dict = {"cluster": [], "nodes": {}}
_METRICS_RETENTION_S = 48 * 3600
_METRICS_SAMPLE_S = 30.0
_LAST_METRIC_TS = 0.0
_CONTROL_FILE: Path | None = None
_UPDATES_DIR: Path | None = None
_MAX_UPDATE_BYTES = 50 * 1024 * 1024
_ALLOWED_UPDATE_PREFIXES = ("scripts/", "configs/", "assets/")
_ALLOWED_UPDATE_EXACT = {"VERSION.json"}
_FORBIDDEN_UPDATE_PREFIXES = ("output_data/", "outputs/", "runtime/", "_updates/", "collected_packs/")
_FORBIDDEN_UPDATE_EXACT = {"machine_config.json"}


def _default_control() -> dict:
    return {
        "revision": 0,
        "global": {
            "run_mode": "produce_and_upload",
            "robot_choice": "keep",
            "workers": "auto",
            "upload_target_mode": "local",
            "upload_target": "",
            "upload_user": "kelan",
            "upload_pass": "kelan@123",
            "delete_after_upload": None,
            "apply_mode": "graceful",
            "desired_version": "",
            "update_apply_mode": "graceful",
            "purge_uploaded_nonce": "",
        },
        "nodes": {},
    }


_CONTROL: dict = _default_control()
_AUTH_USER = ""
_AUTH_PASS = ""
_MAX_HEARTBEAT_BYTES = 5 * 1024 * 1024
_SERVER_START_TS = time.time()


def _is_safe_update_member(member_name: str) -> bool:
    if not member_name or "\\" in member_name:
        return False
    norm = member_name.replace("\\", "/")
    if norm.startswith("/") or norm.endswith("/") or ":" in norm:
        return False
    parts = norm.split("/")
    if any(p in ("", ".", "..") for p in parts):
        return False
    if norm in _FORBIDDEN_UPDATE_EXACT or any(norm.startswith(fp) for fp in _FORBIDDEN_UPDATE_PREFIXES):
        return False
    if norm in _ALLOWED_UPDATE_EXACT:
        return True
    return any(norm.startswith(ap) for ap in _ALLOWED_UPDATE_PREFIXES)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _validate_update_zip(zip_path: Path) -> tuple[bool, str, str]:
    """Verify ZIP integrity + strict whitelist paths. Returns (ok, err_or_ver, zip_version)."""
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                return False, f"ZIP CRC 损坏: {bad}", ""
            count = 0
            zip_ver = ""
            for info in zf.infolist():
                if info.is_dir():
                    continue
                if not _is_safe_update_member(info.filename):
                    return False, f"包含禁止路径: {info.filename}", ""
                count += 1
                if info.filename.replace("\\", "/") == "VERSION.json":
                    try:
                        vobj = json.loads(zf.read(info).decode("utf-8"))
                        zip_ver = str(vobj.get("version") or "").strip()
                    except Exception:
                        pass
            if count == 0:
                return False, "更新包为空", ""
            return True, str(count), zip_ver
    except Exception as exc:
        return False, f"无效 ZIP 文件: {exc}", ""


def _read_update_manifest() -> dict | None:
    if _UPDATES_DIR is None:
        return None
    mf = _UPDATES_DIR / "manifest.json"
    bf = _UPDATES_DIR / "bundle.zip"
    if not mf.is_file() or not bf.is_file():
        return None
    try:
        obj = json.loads(mf.read_text(encoding="utf-8"))
        if isinstance(obj, dict) and obj.get("version") and obj.get("sha256"):
            return obj
    except Exception:
        pass
    return None


def _save_control_unlocked() -> None:
    if _CONTROL_FILE is None:
        return
    try:
        _CONTROL_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = _CONTROL_FILE.with_name(_CONTROL_FILE.name + ".tmp")
        tmp.write_text(json.dumps(_CONTROL, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, _CONTROL_FILE)
    except Exception:
        pass


def _sanitize_control_patch(patch: dict, allow_none: bool = False) -> dict:
    out: dict = {}
    if "run_mode" in patch:
        v = patch["run_mode"]
        if v is None and allow_none:
            out["run_mode"] = None
        elif str(v) in ("produce_and_upload", "upload_only", "paused"):
            out["run_mode"] = str(v)
    if "robot_choice" in patch:
        v = patch["robot_choice"]
        if v is None and allow_none:
            out["robot_choice"] = None
        elif str(v).strip().lower() in ("keep", "spray", "sander", "putty"):
            out["robot_choice"] = str(v).strip().lower()
    if "workers" in patch:
        v = patch["workers"]
        if v is None and allow_none:
            out["workers"] = None
        elif str(v).strip().lower() in ("auto", ""):
            out["workers"] = "auto"
        else:
            try:
                out["workers"] = str(max(1, min(16, int(v))))
            except Exception:
                pass
    if "upload_target_mode" in patch:
        v = patch["upload_target_mode"]
        if v is None and allow_none:
            out["upload_target_mode"] = None
        elif str(v) in ("local", "custom", "disabled"):
            out["upload_target_mode"] = str(v)
    if "upload_target" in patch:
        v = patch["upload_target"]
        out["upload_target"] = None if (v is None and allow_none) else str(v or "").strip()
    if "upload_user" in patch:
        v = patch["upload_user"]
        out["upload_user"] = None if (v is None and allow_none) else str(v or "").strip()
    if "upload_pass" in patch:
        v = patch["upload_pass"]
        out["upload_pass"] = None if (v is None and allow_none) else str(v or "")
    if "delete_after_upload" in patch:
        v = patch["delete_after_upload"]
        if v is None or v == "":
            out["delete_after_upload"] = None
        elif isinstance(v, bool):
            out["delete_after_upload"] = v
        elif str(v).lower() in ("true", "1"):
            out["delete_after_upload"] = True
        elif str(v).lower() in ("false", "0"):
            out["delete_after_upload"] = False
    if "apply_mode" in patch:
        v = patch["apply_mode"]
        if v is None and allow_none:
            out["apply_mode"] = None
        elif str(v) in ("graceful", "immediate"):
            out["apply_mode"] = str(v)
    if "desired_version" in patch:
        v = patch["desired_version"]
        out["desired_version"] = None if (v is None and allow_none) else str(v or "").strip()
    if "update_apply_mode" in patch:
        v = patch["update_apply_mode"]
        if v is None and allow_none:
            out["update_apply_mode"] = None
        elif str(v) in ("graceful", "immediate"):
            out["update_apply_mode"] = str(v)
    return out


def _effective_control_for_node(pc_id: str) -> dict:
    with _LOCK:
        g_cfg = _CONTROL.get("global") or _default_control()["global"]
        eff = dict(g_cfg)
        ov = (_CONTROL.get("nodes") or {}).get(pc_id) or {}
        for k, v in ov.items():
            if v is not None:
                eff[k] = v
        nonces: list[str] = []
        for cand in (g_cfg.get("purge_uploaded_nonce"), ov.get("purge_uploaded_nonce")):
            cs = str(cand or "").strip()
            if cs and cs not in nonces:
                nonces.append(cs)
        eff["purge_uploaded_nonces"] = nonces
        eff["revision"] = int(_CONTROL.get("revision", 0))
        eff["has_override"] = bool(any(v is not None for v in ov.values()))
    manifest = _read_update_manifest()
    if manifest:
        eff["update_manifest"] = manifest
    return eff


def _node_cam_mult(n: dict) -> int:
    try:
        nc = int(n.get("num_cameras") or 0)
        if nc >= 1:
            return nc
    except Exception:
        pass
    return 3 if n.get("hours_mode") == "sim_1x" else 6


def _norm_node_1x(n: dict) -> tuple[float, float]:
    is_1x = (n.get("hours_mode") == "sim_1x")
    hrs = float(n.get("camera_hours", 0.0))
    spd = float(n.get("vid_min_per_hr", 0.0))
    return (hrs, spd) if is_1x else (hrs / 6.0, spd / 6.0)


def _node_vram_pct(n: dict) -> float | None:
    vu = n.get("vram_used_mb")
    vt = n.get("vram_total_mb")
    if vu is None or not vt:
        return None
    try:
        return round(max(0.0, min(100.0, 100.0 * float(vu) / float(vt))), 1)
    except Exception:
        return None


def _has_storage() -> bool:
    return bool(_STORAGE) and ("total_hours_1x" in _STORAGE)


def _record_metrics_point(force: bool = False) -> None:
    global _LAST_METRIC_TS
    now = time.time()
    cutoff = now - _METRICS_RETENTION_S
    with _LOCK:
        if not force and (now - _LAST_METRIC_TS) < _METRICS_SAMPLE_S:
            return
        if not _NODES and not _has_storage():
            return
        _LAST_METRIC_TS = now
        tot_hrs = 0.0
        tot_hrs_cam = 0.0
        tot_spd_min = 0.0
        tot_spd_min_cam = 0.0
        tot_packs = 0
        online_cnt = 0
        nodes_map: dict = _METRICS.setdefault("nodes", {})
        for pc_id, n in _NODES.items():
            hrs, spd_min = _norm_node_1x(n)
            mult = _node_cam_mult(n)
            age = max(0.0, now - float(n.get("ts", 0)))
            tot_hrs += hrs
            tot_hrs_cam += hrs * mult
            tot_packs += int(n.get("ready_packs", n.get("done_episodes", 0)))
            if age < 45:
                online_cnt += 1
                tot_spd_min += spd_min
                tot_spd_min_cam += spd_min * mult
            if age < 180:
                arr = nodes_map.setdefault(pc_id, [])
                arr.append({
                    "ts": round(now, 1),
                    "hrs": round(hrs, 4),
                    "spd_min": round(spd_min, 1),
                    "mult": mult,
                    "cpu": n.get("cpu_pct"),
                    "gpu": n.get("gpu_util_pct"),
                    "vram_pct": _node_vram_pct(n),
                    "ram_pct": n.get("ram_pct"),
                    "temp": n.get("gpu_temp_c"),
                })
        if _has_storage():
            tot_hrs = float(_STORAGE.get("total_hours_1x", tot_hrs))
            tot_hrs_cam = float(_STORAGE.get("total_hours_cam", tot_hrs_cam))
            tot_packs = int(_STORAGE.get("total_packs", tot_packs))
        cluster_arr: list = _METRICS.setdefault("cluster", [])
        cluster_arr.append({
            "ts": round(now, 1),
            "hrs": round(tot_hrs, 4),
            "hrs_cam": round(tot_hrs_cam, 4),
            "spd_hh": round(tot_spd_min / 60.0, 2),
            "spd_hh_cam": round(tot_spd_min_cam / 60.0, 2),
            "online": online_cnt,
            "packs": tot_packs,
        })
        # Prune older than 48h
        _METRICS["cluster"] = [p for p in cluster_arr if float(p.get("ts", 0)) >= cutoff]
        for pc_id in list(nodes_map.keys()):
            kept = [p for p in nodes_map[pc_id] if float(p.get("ts", 0)) >= cutoff]
            if kept:
                nodes_map[pc_id] = kept
            else:
                del nodes_map[pc_id]
        if _METRICS_FILE is not None:
            try:
                _METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)
                tmp = _METRICS_FILE.with_name(_METRICS_FILE.name + ".tmp")
                tmp.write_text(json.dumps(_METRICS, separators=(",", ":")), encoding="utf-8")
                os.replace(tmp, _METRICS_FILE)
            except Exception:
                pass


def _build_metrics_payload(hours: float = 24.0, pc_filter: str = "") -> dict:
    h = max(0.25, min(48.0, float(hours)))
    now = time.time()
    cutoff = now - h * 3600.0
    with _LOCK:
        cluster_pts = [p for p in _METRICS.get("cluster", []) if float(p.get("ts", 0)) >= cutoff]
        nodes_series = {}
        for k, arr in _METRICS.get("nodes", {}).items():
            if pc_filter and k != pc_filter:
                continue
            pts = [p for p in arr if float(p.get("ts", 0)) >= cutoff]
            if pts:
                nodes_series[k] = pts
        current_nodes = {}
        for k, n in sorted(_NODES.items(), key=lambda x: x[0]):
            hrs_1x, spd_1x = _norm_node_1x(n)
            age = max(0.0, now - float(n.get("ts", 0)))
            _, rlabel, rcls = _robot_meta(n)
            lite = {kk: vv for kk, vv in n.items() if kk != "preview_b64"}
            lite["hrs_1x"] = round(hrs_1x, 4)
            lite["spd_min_1x"] = round(spd_1x, 1)
            lite["cam_mult"] = _node_cam_mult(n)
            lite["vram_pct"] = _node_vram_pct(n)
            lite["online"] = age < 45
            lite["delayed"] = 45 <= age < 180
            lite["age_s"] = round(age, 1)
            lite["robot_label"] = rlabel
            lite["robot_cls"] = rcls
            current_nodes[k] = lite
    return {
        "server_ts": now,
        "goal_hours": _GOAL_HOURS,
        "hours": h,
        "cluster": cluster_pts,
        "nodes": nodes_series,
        "current_nodes": current_nodes,
        "storage": dict(_STORAGE) if _has_storage() else None,
    }


def _perf_cell_html(n: dict) -> str:
    cpu_p = n.get("cpu_pct")
    ram_p = n.get("ram_pct")
    gpu_p = n.get("gpu_util_pct")
    vu = n.get("vram_used_mb")
    vt = n.get("vram_total_mb")
    temp = n.get("gpu_temp_c")
    lines = []
    p1 = []
    if cpu_p is not None:
        p1.append(f"CPU <b>{float(cpu_p):.0f}%</b>")
    if ram_p is not None:
        p1.append(f"内存 {float(ram_p):.0f}%")
    if p1:
        lines.append(" · ".join(p1))
    p2 = []
    if gpu_p is not None:
        p2.append(f"GPU <b>{int(gpu_p)}%</b>")
    if vu is not None and vt:
        p2.append(f"显存 {float(vu)/1024:.1f}/{float(vt)/1024:.0f}G")
    if temp is not None:
        tcls = ' style="color:#f85149;font-weight:600"' if int(temp) >= 82 else (' style="color:#f2cc60"' if int(temp) >= 75 else "")
        p2.append(f"<span{tcls}>{int(temp)}°C</span>")
    if p2:
        lines.append(" · ".join(p2))
    if not lines:
        return '<span class="muted">-</span>'
    return "".join(f'<div class="perfline">{ln}</div>' for ln in lines)


def _fmt_duration(sec: float) -> str:
    s = max(0, int(sec))
    if s < 60:
        return f"{s}s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m}m {s}s"
    h, m = divmod(m, 60)
    if h < 24:
        return f"{h}h {m}m"
    d, h = divmod(h, 24)
    return f"{d}d {h}h {m}m"


def _lan_ips() -> list[str]:
    ips: set[str] = set()
    outbound_ip = ""
    for probe in ("223.5.5.5", "114.114.114.114"):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.settimeout(0.5)
            try:
                s.connect((probe, 80))
                cand = str(s.getsockname()[0])
                if cand and not cand.startswith(("127.", "169.254.", "0.")):
                    outbound_ip = cand
                    ips.add(cand)
                    break
            finally:
                s.close()
        except Exception:
            continue
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = str(info[4][0])
            if ip and not ip.startswith(("127.", "169.254.", "0.")):
                ips.add(ip)
    except Exception:
        pass
    if not ips:
        return ["127.0.0.1"]
    return sorted(ips, key=lambda x: (0 if (outbound_ip and x == outbound_ip) else 1, x))


def _build_snapshot_payload() -> dict:
    with _LOCK:
        nodes = {k: dict(v) for k, v in sorted(_NODES.items(), key=lambda x: x[0])}
        st_copy = dict(_STORAGE) if _has_storage() else None
        ctrl_copy = json.loads(json.dumps(_CONTROL))
    cluster_start_ts = min(
        (float(n.get("first_seen_ts") or _SERVER_START_TS) for n in nodes.values()),
        default=_SERVER_START_TS,
    )
    return {
        "goal_hours": _GOAL_HOURS,
        "server_ts": time.time(),
        "cluster_start_ts": cluster_start_ts,
        "nodes": nodes,
        "storage": st_copy,
        "control": ctrl_copy,
        "update_manifest": _read_update_manifest(),
    }


def _robot_meta(n: dict) -> tuple[str, str, str]:
    rname = str(n.get("robot_name") or "").strip()
    rtype = str(n.get("robot_type") or "").strip()
    rid = str(n.get("robot_id") or "").strip()
    blob = f"{rname} {rtype} {rid}".lower()
    if any(k in blob for k in ("putty", "腻子", "combo")):
        return "putty_spray", (rname or "喷涂+刮腻子一体机"), "r-putty"
    if any(k in blob for k in ("sand", "grind", "polish", "打磨")):
        return "sanding", (rname or "打磨机器人"), "r-sand"
    if any(k in blob for k in ("spray", "paint", "喷涂")):
        return "spray", (rname or "喷涂机器人"), "r-spray"
    return "other", (rname or rtype or "未知机型"), "r-other"


def _hw_meta_subline_html(n: dict) -> str:
    parts = []
    os_name = str(n.get("os_name") or "").strip()
    gpu_vendor = str(n.get("gpu_vendor") or "").strip()
    gl_backend = str(n.get("gl_backend") or "").strip()
    enc_summary = str(n.get("encoder_summary") or "").strip()
    if os_name:
        parts.append(f'<span class="tag hwos">{html_lib.escape(os_name)}</span>')
    if gpu_vendor:
        parts.append(f'<span class="tag hwvend">{html_lib.escape(gpu_vendor.upper())}</span>')
    if gl_backend:
        parts.append(f'<span class="tag hwgl">GL:{html_lib.escape(gl_backend)}</span>')
    if enc_summary:
        parts.append(f'<span class="tag hwenc">{html_lib.escape(enc_summary)}</span>')
    if not parts:
        return ""
    return f'<div class="subline">{" ".join(parts)}</div>'


def _ip_subline_html(n: dict) -> str:
    lan_ip = str(n.get("lan_ip") or "").strip()
    remote_ip = str(n.get("remote_ip") or "").strip()
    label = str(n.get("pc_label") or "").strip()
    parts = []
    if label:
        parts.append(f'<span class="tag lbltag">{html_lib.escape(label)}</span>')
    if lan_ip.startswith("172.17."):
        tip = f' title="外网IP: {html_lib.escape(remote_ip)}"' if remote_ip and remote_ip != lan_ip else ""
        parts.append(f'<span class="tag corp">公司</span><span class="ip"{tip}>{html_lib.escape(lan_ip)}</span>')
    elif lan_ip:
        ext = f' <span class="muted">· 外网 {html_lib.escape(remote_ip)}</span>' if remote_ip and remote_ip != lan_ip else ""
        parts.append(f'<span class="tag home">家里/其他</span><span class="ip">{html_lib.escape(lan_ip)}</span>{ext}')
    elif remote_ip:
        parts.append(f'<span class="tag ext">外网</span><span class="ip">{html_lib.escape(remote_ip)}</span>')
    if not parts:
        return ""
    return f'<div class="subline">{" ".join(parts)}</div>'


def _render_dashboard_html(live_mode: bool = True) -> bytes:
    payload = _build_snapshot_payload()
    now = payload["server_ts"]
    cluster_start_ts = float(payload.get("cluster_start_ts") or _SERVER_START_TS)
    nodes_list = list(payload["nodes"].values())
    tot_hrs = 0.0
    tot_eps = 0
    tot_fail = 0
    tot_ready = 0
    online_nodes = []
    tot_spd_h_h = 0.0
    r_buckets = {
        "spray": {"label": "喷涂机器人", "cls": "r-spray", "total": 0, "online": 0, "hours": 0.0, "packs": 0},
        "sanding": {"label": "打磨机器人", "cls": "r-sand", "total": 0, "online": 0, "hours": 0.0, "packs": 0},
        "putty_spray": {"label": "喷涂+刮腻子一体机", "cls": "r-putty", "total": 0, "online": 0, "hours": 0.0, "packs": 0},
    }
    for n in nodes_list:
        is_1x = (n.get("hours_mode") == "sim_1x")
        nhrs_norm = float(n.get("camera_hours", 0.0)) if is_1x else float(n.get("camera_hours", 0.0)) / 6.0
        nspd_norm = float(n.get("vid_min_per_hr", 0.0)) if is_1x else float(n.get("vid_min_per_hr", 0.0)) / 6.0
        nready = int(n.get("ready_packs", n.get("done_episodes", 0)))
        is_on = (now - float(n.get("ts", 0))) < 45
        tot_hrs += nhrs_norm
        tot_eps += int(n.get("done_episodes", 0))
        tot_fail += int(n.get("failed_episodes", 0))
        tot_ready += nready
        if is_on:
            online_nodes.append(n)
            tot_spd_h_h += nspd_norm / 60.0
        rkey, rlabel, rcls = _robot_meta(n)
        bk = r_buckets.setdefault(rkey, {"label": rlabel, "cls": rcls, "total": 0, "online": 0, "hours": 0.0, "packs": 0})
        bk["total"] += 1
        bk["online"] += 1 if is_on else 0
        bk["hours"] += nhrs_norm
        bk["packs"] += nready
    storage = payload.get("storage")
    storage_banner_html = ""
    if storage:
        tot_hrs = float(storage.get("total_hours_1x", tot_hrs))
        tot_ready = int(storage.get("total_packs", tot_ready))
        s_rb = storage.get("by_robot") or {}
        for rk in ("spray", "sanding", "putty_spray"):
            if rk in s_rb:
                r_buckets[rk]["hours"] = float(s_rb[rk].get("hours_1x", 0.0))
                r_buckets[rk]["packs"] = int(s_rb[rk].get("packs", 0))
        st_age = max(0, int(now - float(storage.get("server_rx_ts") or storage.get("scanned_ts") or now)))
        st_ok = bool(storage.get("disk_online", True)) and st_age < 120
        st_cls = "ok" if st_ok else "warn"
        st_txt = f"💾 硬盘实盘校准 · {html_lib.escape(str(storage.get('root_dir', '')))} · 剩余 {float(storage.get('free_disk_gb', 0)):.0f} GB · {st_age}s前同步"
        if not storage.get("disk_online", True):
            st_txt = f"⚠ 硬盘离线（保留上次有效统计） · {html_lib.escape(str(storage.get('disk_error') or ''))}"
        storage_banner_html = f'<span class="badge {st_cls}">{st_txt}</span>'
    pct = min(100.0, 100.0 * tot_hrs / max(_GOAL_HOURS, 1.0))
    eta_str = f"{((_GOAL_HOURS - tot_hrs) / tot_spd_h_h):.1f} 小时" if tot_spd_h_h > 0.1 and tot_hrs < _GOAL_HOURS else ("已完成" if tot_hrs >= _GOAL_HOURS else "-")

    robot_bar_html = "".join(
        f'<div class="rpill"><span class="badge {b["cls"]}">{html_lib.escape(b["label"])}</span>'
        f'<span><b>{b["online"]}</b>/{b["total"]} 台在线</span>'
        f'<span class="muted">·</span><span><b>{b["hours"]:.2f} h</b></span>'
        f'<span class="muted">·</span><span><b>{b["packs"]}</b> 包</span></div>'
        for b in r_buckets.values()
    )

    rows_html = []
    thumbs_html = []
    cnt_online_tab = 0
    cnt_offline_tab = 0
    latest_ver_ss = str((payload.get("update_manifest") or {}).get("version") or "").strip()
    for n in nodes_list:
        age = max(0.0, now - float(n.get("ts", 0)))
        is_offline = age >= 180
        if is_offline:
            cnt_offline_tab += 1
        else:
            cnt_online_tab += 1
        badge = '<span class="badge ok">在线</span>' if age < 45 else ('<span class="badge warn">延迟</span>' if age < 180 else '<span class="badge err">离线</span>')
        if is_offline:
            pid_js = html_lib.escape(json.dumps(str(n.get("pc_id", ""))), quote=True)
            badge_cell = f'{badge} <button class="rmbtn" onclick="removeNode({pid_js})">移除</button>'
        else:
            badge_cell = badge
        has_ctrl_ss = bool(n.get("code_version") or (n.get("control_revision") is not None))
        cur_ver_ss = str(n.get("code_version") or "").strip()
        need_upd_ss = bool(has_ctrl_ss and latest_ver_ss and cur_ver_ss and cur_ver_ss != latest_ver_ss)
        if has_ctrl_ss:
            pid_ctrl_js = html_lib.escape(json.dumps(str(n.get("pc_id", ""))), quote=True)
            if need_upd_ss:
                upd_tip_ss = html_lib.escape(f"当前 v{cur_ver_ss} → 最新 v{latest_ver_ss}，可在总控一键更新")
                id_ver_badge_ss = f' <span class="tag needupd" title="{upd_tip_ss}">待更新</span>'
            else:
                id_ver_badge_ss = ""
            badge_cell = f'{badge_cell} <button class="ctrlbtn" onclick="openNodeCtrl({pid_ctrl_js})">控制</button>'
        else:
            id_ver_badge_ss = ' <span class="tag legacy" title="旧版工作端不支持远程热控与自动更新，待换用三合一包">旧版</span>'
            badge_cell = f'{badge_cell} <span class="tag legacy" title="旧版工作端不支持远程热控与自动更新，待换用三合一包">旧版</span>'
        is_1x = (n.get("hours_mode") == "sim_1x")
        nhrs = float(n.get("camera_hours", 0.0)) if is_1x else float(n.get("camera_hours", 0.0)) / 6.0
        nspd = float(n.get("vid_min_per_hr", 0.0)) if is_1x else float(n.get("vid_min_per_hr", 0.0)) / 6.0
        cam_tag = f"{int(n.get('num_cameras', 3))}视角" if is_1x else "6视角·折1×"
        ntgt = max(1.0, float(n.get("target_hours", 250.0)))
        npct = min(100.0, 100.0 * nhrs / ntgt)
        ready = int(n.get("ready_packs", n.get("done_episodes", 0)))
        if n.get("upload_target"):
            up_cnt = int(n.get("uploaded_packs", 0))
            pend_cnt = int(n.get("pending_uploads", 0))
            up_st = str(n.get("upload_status") or "")
            up_note = str(n.get("upload_notice") or "")
            warn_badge = ""
            if up_st == "waiting_server":
                warn_badge = f'<div><span class="badge warn" title="{html_lib.escape(up_note)}">⚠ 上传服务未运行</span></div>'
            elif up_st == "warning":
                warn_badge = f'<div><span class="badge warn" title="{html_lib.escape(up_note)}">⚠ {html_lib.escape(str(n.get("upload_state") or "等待中"))}</span></div>'
            ready_cell = f'<b>{ready}</b> 包<div class="muted" style="font-size:11px">已传 {up_cnt} / 待传 {pend_cnt}</div>{warn_badge}'
        else:
            ready_cell = f'<b>{ready}</b> 包<div class="muted" style="font-size:11px">未配置上传</div>'
        up_st_err = str(n.get("upload_status") or "")
        err_raw = str(n.get("last_error", "") or (n.get("upload_error", "") if up_st_err == "error" else "") or "")
        err_cell = f'<span class="errtxt" title="{html_lib.escape(err_raw)}">{html_lib.escape(err_raw)}</span>' if err_raw else '<span class="muted">-</span>'
        pid = html_lib.escape(str(n.get("pc_id", "?")))
        start_ts = float(n.get("first_seen_ts") or n.get("started_ts") or n.get("ts") or now)
        uptime_str = _fmt_duration(now - start_ts)
        _, rlabel, rcls = _robot_meta(n)
        robot_cell = f'<span class="badge {rcls}">{html_lib.escape(rlabel)}</span>'
        cpu_name = str(n.get("cpu_name") or "").strip()
        cpu_thr = int(n.get("cpu_threads") or 0)
        cpu_line = f'<div class="subline muted">CPU: {html_lib.escape(cpu_name)}' + (f' ({cpu_thr}T)' if cpu_thr else '') + '</div>' if cpu_name else (f'<div class="subline muted">CPU: {cpu_thr}T</div>' if cpu_thr else '')
        hw_meta_line = _hw_meta_subline_html(n)
        ver_tag = f' <span class="tag hwos">v{html_lib.escape(str(n.get("code_version")))}</span>' if n.get("code_version") else ""
        hw_cell = f'<div>{html_lib.escape(str(n.get("gpu_name","-")))} ({int(n.get("workers",0))}w · {cam_tag}){ver_tag}</div>{cpu_line}{hw_meta_line}'
        ver_title_ss = f' title="版本 v{html_lib.escape(cur_ver_ss)}"' if cur_ver_ss else ""
        if not is_offline:
            rows_html.append(
                f"<tr>"
                f"<td class=\"idcol\"><b{ver_title_ss}>{pid}</b>{id_ver_badge_ss}{_ip_subline_html(n)}</td>"
                f"<td class=\"nowrap\">{badge_cell}</td>"
                f"<td class=\"nowrap\">{uptime_str}</td>"
                f"<td class=\"hwcol\">{hw_cell}</td>"
                f"<td class=\"perfcol\">{_perf_cell_html(n)}</td>"
                f"<td class=\"nowrap\">{robot_cell}</td>"
                f"<td class=\"nowrap\">{ready_cell}</td>"
                f"<td class=\"nowrap\">{int(n.get('done_episodes',0))} / <span class=\"{'errtxt' if n.get('failed_episodes',0) else ''}\">{int(n.get('failed_episodes',0))}</span></td>"
                f"<td class=\"pcell\"><div>{nhrs:.2f} / {ntgt:.0f} h ({npct:.1f}%)</div><div class=\"pbar\"><div style=\"width:{npct:.2f}%\"></div></div></td>"
                f"<td class=\"nowrap\">{nspd:.0f} min/h</td>"
                f"<td class=\"nowrap\">{float(n.get('free_disk_gb',0)):.0f} GB</td>"
                f"<td class=\"taskcol\">{html_lib.escape(str(n.get('current','-')))}</td>"
                f"<td class=\"errcol\">{err_cell}</td>"
                f"<td class=\"nowrap\">{age:.0f}s</td>"
                f"</tr>"
            )
            b64 = n.get("preview_b64")
            if b64:
                thumbs_html.append(
                    f"<div class=\"card\"><div class=\"ct\">{pid} 最新质检图（点击放大）</div>"
                    f"<img src=\"data:image/jpeg;base64,{b64}\" onclick=\"openLightbox(this.src, '{pid}')\"/></div>"
                )

    live_js = """
let _lastData = null;
let _activeTab = 'online';
let _multMode = '1x';
try { const st = localStorage.getItem('wd_tab'); if (st === 'online' || st === 'offline' || st === 'all') _activeTab = st; } catch (e) {}
try { const mm = localStorage.getItem('wd_mult_mode'); if (mm === '1x' || mm === 'cam') _multMode = mm; } catch (e) {}
function setTab(t) {
  _activeTab = t;
  try { localStorage.setItem('wd_tab', t); } catch (e) {}
  if (_lastData) renderAll(_lastData);
}
function toggleMult() {
  _multMode = (_multMode === 'cam') ? '1x' : 'cam';
  try { localStorage.setItem('wd_mult_mode', _multMode); } catch (e) {}
  if (_lastData) renderAll(_lastData);
}
function nodeCamMult(n) {
  const nc = Number(n.num_cameras || 0);
  if (nc >= 1 && isFinite(nc)) return Math.round(nc);
  return (n.hours_mode === 'sim_1x') ? 3 : 6;
}
async function removeNode(pcId) {
  if (!confirm(`确定从看板移除离线记录「${pcId}」吗？\\n（仅清除看板记录，不影响该电脑本地文件和已统计包）`)) return;
  try {
    const res = await fetch('/api/remove', {
      method: 'POST',
      credentials: 'same-origin',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({pc_id: pcId}),
    });
    if (res.ok) pollStatus();
  } catch (e) {}
}
async function pollStatus() {
  try {
    const res = await fetch('/api/status', {cache: 'no-store', credentials: 'same-origin'});
    if (!res.ok) return;
    const data = await res.json();
    _lastData = data;
    renderAll(data);
    document.getElementById('syncBadge').textContent = '实时连接正常 · ' + new Date().toLocaleTimeString();
    document.getElementById('syncBadge').className = 'badge ok';
  } catch (e) {
    document.getElementById('syncBadge').textContent = '连接重试中...';
    document.getElementById('syncBadge').className = 'badge warn';
  }
}
function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}
function fmtDur(sec) {
  let s = Math.max(0, Math.floor(sec || 0));
  if (s < 60) return s + 's';
  let m = Math.floor(s / 60); s = s % 60;
  if (m < 60) return m + 'm ' + s + 's';
  let h = Math.floor(m / 60); m = m % 60;
  if (h < 24) return h + 'h ' + m + 'm';
  let d = Math.floor(h / 24); h = h % 24;
  return d + 'd ' + h + 'h ' + m + 'm';
}
function robotMeta(n) {
  const rname = String(n.robot_name || '').trim();
  const rtype = String(n.robot_type || '').trim();
  const rid = String(n.robot_id || '').trim();
  const blob = `${rname} ${rtype} ${rid}`.toLowerCase();
  if (blob.includes('putty') || blob.includes('腻子') || blob.includes('combo')) return {key:'putty_spray', label: rname || '喷涂+刮腻子一体机', cls:'r-putty'};
  if (blob.includes('sand') || blob.includes('grind') || blob.includes('polish') || blob.includes('打磨')) return {key:'sanding', label: rname || '打磨机器人', cls:'r-sand'};
  if (blob.includes('spray') || blob.includes('paint') || blob.includes('喷涂')) return {key:'spray', label: rname || '喷涂机器人', cls:'r-spray'};
  return {key:'other', label: rname || rtype || '未知机型', cls:'r-other'};
}
function ipSublineHtml(n) {
  const lan = String(n.lan_ip || '').trim();
  const rem = String(n.remote_ip || '').trim();
  const lbl = String(n.pc_label || '').trim();
  const parts = [];
  if (lbl) parts.push(`<span class="tag lbltag">${esc(lbl)}</span>`);
  if (lan.startsWith('172.17.')) {
    const tip = (rem && rem !== lan) ? ` title="外网IP: ${esc(rem)}"` : '';
    parts.push(`<span class="tag corp">公司</span><span class="ip"${tip}>${esc(lan)}</span>`);
  } else if (lan) {
    const ext = (rem && rem !== lan) ? ` <span class="muted">· 外网 ${esc(rem)}</span>` : '';
    parts.push(`<span class="tag home">家里/其他</span><span class="ip">${esc(lan)}</span>${ext}`);
  } else if (rem) {
    parts.push(`<span class="tag ext">外网</span><span class="ip">${esc(rem)}</span>`);
  }
  return parts.length ? `<div class="subline">${parts.join(' ')}</div>` : '';
}
function hwMetaSublineHtml(n) {
  const parts = [];
  const osName = String(n.os_name || '').trim();
  const gpuVendor = String(n.gpu_vendor || '').trim();
  const glBackend = String(n.gl_backend || '').trim();
  const encSummary = String(n.encoder_summary || '').trim();
  if (osName) parts.push(`<span class="tag hwos">${esc(osName)}</span>`);
  if (gpuVendor) parts.push(`<span class="tag hwvend">${esc(gpuVendor.toUpperCase())}</span>`);
  if (glBackend) parts.push(`<span class="tag hwgl">GL:${esc(glBackend)}</span>`);
  if (encSummary) parts.push(`<span class="tag hwenc">${esc(encSummary)}</span>`);
  return parts.length ? `<div class="subline">${parts.join(' ')}</div>` : '';
}
function perfCellHtml(n) {
  const lines = [];
  const p1 = [];
  if (n.cpu_pct !== null && n.cpu_pct !== undefined) p1.push(`CPU <b>${Number(n.cpu_pct).toFixed(0)}%</b>`);
  if (n.ram_pct !== null && n.ram_pct !== undefined) p1.push(`内存 ${Number(n.ram_pct).toFixed(0)}%`);
  if (p1.length) lines.push(p1.join(' · '));
  const p2 = [];
  if (n.gpu_util_pct !== null && n.gpu_util_pct !== undefined) p2.push(`GPU <b>${Math.round(Number(n.gpu_util_pct))}%</b>`);
  if (n.vram_used_mb !== null && n.vram_used_mb !== undefined && n.vram_total_mb) {
    p2.push(`显存 ${(Number(n.vram_used_mb)/1024).toFixed(1)}/${(Number(n.vram_total_mb)/1024).toFixed(0)}G`);
  }
  if (n.gpu_temp_c !== null && n.gpu_temp_c !== undefined) {
    const t = Math.round(Number(n.gpu_temp_c));
    const st = t >= 82 ? ' style="color:#f85149;font-weight:600"' : (t >= 75 ? ' style="color:#f2cc60"' : '');
    p2.push(`<span${st}>${t}°C</span>`);
  }
  if (p2.length) lines.push(p2.join(' · '));
  return lines.length ? lines.map(l => `<div class="perfline">${l}</div>`).join('') : '<span class="muted">-</span>';
}
function renderAll(data) {
  const goal = Number(data.goal_hours || 2000);
  const now = Number(data.server_ts || Date.now() / 1000);
  const clusterStartTs = Number(data.cluster_start_ts || now);
  const nodes = Object.values(data.nodes || {}).sort((a, b) => String(a.pc_id).localeCompare(String(b.pc_id)));
  let totHrs = 0, totEps = 0, totFail = 0, totReady = 0, totSpdMin = 0, online = 0;
  let cntOnlineTab = 0, cntOfflineTab = 0;
  const rBuckets = {
    spray: {label:'喷涂机器人', cls:'r-spray', total:0, online:0, hours:0, packs:0},
    sanding: {label:'打磨机器人', cls:'r-sand', total:0, online:0, hours:0, packs:0},
    putty_spray: {label:'喷涂+刮腻子一体机', cls:'r-putty', total:0, online:0, hours:0, packs:0},
  };
  const rows = [], thumbs = [], waitUploadNodes = [];
  let waitPendingSum = 0, cntNeedUpd = 0, cntLegacyVer = 0;
  const ctrlAll = data.control || {global:{}, nodes:{}};
  const ctrlNodes = ctrlAll.nodes || {};
  const latestVer = String((data.update_manifest && data.update_manifest.version) || '').trim();
  for (const n of nodes) {
    const age = Math.max(0, now - Number(n.ts || 0));
    const isOn = age < 45;
    const isOffline = age >= 180;
    const hasCtrl = Boolean(n.code_version || (n.control_revision !== null && n.control_revision !== undefined));
    const curVer = String(n.code_version || '').trim();
    const needUpd = Boolean(hasCtrl && latestVer && curVer && curVer !== latestVer);
    if (isOffline) cntOfflineTab++;
    else {
      cntOnlineTab++;
      if (!hasCtrl) cntLegacyVer++;
      else if (needUpd) cntNeedUpd++;
    }
    const startTs = Number(n.first_seen_ts || n.started_ts || n.ts || now);
    const uptime = fmtDur(now - startTs);
    const is1x = (n.hours_mode === 'sim_1x');
    const hrs1x = is1x ? Number(n.camera_hours || 0) : Number(n.camera_hours || 0) / 6.0;
    const spd1x = is1x ? Number(n.vid_min_per_hr || 0) : Number(n.vid_min_per_hr || 0) / 6.0;
    const camMult = nodeCamMult(n);
    const mult = (_multMode === 'cam') ? camMult : 1;
    const hrs = hrs1x * mult;
    const spdMin = spd1x * mult;
    const multTag = (_multMode === 'cam') ? ` <span class="tag lbltag">×${camMult}</span>` : '';
    const camTag = is1x ? `${camMult}视角` : '6视角·折1×';
    const tgt = Math.max(1, Number(n.target_hours || 250));
    const npct = Math.min(100, 100 * hrs / tgt);
    const eps = Number(n.done_episodes || 0);
    const fail = Number(n.failed_episodes || 0);
    const ready = Number(n.ready_packs ?? eps);
    const upSt = String(n.upload_status || '');
    const upNote = String(n.upload_notice || '');
    if (!isOffline && (upSt === 'waiting_server' || upSt === 'warning')) {
      waitUploadNodes.push({pc_id: n.pc_id, target: n.upload_target || '', pending: Number(n.pending_uploads || 0), note: upNote});
      waitPendingSum += Number(n.pending_uploads || 0);
    }
    const upWarnBadge = (upSt === 'waiting_server')
      ? `<div><span class="badge warn" title="${esc(upNote || '上传服务未运行，本地排队等待连接')}">⚠ 上传服务未运行</span></div>`
      : (upSt === 'warning' ? `<div><span class="badge warn" title="${esc(upNote)}">⚠ ${esc(n.upload_state || '等待中')}</span></div>` : '');
    const localUpCnt = Number(n.local_uploaded_packs || 0);
    const localUpGb = Number(n.local_uploaded_gb || 0);
    const localUpLine = (n.upload_target && localUpCnt > 0)
      ? `<div class="muted" style="font-size:10px">本地已传可清 ${localUpCnt} 包 (${localUpGb.toFixed(1)}G)</div>`
      : '';
    const purgeLine = n.last_purge_result ? `<div class="muted" style="font-size:10px" title="${esc(n.last_purge_result)}">${esc(n.last_purge_result)}</div>` : '';
    const readyHtml = n.upload_target
      ? `<b>${ready}</b> 包<div class="muted" style="font-size:11px">已传 ${Number(n.uploaded_packs || 0)} / 待传 ${Number(n.pending_uploads || 0)}</div>${localUpLine}${purgeLine}${upWarnBadge}`
      : `<b>${ready}</b> 包<div class="muted" style="font-size:11px">未配置上传</div>`;
    totHrs += hrs; totEps += eps; totFail += fail; totReady += ready;
    if (isOn) { online++; totSpdMin += spdMin; }
    const rm = robotMeta(n);
    if (!rBuckets[rm.key]) rBuckets[rm.key] = {label: rm.label, cls: rm.cls, total:0, online:0, hours:0, packs:0};
    rBuckets[rm.key].total++;
    if (isOn) rBuckets[rm.key].online++;
    rBuckets[rm.key].hours += hrs;
    rBuckets[rm.key].packs += ready;

    const showRow = (_activeTab === 'all') || (_activeTab === 'offline' ? isOffline : !isOffline);
    if (!showRow) continue;

    const badge = isOn ? '<span class="badge ok">在线</span>' : (age < 180 ? '<span class="badge warn">延迟</span>' : '<span class="badge err">离线</span>');
    const rmBtn = isOffline ? ` <button class="rmbtn" onclick='removeNode(${JSON.stringify(String(n.pc_id || ''))})'>移除</button>` : '';
    const ctrlBtn = hasCtrl
      ? ` <button class="ctrlbtn" onclick='openNodeCtrl(${JSON.stringify(String(n.pc_id || ''))})'>控制</button>`
      : ' <span class="tag legacy" title="旧版工作端不支持远程热控与自动更新，待换用三合一包">旧版</span>';
    const idVerBadge = !hasCtrl
      ? ' <span class="tag legacy" title="旧版工作端不支持远程热控与自动更新，待换用三合一包">旧版</span>'
      : (needUpd ? ` <span class="tag needupd" title="当前 v${esc(curVer)} → 最新 v${esc(latestVer)}，可在总控一键更新">待更新</span>` : '');
    const verTitle = curVer ? ` title="版本 v${esc(curVer)}"` : '';
    const hasOv = Boolean(ctrlNodes[n.pc_id] && Object.values(ctrlNodes[n.pc_id]).some(v => v !== null && v !== undefined));
    const ovTag = (hasCtrl && hasOv) ? ' <span class="tag home" title="该机器使用独立覆盖配置">独立配置</span>' : '';
    const rMode = String(n.run_mode || 'produce_and_upload');
    const modeTag = rMode === 'upload_only'
      ? ' <span class="badge warn" style="font-size:10px">仅上传</span>'
      : (rMode === 'paused' ? ' <span class="badge info" style="font-size:10px">已暂停</span>' : '');
    const verTag = '';
    const updNote = n.update_state ? `<div class="subline" style="color:#79c0ff">${esc(n.update_state)}</div>` : '';
    const cpuName = String(n.cpu_name || '').trim();
    const cpuThr = Number(n.cpu_threads || 0);
    const cpuLine = cpuName
      ? `<div class="subline muted">CPU: ${esc(cpuName)}${cpuThr ? ' (' + cpuThr + 'T)' : ''}</div>`
      : (cpuThr ? `<div class="subline muted">CPU: ${cpuThr}T</div>` : '');
    const hwMetaLine = hwMetaSublineHtml(n);
    const err = String(n.last_error || (upSt === 'error' ? (n.upload_error || '') : '') || '');
    const errHtml = err ? `<span class="errtxt" title="${esc(err)}">${esc(err)}</span>` : '<span class="muted">-</span>';
    rows.push(`<tr>
      <td class="idcol"><b${verTitle}>${esc(n.pc_id)}</b>${idVerBadge}${ovTag}${modeTag}${ipSublineHtml(n)}</td>
      <td class="nowrap">${badge}${ctrlBtn}${rmBtn}</td>
      <td class="nowrap">${uptime}</td>
      <td class="hwcol"><div>${esc(n.gpu_name || '-')} (${Number(n.workers || 0)}w · ${camTag})${verTag}</div>${cpuLine}${hwMetaLine}${updNote}</td>
      <td class="perfcol">${perfCellHtml(n)}</td>
      <td class="nowrap"><span class="badge ${rm.cls}">${esc(rm.label)}</span></td>
      <td class="nowrap">${readyHtml}</td>
      <td class="nowrap">${eps} / <span class="${fail ? 'errtxt' : ''}">${fail}</span></td>
      <td class="pcell"><div>${hrs.toFixed(2)} / ${tgt.toFixed(0)} h (${npct.toFixed(1)}%)${multTag}</div><div class="pbar"><div style="width:${npct.toFixed(2)}%"></div></div></td>
      <td class="nowrap">${spdMin.toFixed(0)} min/h${multTag}</td>
      <td class="nowrap">${Number(n.free_disk_gb || 0).toFixed(0)} GB</td>
      <td class="taskcol">${esc(n.current || '-')}</td>
      <td class="errcol">${errHtml}</td>
      <td class="nowrap">${age.toFixed(0)}s</td>
    </tr>`);
    if (n.preview_b64) {
      thumbs.push(`<div class="card"><div class="ct">${esc(n.pc_id)} 最新质检图（点击放大）</div><img src="data:image/jpeg;base64,${n.preview_b64}" onclick="openLightbox(this.src, '${esc(n.pc_id)}')"/></div>`);
    }
  }
  const tabBar = document.getElementById('tabBar');
  if (tabBar) {
    const migParts = [];
    if (cntNeedUpd > 0) migParts.push(`<span class="badge info">待更新 ${cntNeedUpd} 台</span>`);
    if (cntLegacyVer > 0) migParts.push(`<span class="badge warn">旧版待换 ${cntLegacyVer} 台</span>`);
    const migPill = migParts.length ? `<span style="margin-left:auto;display:flex;gap:6px;align-items:center;">${migParts.join('')}</span>` : '';
    tabBar.innerHTML = [
      ['online', `在线 / 延迟 (${cntOnlineTab})`],
      ['offline', `离线 (${cntOfflineTab})`],
      ['all', `全部 (${nodes.length})`],
    ].map(([k, lbl]) => `<button class="tabbtn${_activeTab === k ? ' active' : ''}" data-tab="${k}" onclick="setTab('${k}')">${lbl}</button>`).join('') + migPill;
  }
  const emptyMsg = _activeTab === 'online' ? '当前无在线机器（点击「离线」标签查看已离线设备）' : (_activeTab === 'offline' ? '当前无离线机器' : '等待工作机上报心跳...');
  const st = (data.storage && data.storage.total_hours_1x != null) ? data.storage : null;
  const isCam = (_multMode === 'cam');
  const stBar = document.getElementById('storageBar');
  let kHrsSubTxt = '';
  if (st) {
    totHrs = isCam ? Number(st.total_hours_cam || 0) : Number(st.total_hours_1x || 0);
    totReady = Number(st.total_packs || 0);
    const srb = st.by_robot || {};
    for (const rk of ['spray', 'sanding', 'putty_spray']) {
      if (srb[rk] && rBuckets[rk]) {
        rBuckets[rk].hours = isCam ? Number(srb[rk].hours_cam || 0) : Number(srb[rk].hours_1x || 0);
        rBuckets[rk].packs = Number(srb[rk].packs || 0);
      }
    }
    const camParts = Object.entries(st.by_cameras || {}).map(([ck, cv]) =>
      `${esc(ck)}路: ${(isCam ? Number(cv.hours_cam || 0) : Number(cv.hours_1x || 0)).toFixed(2)}h (${Number(cv.packs || 0)}包)`
    );
    kHrsSubTxt = (camParts.length ? camParts.join(' · ') + ' · ' : '') + '硬盘权威为准';
    if (stBar) {
      const sage = Math.max(0, Math.floor(now - Number(st.server_rx_ts || st.scanned_ts || now)));
      const dOk = (st.disk_online !== false) && sage < 120;
      const dCls = (st.disk_online === false) ? 'err' : (dOk ? 'ok' : 'warn');
      const dMsg = (st.disk_online === false)
        ? `⚠ 硬盘离线（保留上次统计）· ${esc(st.disk_error || st.root_dir || '')}`
        : `💾 硬盘实盘校准 · ${esc(st.root_dir || '')} · 剩余 ${Number(st.free_disk_gb || 0).toFixed(0)} GB · 去重跳过 ${Number(st.duplicates_skipped || 0)} 包 · ${sage}s前同步`;
      stBar.innerHTML = `<span class="badge ${dCls}">${dMsg}</span>`;
    }
  } else if (stBar) {
    stBar.innerHTML = '';
  }
  const rBarHtml = Object.values(rBuckets).map(b =>
    `<div class="rpill"><span class="badge ${b.cls}">${esc(b.label)}</span><span><b>${b.online}</b>/${b.total} 台在线</span><span class="muted">·</span><span><b>${b.hours.toFixed(2)} h</b></span><span class="muted">·</span><span><b>${b.packs}</b> 包</span></div>`
  ).join('');
  document.getElementById('robotBar').innerHTML = rBarHtml;
  const pct = Math.min(100, 100 * totHrs / Math.max(goal, 1));
  const spdHH = totSpdMin / 60;
  const eta = totHrs >= goal ? '已完成' : (spdHH > 0.1 ? ((goal - totHrs) / spdHH).toFixed(1) + ' 小时' : '-');
  const mb = document.getElementById('multBtn');
  if (mb) {
    if (isCam) {
      mb.textContent = '倍率: 按视角 (3路×3 / 6路×6)';
      mb.className = 'tbtn m-active';
    } else {
      mb.textContent = '倍率: 1× 实录';
      mb.className = 'tbtn';
    }
  }
  const kl = document.getElementById('kHrsLbl');
  if (kl) kl.textContent = isCam ? '总完成视角时长 (按相机倍率)' : '总完成实录时长 (1×)';
  const ksub = document.getElementById('kHrsSub');
  if (ksub) ksub.textContent = kHrsSubTxt;
  const ko = document.getElementById('kOnlineLbl');
  if (ko) ko.textContent = isCam ? '在线机器 / 视角总速' : '在线机器 / 实录总速';
  document.getElementById('clusterUptime').textContent = '集群已运行 ' + fmtDur(now - clusterStartTs);
  document.getElementById('kHrs').textContent = `${totHrs.toFixed(2)} / ${goal.toFixed(0)} h`;
  document.getElementById('kPct').textContent = `${pct.toFixed(2)}%`;
  document.getElementById('kOnline').textContent = `${online} 台 · ${spdHH.toFixed(1)} h/h`;
  document.getElementById('kEta').textContent = eta;
  document.getElementById('kReady').textContent = `${totReady} 包`;
  document.getElementById('kEps').textContent = `${totEps} / ${totFail}`;
  document.getElementById('mainBar').style.width = `${pct.toFixed(2)}%`;
  const uwBar = document.getElementById('uploadWarnBar');
  if (uwBar) {
    if (waitUploadNodes.length) {
      const targets = [...new Set(waitUploadNodes.map(x => x.target).filter(Boolean))].join(', ');
      uwBar.innerHTML = `<span class="badge warn" style="font-size:13px;padding:6px 12px;">⚠ 上传服务未运行：${waitUploadNodes.length} 台工作机正在本地安全排队等待（共待传 ${waitPendingSum} 包，不超时、不丢包）${targets ? ' · 目标：' + esc(targets) : ''}</span>`;
      uwBar.style.display = 'flex';
    } else {
      uwBar.innerHTML = '';
      uwBar.style.display = 'none';
    }
  }
  document.getElementById('tblBody').innerHTML = rows.length ? rows.join('') : `<tr><td colspan="14" style="text-align:center;opacity:.6;padding:26px;">${emptyMsg}</td></tr>`;
  document.getElementById('thumbGrid').innerHTML = thumbs.join('');
}
function openGlobalCtrl() {
  const c = (_lastData && _lastData.control && _lastData.control.global) || {};
  document.getElementById('gRunMode').value = c.run_mode || 'produce_and_upload';
  document.getElementById('gRobotChoice').value = c.robot_choice || 'keep';
  document.getElementById('gWorkers').value = (c.workers === undefined || c.workers === null || c.workers === '') ? 'auto' : String(c.workers);
  document.getElementById('gUpMode').value = c.upload_target_mode || 'local';
  document.getElementById('gUpTarget').value = c.upload_target || '';
  document.getElementById('gUpUser').value = c.upload_user || 'kelan';
  document.getElementById('gUpPass').value = c.upload_pass || 'kelan@123';
  document.getElementById('gDelAfter').value = (c.delete_after_upload === true) ? 'true' : (c.delete_after_upload === false ? 'false' : '');
  document.getElementById('gApplyMode').value = c.apply_mode || 'graceful';
  refreshUpdateManifestUI();
  switchCtrlTab('global');
  document.getElementById('ctrlModal').classList.add('open');
}
function closeGlobalCtrl() { document.getElementById('ctrlModal').classList.remove('open'); }
function switchCtrlTab(t) {
  document.getElementById('ctabGlobal').style.display = (t === 'global') ? 'block' : 'none';
  document.getElementById('ctabUpdate').style.display = (t === 'update') ? 'block' : 'none';
  document.getElementById('cBtnGlobal').className = 'tabbtn' + (t === 'global' ? ' active' : '');
  document.getElementById('cBtnUpdate').className = 'tabbtn' + (t === 'update' ? ' active' : '');
}
function refreshUpdateManifestUI() {
  const mf = _lastData && _lastData.update_manifest;
  const box = document.getElementById('updManifestInfo');
  if (!box) return;
  if (mf && mf.version) {
    box.innerHTML = `<div><b>当前 VPS 可推送版本：</b>v${esc(mf.version)} &nbsp;·&nbsp; <span class="muted">${(Number(mf.size_bytes||0)/1024).toFixed(1)} KB</span></div>`
      + `<div class="muted" style="font-size:12px;margin-top:4px;">SHA-256: <code>${esc(String(mf.sha256||'').slice(0,24))}...</code> · 文件数 ${Number(mf.file_count||0)} · ${esc(mf.notes||'')}</div>`;
    document.getElementById('pushVer').value = mf.version;
  } else {
    box.innerHTML = '<span class="muted">VPS 暂无已上传的更新包（请先上传 kelan_update_bundle.zip 或由 VPS 助手放置到 /opt/kelan/updates/）</span>';
  }
}
async function saveGlobalCtrl() {
  const delRaw = document.getElementById('gDelAfter').value;
  const body = {
    run_mode: document.getElementById('gRunMode').value,
    robot_choice: document.getElementById('gRobotChoice').value,
    workers: document.getElementById('gWorkers').value.trim() || 'auto',
    upload_target_mode: document.getElementById('gUpMode').value,
    upload_target: document.getElementById('gUpTarget').value.trim(),
    upload_user: document.getElementById('gUpUser').value.trim(),
    upload_pass: document.getElementById('gUpPass').value,
    delete_after_upload: delRaw === '' ? null : (delRaw === 'true'),
    apply_mode: document.getElementById('gApplyMode').value,
  };
  const msg = document.getElementById('gSaveMsg');
  msg.textContent = '保存中...';
  const res = await fetch('/api/control/global', {method:'POST', credentials:'same-origin', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
  if (res.ok) { msg.textContent = '✅ 已保存并下发（工作机下次心跳 10s 内自动热生效）'; pollStatus(); }
  else { msg.textContent = '❌ 保存失败: ' + await res.text(); }
}
async function uploadUpdateZip() {
  const inp = document.getElementById('updFileInp');
  const msg = document.getElementById('updMsg');
  if (!inp.files || !inp.files.length) { msg.textContent = '请先选择 kelan_update_bundle.zip'; return; }
  const ver = encodeURIComponent(document.getElementById('updVerInp').value.trim());
  const notes = encodeURIComponent(document.getElementById('updNotesInp').value.trim());
  msg.textContent = '上传校验中...';
  const buf = await inp.files[0].arrayBuffer();
  const res = await fetch(`/api/updates/upload?version=${ver}&notes=${notes}`, {method:'POST', credentials:'same-origin', headers:{'Content-Type':'application/zip'}, body:buf});
  const txt = await res.text();
  if (res.ok) { msg.textContent = '✅ 上传校验成功！'; await pollStatus(); refreshUpdateManifestUI(); }
  else { msg.textContent = '❌ 上传失败: ' + txt; }
}
async function pushUpdate(scope, pcId) {
  const ver = document.getElementById(scope === 'node' ? 'nPushVer' : 'pushVer').value.trim();
  const mode = document.getElementById(scope === 'node' ? 'nUpdMode' : 'pushApplyMode').value;
  const msg = document.getElementById(scope === 'node' ? 'nSaveMsg' : 'updMsg');
  if (!ver) { msg.textContent = '请先填写目标版本号'; return; }
  const res = await fetch('/api/updates/push', {method:'POST', credentials:'same-origin', headers:{'Content-Type':'application/json'}, body:JSON.stringify({scope, pc_id: pcId || '', version: ver, apply_mode: mode})});
  if (res.ok) { msg.textContent = `✅ 已推送更新 v${ver} (${scope === 'node' ? pcId : '全部机器'})`; pollStatus(); }
  else { msg.textContent = '❌ 推送失败: ' + await res.text(); }
}
let _editingPcId = '';
function openNodeCtrl(pcId) {
  _editingPcId = pcId;
  const ov = (_lastData && _lastData.control && _lastData.control.nodes && _lastData.control.nodes[pcId]) || {};
  document.getElementById('nCtrlTitle').textContent = `单机远程控制 — ${pcId}`;
  document.getElementById('nRunMode').value = ov.run_mode ?? '';
  document.getElementById('nRobotChoice').value = ov.robot_choice ?? '';
  document.getElementById('nWorkers').value = (ov.workers === null || ov.workers === undefined) ? '' : String(ov.workers);
  document.getElementById('nUpMode').value = ov.upload_target_mode ?? '';
  document.getElementById('nUpTarget').value = ov.upload_target ?? '';
  document.getElementById('nDelAfter').value = (ov.delete_after_upload === true) ? 'true' : (ov.delete_after_upload === false ? 'false' : '');
  document.getElementById('nApplyMode').value = ov.apply_mode ?? '';
  const mf = _lastData && _lastData.update_manifest;
  document.getElementById('nPushVer').value = (mf && mf.version) ? mf.version : '';
  document.getElementById('nSaveMsg').textContent = '';
  document.getElementById('nodeCtrlModal').classList.add('open');
}
function closeNodeCtrl() { document.getElementById('nodeCtrlModal').classList.remove('open'); }
async function saveNodeCtrl() {
  const rm = document.getElementById('nRunMode').value;
  const rc = document.getElementById('nRobotChoice').value;
  const wk = document.getElementById('nWorkers').value.trim();
  const um = document.getElementById('nUpMode').value;
  const ut = document.getElementById('nUpTarget').value.trim();
  const da = document.getElementById('nDelAfter').value;
  const am = document.getElementById('nApplyMode').value;
  const body = {
    pc_id: _editingPcId,
    overrides: {
      run_mode: rm === '' ? null : rm,
      robot_choice: rc === '' ? null : rc,
      workers: wk === '' ? null : wk,
      upload_target_mode: um === '' ? null : um,
      upload_target: ut === '' ? null : ut,
      delete_after_upload: da === '' ? null : (da === 'true'),
      apply_mode: am === '' ? null : am,
    },
  };
  const msg = document.getElementById('nSaveMsg');
  const res = await fetch('/api/control/node', {method:'POST', credentials:'same-origin', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
  if (res.ok) { msg.textContent = '✅ 已保存单机配置（10s 内热生效）'; pollStatus(); }
  else { msg.textContent = '❌ 保存失败: ' + await res.text(); }
}
async function resetNodeCtrl() {
  const msg = document.getElementById('nSaveMsg');
  const res = await fetch('/api/control/node', {method:'POST', credentials:'same-origin', headers:{'Content-Type':'application/json'}, body:JSON.stringify({pc_id:_editingPcId, reset:true})});
  if (res.ok) { msg.textContent = '✅ 已恢复跟随全局'; pollStatus(); setTimeout(closeNodeCtrl, 500); }
  else { msg.textContent = '❌ 重置失败'; }
}
async function purgeUploaded(scope, pcId) {
  const who = scope === 'node' ? `机器「${pcId}」` : '全部在线工作机';
  if (!confirm(`确定向${who}下发「删除已上传的本地包」指令吗？\n\n安全保证：\n- 仅删除同时包含 READY.ok 与 UPLOADED.ok 的已完成已上传目录\n- 未上传包、正在渲染的包、completed_ledger 续跑回执绝对不会被删除`)) return;
  const msg = document.getElementById(scope === 'node' ? 'nSaveMsg' : 'gSaveMsg');
  msg.textContent = '正在下发清理指令...';
  const res = await fetch('/api/control/purge_uploaded', {method:'POST', credentials:'same-origin', headers:{'Content-Type':'application/json'}, body:JSON.stringify({scope, pc_id: pcId || ''})});
  if (res.ok) { msg.textContent = `✅ 已下发清理指令（${who}将在 10s 内安全清理并回传释放空间）`; pollStatus(); }
  else { msg.textContent = '❌ 下发失败: ' + await res.text(); }
}
setInterval(pollStatus, 5000);
pollStatus();
""" if live_mode else ""

    mode_label = "实时网页看板 · 每 5 秒无闪烁更新" if live_mode else f"静态快照 · 生成于 {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(now))}"
    doc = f"""<!doctype html>
<html lang="zh-CN" data-theme="dark"><head><meta charset="utf-8">
<title>墙面交付 2000h 集群总控看板</title>
<style>
  :root {{ --bg:#0f1419; --card:#161d26; --th:#1d2632; --border:#263241; --fg:#e6edf3; --muted:#8b949e; --accent:#12a594; --accent2:#39d353; }}
  [data-theme="light"] {{ --bg:#f4f6f9; --card:#ffffff; --th:#eaeff5; --border:#d0d7de; --fg:#1f2328; --muted:#57606a; --accent:#0e8a7d; --accent2:#1f883d; }}
  body {{ font-family: -apple-system, 'Microsoft YaHei', sans-serif; background:var(--bg); color:var(--fg); margin:18px 22px; transition:background .2s,color .2s; }}
  .topbar {{ display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap; margin-bottom:14px; }}
  h1 {{ margin:0; font-size:21px; }}
  .actions {{ display:flex; align-items:center; gap:10px; }}
  button.tbtn {{ background:var(--card); color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:6px 12px; cursor:pointer; font-size:13px; }}
  button.tbtn.m-active {{ background:var(--accent); color:#fff; border-color:var(--accent); font-weight:600; }}
  .summary {{ display:grid; grid-template-columns:repeat(6, minmax(130px, 1fr)); gap:10px; margin-bottom:12px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:11px 14px; }}
  .kpi .lbl {{ color:var(--muted); font-size:12px; }}
  .kpi .val {{ font-size:21px; font-weight:700; margin-top:4px; }}
  .bar {{ height:14px; background:var(--border); border-radius:7px; overflow:hidden; margin-bottom:16px; }}
  .bar > div {{ height:100%; background:linear-gradient(90deg,var(--accent),var(--accent2)); width:{pct:.2f}%; transition:width .4s; }}
  .wrap {{ overflow-x:auto; background:var(--card); border:1px solid var(--border); border-radius:8px; }}
  table {{ width:100%; border-collapse:collapse; min-width:1180px; }}
  th, td {{ padding:9px 10px; border-bottom:1px solid var(--border); text-align:left; font-size:13px; }}
  th {{ background:var(--th); color:var(--muted); }}
  .pcell {{ min-width:155px; }}
  .pbar {{ height:6px; background:var(--border); border-radius:4px; overflow:hidden; margin-top:4px; }}
  .pbar > div {{ height:100%; background:linear-gradient(90deg,var(--accent),var(--accent2)); }}
  .badge {{ padding:2px 8px; border-radius:10px; font-size:12px; font-weight:600; white-space:nowrap; display:inline-block; }}
  .ok {{ background:#123d28; color:#3fb950; }}
  .info {{ background:#18304d; color:#79c0ff; }}
  .warn {{ background:#4a3512; color:#f2cc60; }}
  .err {{ background:#4a1919; color:#f85149; }}
  .r-spray {{ background:#103a42; color:#38d9c0; }}
  .r-sand {{ background:#443114; color:#f6b953; }}
  .r-putty {{ background:#342152; color:#c89cff; }}
  .r-other {{ background:#28313d; color:#c9d1d9; }}
  [data-theme="light"] .ok {{ background:#dafbe1; color:#1a7f37; }}
  [data-theme="light"] .info {{ background:#ddf4ff; color:#0969da; }}
  [data-theme="light"] .warn {{ background:#fff8c5; color:#9a6700; }}
  [data-theme="light"] .err {{ background:#ffebe9; color:#cf222e; }}
  [data-theme="light"] .r-spray {{ background:#d5f5ef; color:#0b7a6b; }}
  [data-theme="light"] .r-sand {{ background:#fff1d6; color:#9a5b00; }}
  [data-theme="light"] .r-putty {{ background:#efe5ff; color:#6b35c7; }}
  [data-theme="light"] .r-other {{ background:#eaeef2; color:#424a53; }}
  .robotbar {{ display:flex; flex-wrap:wrap; gap:10px; margin-bottom:14px; }}
  .rpill {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:7px 12px; display:flex; align-items:center; gap:8px; font-size:13px; }}
  .idcol {{ min-width:190px; }}
  .subline {{ margin-top:4px; font-size:11px; color:var(--muted); display:flex; flex-wrap:wrap; align-items:center; gap:4px; }}
  .tag {{ padding:1px 6px; border-radius:4px; font-size:10px; font-weight:600; white-space:nowrap; }}
  .tag.corp {{ background:#123c2f; color:#39d353; }}
  .tag.home {{ background:#3b2d12; color:#f2cc60; }}
  .tag.ext {{ background:#2a3240; color:#9db1cc; }}
  .tag.lbltag {{ background:#1c2d4a; color:#79c0ff; }}
  .tag.hwos {{ background:#222c38; color:#c9d1d9; }}
  .tag.hwvend {{ background:#1c2d4a; color:#79c0ff; }}
  .tag.hwgl {{ background:#103a42; color:#38d9c0; }}
  .tag.hwenc {{ background:#342152; color:#c89cff; }}
  .tag.needupd {{ background:#18304d; color:#79c0ff; border:1px solid rgba(121,192,255,.45); }}
  .tag.legacy {{ background:#3d2f14; color:#f2cc60; border:1px solid rgba(242,204,96,.4); }}
  [data-theme="light"] .tag.corp {{ background:#dafbe1; color:#1a7f37; }}
  [data-theme="light"] .tag.home {{ background:#fff8c5; color:#9a6700; }}
  [data-theme="light"] .tag.ext {{ background:#eaeef2; color:#57606a; }}
  [data-theme="light"] .tag.lbltag {{ background:#ddf4ff; color:#0969da; }}
  [data-theme="light"] .tag.hwos {{ background:#eaeef2; color:#24292f; }}
  [data-theme="light"] .tag.hwvend {{ background:#ddf4ff; color:#0969da; }}
  [data-theme="light"] .tag.hwgl {{ background:#d5f5ef; color:#0b7a6b; }}
  [data-theme="light"] .tag.hwenc {{ background:#efe5ff; color:#6b35c7; }}
  [data-theme="light"] .tag.needupd {{ background:#ddf4ff; color:#0969da; border:1px solid rgba(9,105,218,.35); }}
  [data-theme="light"] .tag.legacy {{ background:#fff8c5; color:#9a6700; border:1px solid rgba(154,103,0,.35); }}
  .ip {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; color:var(--fg); opacity:.88; }}
  .hwcol {{ min-width:190px; }}
  .perfcol {{ min-width:155px; white-space:nowrap; }}
  .perfline {{ font-size:12px; line-height:1.45; color:var(--muted); }}
  .perfline b {{ color:var(--fg); font-weight:600; }}
  .tabbar {{ display:flex; align-items:center; gap:8px; margin-bottom:10px; flex-wrap:wrap; }}
  .tabbtn {{ background:var(--card); color:var(--muted); border:1px solid var(--border); border-radius:7px; padding:6px 14px; font-size:13px; cursor:pointer; font-weight:600; }}
  .tabbtn.active {{ background:var(--accent); color:#fff; border-color:var(--accent); }}
  .rmbtn {{ background:transparent; color:#f85149; border:1px solid rgba(248,81,73,.45); border-radius:5px; padding:1px 6px; font-size:11px; cursor:pointer; margin-left:4px; }}
  .rmbtn:hover {{ background:rgba(248,81,73,.16); }}
  .ctrlbtn {{ background:transparent; color:#79c0ff; border:1px solid rgba(121,192,255,.45); border-radius:5px; padding:1px 6px; font-size:11px; cursor:pointer; margin-left:4px; }}
  .ctrlbtn:hover {{ background:rgba(121,192,255,.16); }}
  .modal {{ display:none; position:fixed; inset:0; background:rgba(0,0,0,.72); z-index:990; align-items:center; justify-content:center; padding:18px; }}
  .modal.open {{ display:flex; }}
  .mbox {{ background:var(--card); color:var(--fg); border:1px solid var(--border); border-radius:10px; padding:18px 20px; width:min(620px, 96vw); max-height:90vh; overflow-y:auto; box-shadow:0 16px 48px rgba(0,0,0,.5); }}
  .mhead {{ display:flex; justify-content:space-between; align-items:center; margin-bottom:12px; }}
  .mgrid {{ display:grid; grid-template-columns:150px 1fr; gap:9px 12px; align-items:center; font-size:13px; }}
  .mgrid input, .mgrid select {{ background:var(--bg); color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:6px 8px; font-size:13px; width:100%; box-sizing:border-box; }}
  .mfoot {{ display:flex; align-items:center; gap:10px; margin-top:14px; flex-wrap:wrap; }}
  .pbtn {{ background:var(--accent); color:#fff; border:none; border-radius:6px; padding:7px 14px; cursor:pointer; font-size:13px; font-weight:600; }}
  .sbtn {{ background:var(--bg); color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:7px 12px; cursor:pointer; font-size:13px; }}
  .nowrap {{ white-space:nowrap; }}
  .errtxt {{ color:#f85149; font-weight:600; }}
  .muted {{ color:var(--muted); }}
  .small {{ color:var(--muted); font-size:12px; max-width:240px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
  .taskcol {{ color:var(--muted); font-size:12px; min-width:240px; max-width:380px; white-space:normal; line-height:1.4; word-break:break-word; }}
  .errcol {{ color:var(--muted); font-size:12px; min-width:160px; max-width:300px; white-space:normal; line-height:1.35; word-break:break-word; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(290px, 1fr)); gap:12px; margin-top:16px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:8px; }}
  .card .ct {{ font-size:12px; color:var(--muted); margin-bottom:6px; }}
  .card img {{ width:100%; border-radius:4px; display:block; cursor:zoom-in; }}
  #lightbox {{ display:none; position:fixed; inset:0; background:rgba(0,0,0,.86); z-index:999; align-items:center; justify-content:center; flex-direction:column; padding:24px; }}
  #lightbox.open {{ display:flex; }}
  #lightbox img {{ max-width:95vw; max-height:86vh; border-radius:6px; box-shadow:0 12px 48px rgba(0,0,0,.6); }}
  #lightbox .cap {{ color:#e6edf3; margin-top:10px; font-size:14px; }}
  @media (max-width:980px) {{ .summary {{ grid-template-columns:repeat(2, 1fr); }} }}
</style></head><body>
<div class="topbar">
  <h1>墙面交付 2000 小时渲染集群总控看板</h1>
  <div class="actions">
    <span id="clusterUptime" class="badge info">集群已运行 {_fmt_duration(now - cluster_start_ts)}</span>
    <span id="syncBadge" class="badge ok">{mode_label}</span>
    <a class="tbtn" href="/charts" style="text-decoration:none;background:var(--card);color:var(--fg);border:1px solid var(--border);border-radius:6px;padding:6px 12px;font-size:13px;">📊 性能与产出图表</a>
    <button class="tbtn" onclick="openGlobalCtrl()">⚙ 集群远程控制 / 自动更新</button>
    <button id="multBtn" class="tbtn" onclick="toggleMult()">倍率: 1× 实录</button>
    <button class="tbtn" onclick="toggleTheme()">切换浅色/深色</button>
  </div>
</div>
<div class="summary">
  <div class="kpi"><div class="lbl" id="kHrsLbl">总完成实录时长 (1×)</div><div class="val" id="kHrs">{tot_hrs:.2f} / {_GOAL_HOURS:.0f} h</div><div class="muted" id="kHrsSub" style="font-size:11px;margin-top:3px;"></div></div>
  <div class="kpi"><div class="lbl">总完成进度</div><div class="val" id="kPct">{pct:.2f}%</div></div>
  <div class="kpi"><div class="lbl" id="kOnlineLbl">在线机器 / 实录总速</div><div class="val" id="kOnline">{len(online_nodes)} 台 · {tot_spd_h_h:.1f} h/h</div></div>
  <div class="kpi"><div class="lbl">预计剩余耗时 (ETA)</div><div class="val" id="kEta">{eta_str}</div></div>
  <div class="kpi"><div class="lbl">可拷成品包 (READY.ok)</div><div class="val" id="kReady">{tot_ready} 包</div></div>
  <div class="kpi"><div class="lbl">累计集数 (成 / 败)</div><div class="val" id="kEps">{tot_eps} / {tot_fail}</div></div>
</div>
<div class="bar"><div id="mainBar"></div></div>
<div id="storageBar" style="margin-bottom:10px;display:flex;flex-wrap:wrap;gap:8px;align-items:center;">{storage_banner_html}</div>
<div id="uploadWarnBar" style="margin-bottom:10px;display:none;flex-wrap:wrap;gap:8px;align-items:center;"></div>
<div class="robotbar" id="robotBar">{robot_bar_html}</div>
<div class="tabbar" id="tabBar">
  <button class="tabbtn active" data-tab="online" onclick="setTab('online')">在线 / 延迟 ({cnt_online_tab})</button>
  <button class="tabbtn" data-tab="offline" onclick="setTab('offline')">离线 ({cnt_offline_tab})</button>
  <button class="tabbtn" data-tab="all" onclick="setTab('all')">全部 ({len(nodes_list)})</button>
</div>
<div class="wrap">
<table>
  <thead><tr><th>机号</th><th>状态</th><th>已运行时长</th><th>GPU / CPU / 并发</th><th>CPU / GPU / 显存</th><th>机型</th><th>成品包</th><th>集数(成/败)</th><th>单机进度</th><th>实时速度</th><th>磁盘剩余</th><th>当前任务</th><th>最近报错</th><th>心跳</th></tr></thead>
  <tbody id="tblBody">{''.join(rows_html) if rows_html else '<tr><td colspan="14" style="text-align:center;opacity:.6;padding:26px;">当前无在线机器（点击「离线」标签查看已离线设备）</td></tr>'}</tbody>
</table>
</div>
<div class="grid" id="thumbGrid">{''.join(thumbs_html)}</div>
<div id="lightbox" onclick="closeLightbox()"><img id="lbImg" src=""/><div class="cap" id="lbCap"></div></div>
<div id="ctrlModal" class="modal" onclick="if(event.target===this)closeGlobalCtrl()">
  <div class="mbox">
    <div class="mhead"><h3 style="margin:0">集群远程控制 &amp; VPS 自动更新</h3><button class="sbtn" onclick="closeGlobalCtrl()">关闭</button></div>
    <div class="tabbar">
      <button id="cBtnGlobal" class="tabbtn active" onclick="switchCtrlTab('global')">全局统一配置</button>
      <button id="cBtnUpdate" class="tabbtn" onclick="switchCtrlTab('update')">VPS 自动更新</button>
    </div>
    <div id="ctabGlobal">
      <div class="mgrid">
        <label>运行模式</label><select id="gRunMode"><option value="produce_and_upload">生产 + 上传</option><option value="upload_only">停止生产 · 仅上传</option><option value="paused">全部暂停（保进度）</option></select>
        <label>目标机型</label><select id="gRobotChoice"><option value="keep">保持各机当前机型</option><option value="spray">1 - 喷涂机器人（乳胶漆喷涂）</option><option value="sander">2 - 打磨机器人（腻子打磨）</option><option value="putty">3 - 喷涂+刮腻子一体机（腻子喷涂收刮）</option></select>
        <label>Worker 并发数</label><input id="gWorkers" placeholder="auto 或 1~16"/>
        <label>上传地址模式</label><select id="gUpMode"><option value="local">保留各机本地配置</option><option value="custom">统一指定新地址（热切换）</option><option value="disabled">临时停用上传</option></select>
        <label>统一上传地址</label><input id="gUpTarget" placeholder="http://172.17.40.22:8766 或 \\\\IP\\share" oninput="if(this.value.trim()&&document.getElementById('gUpMode').value==='local')document.getElementById('gUpMode').value='custom';"/>
        <label>上传账号 / 密码</label><div style="display:flex;gap:8px"><input id="gUpUser" placeholder="kelan"/><input id="gUpPass" type="password" placeholder="kelan@123"/></div>
        <label>上传后删本地包</label><select id="gDelAfter"><option value="">保持各机本地设置</option><option value="false">否（保留本地副本）</option><option value="true">是（校验后删本地包）</option></select>
        <label>生效时机</label><select id="gApplyMode"><option value="graceful">优雅生效（等当前墙跑完，推荐）</option><option value="immediate">立即生效（丢弃未完临时帧）</option></select>
      </div>
      <div class="mfoot"><button class="pbtn" onclick="saveGlobalCtrl()">保存并下发全部机器</button><button class="sbtn" style="border-color:rgba(242,204,96,.6);color:#f2cc60" onclick="purgeUploaded('global','')">🧹 一键删除所有机器已上传本地包</button><span id="gSaveMsg" class="muted" style="font-size:12px"></span></div>
    </div>
    <div id="ctabUpdate" style="display:none">
      <div id="updManifestInfo" style="padding:10px;border:1px solid var(--border);border-radius:8px;margin-bottom:12px;font-size:13px"></div>
      <div class="mgrid">
        <label>上传更新包 (.zip)</label><input id="updFileInp" type="file" accept=".zip"/>
        <label>版本号（可选）</label><input id="updVerInp" placeholder="自动读取包内 VERSION.json"/>
        <label>更新说明</label><input id="updNotesInp" placeholder="例如：腻子 v4 底部起喷修复"/>
      </div>
      <div class="mfoot"><button class="pbtn" onclick="uploadUpdateZip()">上传到 VPS 并校验</button></div>
      <hr style="border:none;border-top:1px solid var(--border);margin:14px 0"/>
      <div class="mgrid">
        <label>推送目标版本</label><input id="pushVer" placeholder="例如：2026.12.29.1"/>
        <label>更新切换方式</label><select id="pushApplyMode"><option value="graceful">优雅更新（等当前墙完结后重启，推荐）</option><option value="immediate">立即重启更新</option></select>
      </div>
      <div class="mfoot"><button class="pbtn" onclick="pushUpdate('global','')">推送全部工作机更新</button><span id="updMsg" class="muted" style="font-size:12px"></span></div>
    </div>
  </div>
</div>
<div id="nodeCtrlModal" class="modal" onclick="if(event.target===this)closeNodeCtrl()">
  <div class="mbox">
    <div class="mhead"><h3 id="nCtrlTitle" style="margin:0">单机远程控制</h3><button class="sbtn" onclick="closeNodeCtrl()">关闭</button></div>
    <div class="mgrid">
      <label>运行模式</label><select id="nRunMode"><option value="">跟随全局</option><option value="produce_and_upload">生产 + 上传</option><option value="upload_only">停止生产 · 仅上传</option><option value="paused">全部暂停</option></select>
      <label>切换运行机器人</label><select id="nRobotChoice"><option value="">跟随全局</option><option value="keep">保持本机当前机型</option><option value="spray">1 - 喷涂机器人</option><option value="sander">2 - 打磨机器人</option><option value="putty">3 - 喷涂+刮腻子一体机</option></select>
      <label>Worker 并发数</label><input id="nWorkers" placeholder="留空跟随全局，或填 auto / 1~16"/>
      <label>上传地址模式</label><select id="nUpMode"><option value="">跟随全局</option><option value="local">本地配置</option><option value="custom">单独指定地址</option><option value="disabled">停用上传</option></select>
      <label>单独上传地址</label><input id="nUpTarget" placeholder="http://172.17.40.22:8766" oninput="if(this.value.trim()&&['','local'].includes(document.getElementById('nUpMode').value))document.getElementById('nUpMode').value='custom';"/>
      <label>上传后删本地包</label><select id="nDelAfter"><option value="">跟随全局</option><option value="false">否（保留本地）</option><option value="true">是（删本地）</option></select>
      <label>生效时机</label><select id="nApplyMode"><option value="">跟随全局</option><option value="graceful">优雅生效（推荐）</option><option value="immediate">立即生效</option></select>
    </div>
    <div class="mfoot">
      <button class="pbtn" onclick="saveNodeCtrl()">保存单机覆盖配置</button>
      <button class="sbtn" onclick="resetNodeCtrl()">恢复跟随全局</button>
      <button class="sbtn" style="border-color:rgba(242,204,96,.6);color:#f2cc60" onclick="purgeUploaded('node', _editingPcId)">🧹 删除本机已上传本地包</button>
    </div>
    <hr style="border:none;border-top:1px solid var(--border);margin:14px 0"/>
    <div class="mgrid">
      <label>单机灰度更新版本</label><input id="nPushVer" placeholder="例如：2026.12.29.1"/>
      <label>切换方式</label><select id="nUpdMode"><option value="graceful">优雅更新（推荐）</option><option value="immediate">立即重启更新</option></select>
    </div>
    <div class="mfoot"><button class="pbtn" onclick="pushUpdate('node', _editingPcId)">仅推送此机器更新</button><span id="nSaveMsg" class="muted" style="font-size:12px"></span></div>
  </div>
</div>
<script>
function applyTheme(t) {{
  document.documentElement.setAttribute('data-theme', t);
  try {{ localStorage.setItem('wd_theme', t); }} catch (e) {{}}
}}
function toggleTheme() {{
  const cur = document.documentElement.getAttribute('data-theme') || 'dark';
  applyTheme(cur === 'dark' ? 'light' : 'dark');
}}
try {{ const saved = localStorage.getItem('wd_theme'); if (saved) applyTheme(saved); }} catch (e) {{}}
function openLightbox(src, title) {{
  document.getElementById('lbImg').src = src;
  document.getElementById('lbCap').textContent = title + ' — 点击任意空白处或按 Esc 关闭';
  document.getElementById('lightbox').classList.add('open');
}}
function closeLightbox() {{ document.getElementById('lightbox').classList.remove('open'); }}
document.addEventListener('keydown', e => {{ if (e.key === 'Escape') closeLightbox(); }});
{live_js}
</script>
</body></html>"""
    return doc.encode("utf-8")


def _write_snapshot_once() -> None:
    if _SNAPSHOT_FILE is None:
        return
    try:
        _SNAPSHOT_FILE.parent.mkdir(parents=True, exist_ok=True)
        tmp = _SNAPSHOT_FILE.with_suffix(".html.tmp")
        tmp.write_bytes(_render_dashboard_html(live_mode=False))
        tmp.replace(_SNAPSHOT_FILE)
    except Exception:
        pass


def _render_charts_html() -> bytes:
    doc = """<!doctype html>
<html lang="zh-CN" data-theme="dark"><head><meta charset="utf-8">
<title>墙面交付 性能与产出图表</title>
<style>
  :root { --bg:#0f1419; --card:#161d26; --th:#1d2632; --border:#263241; --fg:#e6edf3; --muted:#8b949e; --accent:#12a594; --accent2:#39d353; }
  [data-theme="light"] { --bg:#f4f6f9; --card:#ffffff; --th:#eaeff5; --border:#d0d7de; --fg:#1f2328; --muted:#57606a; --accent:#0e8a7d; --accent2:#1f883d; }
  body { font-family:-apple-system,'Microsoft YaHei',sans-serif; background:var(--bg); color:var(--fg); margin:18px 22px; transition:background .2s,color .2s; }
  .topbar { display:flex; align-items:center; justify-content:space-between; gap:12px; flex-wrap:wrap; margin-bottom:14px; }
  h1 { margin:0; font-size:20px; }
  .actions { display:flex; align-items:center; gap:8px; flex-wrap:wrap; }
  .tbtn, select.sel { background:var(--card); color:var(--fg); border:1px solid var(--border); border-radius:6px; padding:6px 12px; cursor:pointer; font-size:13px; text-decoration:none; }
  .tbtn.m-active { background:var(--accent); color:#fff; border-color:var(--accent); font-weight:600; }
  .wbtn { background:var(--card); color:var(--muted); border:1px solid var(--border); border-radius:6px; padding:5px 11px; cursor:pointer; font-size:12px; font-weight:600; }
  .wbtn.active { background:var(--accent); color:#fff; border-color:var(--accent); }
  .badge { padding:2px 8px; border-radius:10px; font-size:12px; font-weight:600; white-space:nowrap; }
  .ok { background:#123d28; color:#3fb950; }
  .warn { background:#4a3512; color:#f2cc60; }
  [data-theme="light"] .ok { background:#dafbe1; color:#1a7f37; }
  [data-theme="light"] .warn { background:#fff8c5; color:#9a6700; }
  .kpis { display:grid; grid-template-columns:repeat(4, minmax(150px, 1fr)); gap:10px; margin-bottom:14px; }
  .kpi { background:var(--card); border:1px solid var(--border); border-radius:8px; padding:10px 14px; }
  .kpi .lbl { color:var(--muted); font-size:12px; }
  .kpi .val { font-size:20px; font-weight:700; margin-top:3px; }
  .sec-title { font-size:14px; font-weight:700; color:var(--muted); margin:16px 0 8px; letter-spacing:.3px; }
  .grid2 { display:grid; grid-template-columns:repeat(2, minmax(320px, 1fr)); gap:12px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:8px; padding:12px 14px; }
  .ct { font-size:13px; font-weight:600; margin-bottom:8px; display:flex; align-items:center; justify-content:space-between; gap:8px; flex-wrap:wrap; }
  .ct small { font-weight:400; color:var(--muted); font-size:11px; }
  canvas { width:100%; height:240px; display:block; }
  .legend { display:flex; flex-wrap:wrap; gap:10px; margin-top:6px; font-size:11px; color:var(--muted); }
  .lg-item { display:flex; align-items:center; gap:5px; }
  .lg-dot { width:10px; height:10px; border-radius:3px; display:inline-block; }
  .temppills { display:flex; flex-wrap:wrap; gap:6px; margin-top:8px; }
  .tpill { font-size:11px; padding:2px 8px; border-radius:10px; border:1px solid var(--border); background:var(--th); }
  @media (max-width:960px) { .grid2 { grid-template-columns:1fr; } .kpis { grid-template-columns:repeat(2, 1fr); } }
</style></head><body>
<div class="topbar">
  <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
    <a class="tbtn" href="/">← 返回总控看板</a>
    <h1>📊 性能与产出可视化图表</h1>
  </div>
  <div class="actions">
    <div style="display:flex;gap:4px;" id="winBar">
      <button class="wbtn" data-h="1" onclick="setHours(1)">1h</button>
      <button class="wbtn" data-h="6" onclick="setHours(6)">6h</button>
      <button class="wbtn active" data-h="24" onclick="setHours(24)">24h</button>
      <button class="wbtn" data-h="48" onclick="setHours(48)">48h</button>
    </div>
    <select class="sel" id="pcSel" onchange="setPc(this.value)"><option value="">全部机器</option></select>
    <span id="syncBadge" class="badge ok">加载中...</span>
    <button id="multBtn" class="tbtn" onclick="toggleMult()">倍率: 1× 实录</button>
    <button class="tbtn" onclick="toggleTheme()">切换浅色/深色</button>
  </div>
</div>

<div class="kpis">
  <div class="kpi"><div class="lbl" id="mHrsLbl">总实录时长 (1×)</div><div class="val" id="mHrs">-</div></div>
  <div class="kpi"><div class="lbl" id="mSpdLbl">当前实录总速</div><div class="val" id="mSpd">-</div></div>
  <div class="kpi"><div class="lbl">在线平均 CPU / GPU</div><div class="val" id="mUtil">-</div></div>
  <div class="kpi"><div class="lbl">预计达成 2000h (ETA)</div><div class="val" id="mEta">-</div></div>
</div>

<div class="sec-title">一、实时速度趋势</div>
<div class="grid2">
  <div class="card"><div class="ct"><span id="t1Title">全集群实录速度趋势 (h/h)</span><small id="s1Hint"></small></div><canvas id="cClusterSpd"></canvas><div class="legend" id="lClusterSpd"></div></div>
  <div class="card"><div class="ct"><span id="t2Title">各机实录速度趋势 (min/h)</span><small id="s2Hint"></small></div><canvas id="cNodeSpd"></canvas><div class="legend" id="lNodeSpd"></div></div>
</div>

<div class="sec-title">二、产出时间图表</div>
<div class="grid2">
  <div class="card"><div class="ct"><span id="t3Title">累计实录时长增长 &amp; 2000h 进度趋势</span><small id="s3Hint"></small></div><canvas id="cCumHrs"></canvas><div class="legend" id="lCumHrs"></div></div>
  <div class="card"><div class="ct"><span id="t4Title">各机产出时长 (h) 与成品包数对比</span><small id="s4Hint"></small></div><canvas id="cOutBar"></canvas><div class="legend" id="lOutBar"></div></div>
</div>

<div class="sec-title">三、性能占用图表</div>
<div class="grid2">
  <div class="card"><div class="ct">各机当前资源占用对比（CPU% / GPU% / 显存% / 内存%）<small id="s5Hint"></small></div><canvas id="cResBar"></canvas><div class="legend" id="lResBar"></div><div class="temppills" id="tempPills"></div></div>
  <div class="card"><div class="ct">历史硬件占用趋势（CPU% / GPU% / 显存% / 内存%）<small id="s6Hint"></small></div><canvas id="cUtilLine"></canvas><div class="legend" id="lUtilLine"></div></div>
</div>

<script>
const PALETTE = ['#38d9c0','#58a6ff','#f6b953','#c89cff','#3fb950','#ff7b72','#79c0ff','#d2a8ff','#ffa657','#a5d6ff'];
let _hours = 24;
let _pc = '';
let _lastMetrics = null;
let _multMode = '1x';
try { const t = localStorage.getItem('wd_theme'); if (t) document.documentElement.setAttribute('data-theme', t); } catch (e) {}
try { const mm = localStorage.getItem('wd_mult_mode'); if (mm === '1x' || mm === 'cam') _multMode = mm; } catch (e) {}
function toggleMult() {
  _multMode = (_multMode === 'cam') ? '1x' : 'cam';
  try { localStorage.setItem('wd_mult_mode', _multMode); } catch (e) {}
  if (_lastMetrics) renderAll(_lastMetrics);
}
function toggleTheme() {
  const cur = document.documentElement.getAttribute('data-theme') || 'dark';
  const nxt = cur === 'dark' ? 'light' : 'dark';
  document.documentElement.setAttribute('data-theme', nxt);
  try { localStorage.setItem('wd_theme', nxt); } catch (e) {}
  if (_lastMetrics) renderAll(_lastMetrics);
}
function cssVar(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }
function setHours(h) {
  _hours = h;
  document.querySelectorAll('#winBar .wbtn').forEach(b => b.classList.toggle('active', Number(b.dataset.h) === h));
  pollMetrics();
}
function setPc(v) { _pc = v; pollMetrics(); }
function shortName(id) { return String(id || '').replace(/^PC-/, ''); }
function fmtTime(ts) {
  const d = new Date(ts * 1000);
  const hh = String(d.getHours()).padStart(2, '0');
  const mm = String(d.getMinutes()).padStart(2, '0');
  if (_hours >= 24) return `${d.getMonth()+1}/${d.getDate()} ${hh}:${mm}`;
  return `${hh}:${mm}`;
}
function prepCanvas(id) {
  const c = document.getElementById(id);
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = c.getBoundingClientRect();
  const w = Math.max(260, Math.round(rect.width));
  const h = Math.max(180, Math.round(rect.height));
  if (c.width !== w * dpr || c.height !== h * dpr) { c.width = w * dpr; c.height = h * dpr; }
  const ctx = c.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return {ctx, w, h};
}
function drawEmpty(ctx, w, h, msg) {
  ctx.fillStyle = cssVar('--muted') || '#8b949e';
  ctx.font = '13px Microsoft YaHei, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(msg || '暂无历史采样数据，运行约 30 秒后自动绘制...', w / 2, h / 2);
}
function drawLineChart(canvasId, legendId, series, opts) {
  const {ctx, w, h} = prepCanvas(canvasId);
  const lg = document.getElementById(legendId);
  const validSeries = series.filter(s => s.pts && s.pts.length > 0);
  if (!validSeries.length) { lg.innerHTML = ''; drawEmpty(ctx, w, h, opts.emptyMsg); return; }
  const padL = 48, padR = 14, padT = 14, padB = 26;
  const pw = w - padL - padR, ph = h - padT - padB;
  let minT = Infinity, maxT = -Infinity, maxY = opts.fixedMaxY != null ? opts.fixedMaxY : 0;
  for (const s of validSeries) {
    for (const p of s.pts) {
      if (p.x < minT) minT = p.x;
      if (p.x > maxT) maxT = p.x;
      if (opts.fixedMaxY == null && p.y != null && isFinite(p.y) && p.y > maxY) maxY = p.y;
    }
  }
  if (opts.refLine != null && opts.fixedMaxY == null && opts.includeRefInScale) {
    maxY = Math.max(maxY, opts.refLine * 1.05);
  }
  if (maxY <= 0) maxY = 10;
  if (opts.fixedMaxY == null) maxY *= 1.15;
  const spanT = Math.max(60, maxT - minT);
  const xOf = t => (maxT === minT) ? (padL + pw / 2) : (padL + ((t - minT) / spanT) * pw);
  const yOf = v => padT + ph - (Math.max(0, Math.min(maxY, v)) / maxY) * ph;

  // Grid
  const borderCol = cssVar('--border') || '#263241';
  const mutedCol = cssVar('--muted') || '#8b949e';
  ctx.strokeStyle = borderCol;
  ctx.lineWidth = 1;
  ctx.font = '11px sans-serif';
  ctx.fillStyle = mutedCol;
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let i = 0; i <= 4; i++) {
    const val = (maxY * i) / 4;
    const yy = yOf(val);
    ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(w - padR, yy); ctx.stroke();
    ctx.fillText((val >= 100 ? val.toFixed(0) : val.toFixed(1)) + (opts.unit || ''), padL - 6, yy);
  }
  // X labels
  ctx.textAlign = 'center';
  ctx.textBaseline = 'top';
  const xTicks = maxT === minT ? 1 : 4;
  for (let i = 0; i <= xTicks; i++) {
    const tt = minT + (spanT * i) / Math.max(xTicks, 1);
    ctx.fillText(fmtTime(tt), xOf(tt), h - padB + 6);
  }
  // Optional reference line
  if (opts.refLine != null && opts.refLine <= maxY) {
    const ry = yOf(opts.refLine);
    ctx.save();
    ctx.setLineDash([5, 4]);
    ctx.strokeStyle = '#f2cc60';
    ctx.beginPath(); ctx.moveTo(padL, ry); ctx.lineTo(w - padR, ry); ctx.stroke();
    ctx.fillStyle = '#f2cc60';
    ctx.textAlign = 'left';
    ctx.textBaseline = 'bottom';
    ctx.fillText(opts.refLabel || String(opts.refLine), padL + 4, Math.max(padT + 12, ry - 2));
    ctx.restore();
  }
  // Series
  for (const s of validSeries) {
    const pts = s.pts.filter(p => p.y != null && isFinite(p.y));
    if (!pts.length) continue;
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    pts.forEach((p, idx) => {
      const px = xOf(p.x), py = yOf(p.y);
      if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();
    if (opts.fillArea && validSeries.length === 1 && pts.length > 1) {
      ctx.save();
      ctx.lineTo(xOf(pts[pts.length - 1].x), yOf(0));
      ctx.lineTo(xOf(pts[0].x), yOf(0));
      ctx.closePath();
      ctx.fillStyle = s.color + '28';
      ctx.fill();
      ctx.restore();
    }
    if (pts.length <= 2) {
      const last = pts[pts.length - 1];
      ctx.fillStyle = s.color;
      ctx.beginPath(); ctx.arc(xOf(last.x), yOf(last.y), 4, 0, Math.PI * 2); ctx.fill();
    }
  }
  lg.innerHTML = validSeries.map(s => `<span class="lg-item"><span class="lg-dot" style="background:${s.color}"></span>${s.label}</span>`).join('');
}
function drawBarChart(canvasId, legendId, labels, datasets, opts) {
  const {ctx, w, h} = prepCanvas(canvasId);
  const lg = document.getElementById(legendId);
  if (!labels.length) { lg.innerHTML = ''; drawEmpty(ctx, w, h, opts.emptyMsg); return; }
  const padL = 44, padR = 14, padT = 18, padB = 42;
  const pw = w - padL - padR, ph = h - padT - padB;
  let maxY = opts.fixedMaxY != null ? opts.fixedMaxY : 0;
  if (opts.fixedMaxY == null) {
    for (const ds of datasets) for (const v of ds.values) if (v != null && isFinite(v) && v > maxY) maxY = v;
    maxY = maxY > 0 ? maxY * 1.18 : 1;
  }
  const borderCol = cssVar('--border') || '#263241';
  const mutedCol = cssVar('--muted') || '#8b949e';
  const fgCol = cssVar('--fg') || '#e6edf3';
  ctx.strokeStyle = borderCol;
  ctx.fillStyle = mutedCol;
  ctx.font = '11px sans-serif';
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (let i = 0; i <= 4; i++) {
    const val = (maxY * i) / 4;
    const yy = padT + ph - (val / maxY) * ph;
    ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(w - padR, yy); ctx.stroke();
    ctx.fillText((val >= 100 ? val.toFixed(0) : val.toFixed(1)) + (opts.unit || ''), padL - 6, yy);
  }
  const groupW = pw / labels.length;
  const barAreaW = groupW * 0.72;
  const nDS = datasets.length;
  const bw = Math.max(4, Math.min(28, (barAreaW / nDS) - 2));
  const totalBW = bw * nDS + (nDS - 1) * 2;
  labels.forEach((lbl, gi) => {
    const gx = padL + gi * groupW + (groupW - totalBW) / 2;
    datasets.forEach((ds, di) => {
      const val = Number(ds.values[gi] || 0);
      const bh = Math.max(1, (Math.max(0, Math.min(maxY, val)) / maxY) * ph);
      const bx = gx + di * (bw + 2);
      const by = padT + ph - bh;
      ctx.fillStyle = ds.color;
      ctx.fillRect(bx, by, bw, bh);
      if (opts.showTopText && ds.topTexts && ds.topTexts[gi]) {
        ctx.fillStyle = fgCol;
        ctx.font = '10px sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'bottom';
        ctx.fillText(ds.topTexts[gi], bx + bw / 2, Math.max(padT + 10, by - 2));
      }
    });
    ctx.fillStyle = mutedCol;
    ctx.font = '10px sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    const short = lbl.length > 14 ? lbl.slice(0, 13) + '…' : lbl;
    ctx.fillText(short, padL + gi * groupW + groupW / 2, h - padB + 8);
  });
  lg.innerHTML = datasets.map(ds => `<span class="lg-item"><span class="lg-dot" style="background:${ds.color}"></span>${ds.label}</span>`).join('');
}
function renderAll(data) {
  const goal = Number(data.goal_hours || 2000);
  const curNodes = data.current_nodes || {};
  const pcIds = Object.keys(curNodes).sort();
  const sel = document.getElementById('pcSel');
  const prevSel = sel.value;
  sel.innerHTML = '<option value="">全部机器</option>' + pcIds.map(id => `<option value="${id}">${id}</option>`).join('');
  sel.value = pcIds.includes(_pc) ? _pc : (pcIds.includes(prevSel) ? prevSel : '');

  const isCam = (_multMode === 'cam');
  const mb = document.getElementById('multBtn');
  if (mb) {
    mb.textContent = isCam ? '倍率: 按视角 (3路×3 / 6路×6)' : '倍率: 1× 实录';
    mb.className = isCam ? 'tbtn m-active' : 'tbtn';
  }
  const mOf = id => Number((curNodes[id] && curNodes[id].cam_mult) || 3);
  const st = (data.storage && data.storage.total_hours_1x != null) ? data.storage : null;
  const allList = pcIds.map(id => curNodes[id]);
  const nodeHrs1x = allList.reduce((s, n) => s + Number(n.hrs_1x || 0), 0);
  const nodeHrsCam = allList.reduce((s, n) => s + Number(n.hrs_1x || 0) * Number(n.cam_mult || 3), 0);
  const totHrs1x = st ? Number(st.total_hours_1x || 0) : nodeHrs1x;
  const totHrsCam = st ? Number(st.total_hours_cam || 0) : nodeHrsCam;
  const totHrs = isCam ? totHrsCam : totHrs1x;
  const onlineList = allList.filter(n => n.online);
  const totSpd1x = onlineList.reduce((s, n) => s + Number(n.spd_min_1x || 0), 0) / 60;
  const totSpdCam = onlineList.reduce((s, n) => s + Number(n.spd_min_1x || 0) * Number(n.cam_mult || 3), 0) / 60;
  const totSpdHH = isCam ? totSpdCam : totSpd1x;
  const hrsRatio = totHrs1x > 0.001 ? (totHrsCam / totHrs1x) : 3.0;
  const spdRatio = totSpd1x > 0.001 ? (totSpdCam / totSpd1x) : 3.0;
  const cpuVals = onlineList.map(n => n.cpu_pct).filter(v => v != null && isFinite(v));
  const gpuVals = onlineList.map(n => n.gpu_util_pct).filter(v => v != null && isFinite(v));
  const avgCpu = cpuVals.length ? (cpuVals.reduce((a, b) => a + b, 0) / cpuVals.length).toFixed(0) + '%' : '-';
  const avgGpu = gpuVals.length ? (gpuVals.reduce((a, b) => a + b, 0) / gpuVals.length).toFixed(0) + '%' : '-';
  const eta = totHrs >= goal ? '已完成' : (totSpdHH > 0.1 ? ((goal - totHrs) / totSpdHH).toFixed(1) + ' h' : '-');
  document.getElementById('mHrsLbl').textContent = isCam ? '总视角时长 (按相机倍率)' : '总实录时长 (1×)';
  document.getElementById('mSpdLbl').textContent = isCam ? '当前视角总速 (按倍率)' : '当前实录总速';
  document.getElementById('t1Title').textContent = isCam ? '全集群视角速度趋势 (h/h · 按倍率)' : '全集群实录速度趋势 (h/h)';
  document.getElementById('t2Title').textContent = isCam ? '各机视角速度趋势 (min/h · 按倍率)' : '各机实录速度趋势 (min/h)';
  document.getElementById('t3Title').textContent = isCam ? '累计视角时长增长 & 2000h 进度趋势' : '累计实录时长增长 & 2000h 进度趋势';
  document.getElementById('t4Title').textContent = isCam ? '各机视角产出时长 (h) 与成品包数对比' : '各机产出时长 (h) 与成品包数对比';
  document.getElementById('mHrs').textContent = `${totHrs.toFixed(2)} / ${goal.toFixed(0)} h`;
  document.getElementById('mSpd').textContent = `${totSpdHH.toFixed(1)} h/h`;
  document.getElementById('mUtil').textContent = `${avgCpu} / ${avgGpu}`;
  document.getElementById('mEta').textContent = eta;

  // 1. Cluster speed
  const cPts = data.cluster || [];
  document.getElementById('s1Hint').textContent = `${cPts.length} 个采样点`;
  drawLineChart('cClusterSpd', 'lClusterSpd', [{
    label: isCam ? '全集群视角速度 (h/h)' : '全集群速度 (h/h)',
    color: '#38d9c0',
    pts: cPts.map(p => ({x:p.ts, y: isCam ? (p.spd_hh_cam != null ? p.spd_hh_cam : Number(p.spd_hh || 0) * spdRatio) : p.spd_hh})),
  }], {unit:'', fillArea:true});

  // 2. Per-node speed
  const nSeries = data.nodes || {};
  const nsKeys = Object.keys(nSeries).sort();
  document.getElementById('s2Hint').textContent = _pc ? shortName(_pc) : `${nsKeys.length} 台机器`;
  drawLineChart('cNodeSpd', 'lNodeSpd', nsKeys.map((k, i) => ({
    label: shortName(k) + (isCam ? ` (×${mOf(k)})` : ''),
    color: PALETTE[i % PALETTE.length],
    pts: nSeries[k].map(p => ({x:p.ts, y: isCam ? Number(p.spd_min || 0) * Number(p.mult || mOf(k)) : p.spd_min})),
  })), {unit:''});

  // 3. Cumulative hours
  const cumPts = _pc && nSeries[_pc]
    ? nSeries[_pc].map(p => ({x:p.ts, y: isCam ? Number(p.hrs || 0) * Number(p.mult || mOf(_pc)) : p.hrs}))
    : cPts.map(p => ({x:p.ts, y: isCam ? (p.hrs_cam != null ? p.hrs_cam : Number(p.hrs || 0) * hrsRatio) : p.hrs}));
  document.getElementById('s3Hint').textContent = _pc ? `${shortName(_pc)} 累计` : `目标 ${goal}h`;
  drawLineChart('cCumHrs', 'lCumHrs', [{label: _pc ? `${shortName(_pc)} ${isCam ? '视角' : '实录'}时长 (h)` : (isCam ? '全集群累计视角时长 (h)' : '全集群累计实录时长 (h)'), color:'#3fb950', pts: cumPts}], {
    unit:'h', fillArea:true, refLine: _pc ? null : goal, refLabel: `目标 ${goal}h`, includeRefInScale: false,
  });

  // 4. Output bar per PC
  const outIds = _pc && curNodes[_pc] ? [_pc] : pcIds;
  document.getElementById('s4Hint').textContent = `${outIds.length} 台`;
  drawBarChart('cOutBar', 'lOutBar', outIds.map(shortName), [{
    label: isCam ? '视角时长 (h)' : '实录时长 (h)',
    color: '#58a6ff',
    values: outIds.map(id => Number(curNodes[id].hrs_1x || 0) * (isCam ? mOf(id) : 1)),
    topTexts: outIds.map(id => {
      const hv = Number(curNodes[id].hrs_1x || 0) * (isCam ? mOf(id) : 1);
      return `${hv.toFixed(1)}h / ${Number(curNodes[id].ready_packs || curNodes[id].done_episodes || 0)}包`;
    }),
  }], {unit:'h', showTopText:true});

  // 5. Resource bar per PC + temp pills
  const resIds = (_pc && curNodes[_pc] ? [_pc] : pcIds.filter(id => curNodes[id].online || curNodes[id].delayed));
  const useIds = resIds.length ? resIds : outIds;
  document.getElementById('s5Hint').textContent = `${useIds.length} 台`;
  drawBarChart('cResBar', 'lResBar', useIds.map(shortName), [
    {label:'CPU%', color:'#58a6ff', values: useIds.map(id => curNodes[id].cpu_pct)},
    {label:'GPU%', color:'#3fb950', values: useIds.map(id => curNodes[id].gpu_util_pct)},
    {label:'显存%', color:'#c89cff', values: useIds.map(id => curNodes[id].vram_pct)},
    {label:'内存%', color:'#f6b953', values: useIds.map(id => curNodes[id].ram_pct)},
  ], {unit:'%', fixedMaxY:100, emptyMsg:'暂无在线机器硬件占用数据'});
  const tPills = useIds.filter(id => curNodes[id].gpu_temp_c != null).map(id => {
    const t = Math.round(Number(curNodes[id].gpu_temp_c));
    const col = t >= 82 ? '#f85149' : (t >= 75 ? '#f2cc60' : '#3fb950');
    return `<span class="tpill">${shortName(id)}: <b style="color:${col}">${t}°C</b></span>`;
  });
  document.getElementById('tempPills').innerHTML = tPills.join('');

  // 6. Historical utilization trend
  const tsMap = {};
  const targetKeys = _pc && nSeries[_pc] ? [_pc] : nsKeys;
  for (const k of targetKeys) {
    for (const p of (nSeries[k] || [])) {
      const bucket = Math.round(p.ts / 30) * 30;
      if (!tsMap[bucket]) tsMap[bucket] = {cpu:[], gpu:[], vram:[], ram:[]};
      if (p.cpu != null) tsMap[bucket].cpu.push(p.cpu);
      if (p.gpu != null) tsMap[bucket].gpu.push(p.gpu);
      if (p.vram_pct != null) tsMap[bucket].vram.push(p.vram_pct);
      if (p.ram_pct != null) tsMap[bucket].ram.push(p.ram_pct);
    }
  }
  const bKeys = Object.keys(tsMap).map(Number).sort((a, b) => a - b);
  const avg = arr => arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : null;
  document.getElementById('s6Hint').textContent = _pc ? `${shortName(_pc)}` : '在线均值';
  drawLineChart('cUtilLine', 'lUtilLine', [
    {label:'CPU%', color:'#58a6ff', pts: bKeys.map(t => ({x:t, y:avg(tsMap[t].cpu)}))},
    {label:'GPU%', color:'#3fb950', pts: bKeys.map(t => ({x:t, y:avg(tsMap[t].gpu)}))},
    {label:'显存%', color:'#c89cff', pts: bKeys.map(t => ({x:t, y:avg(tsMap[t].vram)}))},
    {label:'内存%', color:'#f6b953', pts: bKeys.map(t => ({x:t, y:avg(tsMap[t].ram)}))},
  ], {unit:'%', fixedMaxY:100});
}
async function pollMetrics() {
  try {
    const qs = new URLSearchParams({hours: String(_hours)});
    if (_pc) qs.set('pc', _pc);
    const res = await fetch('/api/metrics?' + qs.toString(), {cache:'no-store', credentials:'same-origin'});
    if (!res.ok) return;
    const data = await res.json();
    _lastMetrics = data;
    renderAll(data);
    const b = document.getElementById('syncBadge');
    b.textContent = '实时连接正常 · ' + new Date().toLocaleTimeString();
    b.className = 'badge ok';
  } catch (e) {
    const b = document.getElementById('syncBadge');
    b.textContent = '连接重试中...';
    b.className = 'badge warn';
  }
}
window.addEventListener('resize', () => { if (_lastMetrics) renderAll(_lastMetrics); });
pollMetrics();
setInterval(pollMetrics, 10000);
</script>
</body></html>"""
    return doc.encode("utf-8")


def _snapshot_loop() -> None:
    tick = 0
    while True:
        if tick % 6 == 0:
            _record_metrics_point(force=False)
        _write_snapshot_once()
        tick += 1
        time.sleep(5.0)


class MonitorHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return

    def _check_auth(self) -> bool:
        if not _AUTH_USER:
            return True
        auth = self.headers.get("Authorization", "")
        if not auth.startswith("Basic "):
            self._send_unauthorized()
            return False
        try:
            decoded = base64.b64decode(auth[6:].strip()).decode("utf-8")
            user, pwd = decoded.split(":", 1)
        except Exception:
            self._send_unauthorized()
            return False
        if hmac.compare_digest(user, _AUTH_USER) and hmac.compare_digest(pwd, _AUTH_PASS):
            return True
        self._send_unauthorized()
        return False

    def _send_unauthorized(self) -> None:
        body = b"Unauthorized"
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="kelan"')
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path.startswith("/healthz"):
            body = b"ok"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if not self._check_auth():
            return
        if parsed.path.startswith("/api/metrics"):
            qs = parse_qs(parsed.query)
            try:
                hours = float((qs.get("hours") or ["24"])[0])
            except ValueError:
                hours = 24.0
            pc_filter = (qs.get("pc") or [""])[0].strip()
            body = json.dumps(_build_metrics_payload(hours=hours, pc_filter=pc_filter)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path.startswith("/charts"):
            body = _render_charts_html()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path.startswith("/api/control"):
            with _LOCK:
                ctrl_copy = json.loads(json.dumps(_CONTROL))
            body = json.dumps({"control": ctrl_copy, "update_manifest": _read_update_manifest()}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path.startswith("/api/updates/manifest"):
            mf = _read_update_manifest()
            body = json.dumps(mf if mf else {"available": False}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path.startswith("/api/updates/download"):
            mf = _read_update_manifest()
            bf = (_UPDATES_DIR / "bundle.zip") if _UPDATES_DIR is not None else None
            if not mf or bf is None or not bf.is_file():
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b"No update bundle available")
                return
            sz = bf.stat().st_size
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Length", str(sz))
            self.send_header("X-SHA256", str(mf.get("sha256") or ""))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            with bf.open("rb") as f:
                while True:
                    chunk = f.read(256 * 1024)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
            return
        if parsed.path.startswith("/api/status"):
            body = json.dumps(_build_snapshot_payload()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        body = _render_dashboard_html(live_mode=True)
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        parsed_post = urlparse(self.path)
        p_path = parsed_post.path
        if p_path == "/api/control/global":
            if not self._check_auth():
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                patch = json.loads(raw.decode("utf-8"))
                if not isinstance(patch, dict):
                    raise ValueError("JSON object expected")
                clean = _sanitize_control_patch(patch, allow_none=False)
                with _LOCK:
                    _CONTROL.setdefault("global", _default_control()["global"]).update(clean)
                    _CONTROL["revision"] = int(_CONTROL.get("revision", 0)) + 1
                    _save_control_unlocked()
                    resp_obj = {"ok": True, "revision": _CONTROL["revision"], "global": dict(_CONTROL["global"])}
                body = json.dumps(resp_obj, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as e:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(str(e).encode("utf-8"))
            return
        if p_path == "/api/control/node":
            if not self._check_auth():
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req_obj = json.loads(raw.decode("utf-8"))
                pc_id = str(req_obj.get("pc_id") or "").strip()
                if not pc_id:
                    raise ValueError("pc_id required")
                with _LOCK:
                    nmap = _CONTROL.setdefault("nodes", {})
                    if req_obj.get("reset"):
                        nmap.pop(pc_id, None)
                    else:
                        ov_raw = req_obj.get("overrides") if isinstance(req_obj.get("overrides"), dict) else req_obj
                        clean = _sanitize_control_patch(ov_raw, allow_none=True)
                        cur = dict(nmap.get(pc_id) or {})
                        for k, v in clean.items():
                            if v is None:
                                cur.pop(k, None)
                            else:
                                cur[k] = v
                        if cur:
                            nmap[pc_id] = cur
                        else:
                            nmap.pop(pc_id, None)
                    _CONTROL["revision"] = int(_CONTROL.get("revision", 0)) + 1
                    _save_control_unlocked()
                    resp_obj = {"ok": True, "revision": _CONTROL["revision"], "pc_id": pc_id, "overrides": dict(nmap.get(pc_id) or {})}
                body = json.dumps(resp_obj, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as e:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(str(e).encode("utf-8"))
            return
        if p_path == "/api/control/purge_uploaded":
            if not self._check_auth():
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req_obj = json.loads(raw.decode("utf-8"))
                scope = str(req_obj.get("scope") or "global")
                nonce = f"{time.strftime('%Y%m%d%H%M%S')}_{os.urandom(3).hex()}"
                with _LOCK:
                    if scope == "node":
                        pc_id = str(req_obj.get("pc_id") or "").strip()
                        if not pc_id:
                            raise ValueError("pc_id required for scope=node")
                        cur = dict(_CONTROL.setdefault("nodes", {}).get(pc_id) or {})
                        cur["purge_uploaded_nonce"] = nonce
                        _CONTROL["nodes"][pc_id] = cur
                    else:
                        _CONTROL.setdefault("global", _default_control()["global"])["purge_uploaded_nonce"] = nonce
                    _CONTROL["revision"] = int(_CONTROL.get("revision", 0)) + 1
                    _save_control_unlocked()
                    rev = _CONTROL["revision"]
                body = json.dumps({"ok": True, "revision": rev, "nonce": nonce, "scope": scope}, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as e:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(str(e).encode("utf-8"))
            return
        if p_path == "/api/updates/upload":
            if not self._check_auth():
                return
            if _UPDATES_DIR is None:
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b"updates dir not configured")
                return
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > _MAX_UPDATE_BYTES:
                self.send_response(413 if length > _MAX_UPDATE_BYTES else 400)
                self.end_headers()
                self.wfile.write(b"Invalid update bundle size")
                return
            _UPDATES_DIR.mkdir(parents=True, exist_ok=True)
            tmp_zip = _UPDATES_DIR / "bundle.zip.upload_tmp"
            try:
                rem = length
                with tmp_zip.open("wb") as out_f:
                    while rem > 0:
                        chunk = self.rfile.read(min(256 * 1024, rem))
                        if not chunk:
                            break
                        out_f.write(chunk)
                        rem -= len(chunk)
                if rem != 0:
                    tmp_zip.unlink(missing_ok=True)
                    raise ValueError("Short upload body")
                ok, info, zip_ver = _validate_update_zip(tmp_zip)
                if not ok:
                    tmp_zip.unlink(missing_ok=True)
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(info.encode("utf-8"))
                    return
                qs = parse_qs(parsed_post.query)
                ver = (qs.get("version") or [""])[0].strip() or zip_ver or time.strftime("%Y.%m.%d.%H%M")
                notes = (qs.get("notes") or [""])[0].strip()
                sha = _sha256_file(tmp_zip)
                sz = tmp_zip.stat().st_size
                final_zip = _UPDATES_DIR / "bundle.zip"
                os.replace(tmp_zip, final_zip)
                manifest = {
                    "version": ver,
                    "sha256": sha,
                    "size_bytes": sz,
                    "file_count": int(info),
                    "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "notes": notes,
                }
                tmp_mf = _UPDATES_DIR / "manifest.json.tmp"
                tmp_mf.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
                os.replace(tmp_mf, _UPDATES_DIR / "manifest.json")
                body = json.dumps({"ok": True, "manifest": manifest}, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as e:
                tmp_zip.unlink(missing_ok=True)
                self.send_response(400)
                self.end_headers()
                self.wfile.write(str(e).encode("utf-8"))
            return
        if p_path == "/api/updates/push":
            if not self._check_auth():
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req_obj = json.loads(raw.decode("utf-8"))
                ver = str(req_obj.get("version") or "").strip()
                amode = "immediate" if str(req_obj.get("apply_mode") or "graceful") == "immediate" else "graceful"
                scope = str(req_obj.get("scope") or "global")
                mf = _read_update_manifest()
                if not ver or not mf or str(mf.get("version") or "") != ver:
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(b"Requested version not found in VPS update manifest")
                    return
                with _LOCK:
                    if scope == "node":
                        pc_id = str(req_obj.get("pc_id") or "").strip()
                        if not pc_id:
                            raise ValueError("pc_id required for scope=node")
                        cur = dict(_CONTROL.setdefault("nodes", {}).get(pc_id) or {})
                        cur["desired_version"] = ver
                        cur["update_apply_mode"] = amode
                        _CONTROL["nodes"][pc_id] = cur
                    else:
                        _CONTROL.setdefault("global", _default_control()["global"])["desired_version"] = ver
                        _CONTROL["global"]["update_apply_mode"] = amode
                    _CONTROL["revision"] = int(_CONTROL.get("revision", 0)) + 1
                    _save_control_unlocked()
                    rev = _CONTROL["revision"]
                body = json.dumps({"ok": True, "revision": rev, "version": ver, "scope": scope}, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as e:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(str(e).encode("utf-8"))
            return
        if self.path.startswith("/api/storage_report"):
            if not self._check_auth():
                return
            length = int(self.headers.get("Content-Length", "0"))
            if length > _MAX_HEARTBEAT_BYTES:
                self.send_response(413)
                self.end_headers()
                self.wfile.write(b"Payload too large")
                return
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                obj = json.loads(raw.decode("utf-8"))
                if not isinstance(obj, dict):
                    raise ValueError("JSON object expected")
                x_real = (self.headers.get("X-Real-IP") or "").strip()
                x_fwd = (self.headers.get("X-Forwarded-For") or "").split(",")[0].strip()
                obj["remote_ip"] = x_real or x_fwd or str(self.client_address[0] if self.client_address else "")
                obj["server_rx_ts"] = time.time()
                with _LOCK:
                    _STORAGE.clear()
                    _STORAGE.update(obj)
                    if _STORAGE_FILE is not None:
                        tmp = _STORAGE_FILE.with_name(_STORAGE_FILE.name + ".tmp")
                        tmp.write_text(json.dumps(_STORAGE, indent=2, ensure_ascii=False), encoding="utf-8")
                        os.replace(tmp, _STORAGE_FILE)
                _record_metrics_point(force=True)
                _write_snapshot_once()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"ok":true}')
            except Exception as e:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(str(e).encode("utf-8"))
            return
        if self.path.startswith("/api/remove"):
            if not self._check_auth():
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
                pc_id = str(body.get("pc_id") or "").strip()
                if not pc_id:
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(b'{"ok":false,"error":"pc_id required"}')
                    return
                with _LOCK:
                    existed = _NODES.pop(pc_id, None) is not None
                    if _STATE_FILE is not None:
                        lite = {k: {kk: vv for kk, vv in v.items() if kk != "preview_b64"} for k, v in _NODES.items()}
                        _STATE_FILE.write_text(json.dumps(lite, indent=2, ensure_ascii=False), encoding="utf-8")
                _write_snapshot_once()
                resp_b = json.dumps({"ok": True, "removed": pc_id, "existed": existed}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp_b)))
                self.end_headers()
                self.wfile.write(resp_b)
            except Exception as e:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(str(e).encode("utf-8"))
            return
        if not self.path.startswith("/api/heartbeat"):
            self.send_response(404)
            self.end_headers()
            return
        if not self._check_auth():
            return
        length = int(self.headers.get("Content-Length", "0"))
        if length > _MAX_HEARTBEAT_BYTES:
            self.send_response(413)
            self.end_headers()
            self.wfile.write(b"Payload too large")
            return
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            obj = json.loads(raw.decode("utf-8"))
            pc_id = str(obj.get("pc_id", "UNKNOWN"))
            x_real = (self.headers.get("X-Real-IP") or "").strip()
            x_fwd = (self.headers.get("X-Forwarded-For") or "").split(",")[0].strip()
            remote_ip = x_real or x_fwd or str(self.client_address[0] if self.client_address else "")
            obj["remote_ip"] = remote_ip
            obj["ts"] = time.time()
            with _LOCK:
                prev_first = _NODES.get(pc_id, {}).get("first_seen_ts")
                obj["first_seen_ts"] = float(obj.get("started_ts") or prev_first or time.time())
                _NODES[pc_id] = obj
                if _STATE_FILE is not None:
                    lite = {k: {kk: vv for kk, vv in v.items() if kk != "preview_b64"} for k, v in _NODES.items()}
                    _STATE_FILE.write_text(json.dumps(lite, indent=2, ensure_ascii=False), encoding="utf-8")
            _record_metrics_point(force=(not _METRICS.get("cluster")))
            _write_snapshot_once()
            resp_b = json.dumps({"ok": True, "control": _effective_control_for_node(pc_id)}, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_b)))
            self.end_headers()
            self.wfile.write(resp_b)
        except Exception as e:
            self.send_response(400)
            self.end_headers()
            self.wfile.write(str(e).encode("utf-8"))


def main() -> None:
    global _GOAL_HOURS, _STATE_FILE, _SNAPSHOT_FILE, _METRICS_FILE, _STORAGE_FILE, _CONTROL_FILE, _UPDATES_DIR, _AUTH_USER, _AUTH_PASS
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--goal-hours", type=float, default=2000.0)
    parser.add_argument("--state-file", type=Path, default=Path("cluster_state.json"))
    parser.add_argument("--snapshot-html", type=Path, default=Path("cluster_dashboard.html"))
    parser.add_argument("--control-file", type=Path, default=None)
    parser.add_argument("--updates-dir", type=Path, default=None)
    parser.add_argument("--auth-user", type=str, default=os.environ.get("MONITOR_USER", "kelan"))
    parser.add_argument("--auth-pass", type=str, default=os.environ.get("MONITOR_PASS", "kelan@123"))
    args = parser.parse_args()
    _GOAL_HOURS = args.goal_hours
    _STATE_FILE = args.state_file
    _SNAPSHOT_FILE = args.snapshot_html
    _METRICS_FILE = _STATE_FILE.with_name("cluster_metrics.json")
    _STORAGE_FILE = _STATE_FILE.with_name("cluster_storage.json")
    _CONTROL_FILE = args.control_file or _STATE_FILE.with_name("cluster_control.json")
    _UPDATES_DIR = args.updates_dir or _STATE_FILE.with_name("updates")
    _AUTH_USER = args.auth_user
    _AUTH_PASS = args.auth_pass
    if _CONTROL_FILE.exists():
        try:
            loaded_c = json.loads(_CONTROL_FILE.read_text(encoding="utf-8"))
            if isinstance(loaded_c, dict):
                _CONTROL["revision"] = int(loaded_c.get("revision", 0))
                if isinstance(loaded_c.get("global"), dict):
                    _CONTROL["global"].update(loaded_c["global"])
                if isinstance(loaded_c.get("nodes"), dict):
                    _CONTROL["nodes"] = loaded_c["nodes"]
        except Exception:
            pass
    if _STATE_FILE.exists():
        try:
            _NODES.update(json.loads(_STATE_FILE.read_text(encoding="utf-8")))
        except Exception:
            pass
    if _STORAGE_FILE.exists():
        try:
            loaded_s = json.loads(_STORAGE_FILE.read_text(encoding="utf-8"))
            if isinstance(loaded_s, dict):
                _STORAGE.update(loaded_s)
        except Exception:
            pass
    if _METRICS_FILE.exists():
        try:
            loaded_m = json.loads(_METRICS_FILE.read_text(encoding="utf-8"))
            if isinstance(loaded_m, dict):
                _METRICS["cluster"] = list(loaded_m.get("cluster") or [])
                _METRICS["nodes"] = dict(loaded_m.get("nodes") or {})
        except Exception:
            pass

    _write_snapshot_once()
    t = threading.Thread(target=_snapshot_loop, daemon=True)
    t.start()

    server = ThreadingHTTPServer((args.host, args.port), MonitorHandler)
    ips = _lan_ips()
    print(f"=== Wall Delivery Cluster Monitor (goal={_GOAL_HOURS:.0f} h) ===")
    for ip in ips:
        print(f"  Dashboard URL:   http://{ip}:{args.port}")
    print(f"  Static snapshot: {_SNAPSHOT_FILE.resolve()}")
    if os.name == "nt":
        print("  [提示] 首次启动如弹出 Windows 防火墙提示，请勾选“允许访问”以放行 8765 端口。")
    else:
        print("  [提示] 请确保系统防火墙已放行 8765/tcp 端口。")
    print("Press Ctrl+C to stop.", flush=True)
    stop_event = threading.Event()

    def _handle_sig(signum, frame) -> None:
        if not stop_event.is_set():
            stop_event.set()
            threading.Thread(target=server.shutdown, daemon=True).start()

    try:
        signal.signal(signal.SIGTERM, _handle_sig)
    except (ValueError, OSError, AttributeError):
        pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        print("\nMonitor stopped.")


if __name__ == "__main__":
    main()