#!/usr/bin/env python3
"""Zero-dependency LAN HTTP collector server for Wall Delivery v3 packs.

Features:
  - Basic Auth (default kelan / kelan@123), except GET /healthz -> 200 ok
  - File-level resume via GET /api/check?pack=<name>
  - Streaming 1 MB chunked upload via PUT /api/upload/<pack_name>/<rel_path> with SHA-256 verification
  - Free-disk guard (507 Insufficient Storage when below --min-free-gb)
  - Atomic _incoming/<pack>_tmp -> <out_dir>/<pack> commit via POST /api/commit/<pack_name>
  - Windows-safe _safe_replace & _safe_commit_dir helpers
  - Auto-refreshing (10s) LAN web summary dashboard on GET /
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import html as html_lib
import json
import os
import re
import shutil
import signal
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

_CHUNK_SIZE = 1024 * 1024  # 1 MB streaming chunks
_PACK_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_LOCK = threading.Lock()

_OUT_DIR = Path("collected_packs")
_AUTH_USER = "kelan"
_AUTH_PASS = "kelan@123"
_MIN_FREE_GB = 30.0
_PORT = 8766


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


def _valid_pack_name(name: str) -> bool:
    return bool(name) and name not in (".", "..") and bool(_PACK_RE.fullmatch(name))


def _sanitize_rel_path(raw: str) -> str | None:
    if not raw or raw.startswith("/") or raw.startswith("\\") or ":" in raw:
        return None
    norm = raw.replace("\\", "/")
    parts = norm.split("/")
    if any(p in ("", ".", "..") for p in parts):
        return None
    return "/".join(parts)


def _safe_replace(src: Path, dst: Path, retries: int = 6) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for _ in range(max(1, retries)):
        try:
            os.replace(src, dst)
            return
        except (PermissionError, OSError) as e:
            last_err = e
            time.sleep(0.05)
    shutil.copy2(src, dst)
    try:
        src.unlink(missing_ok=True)
    except OSError:
        pass
    if not dst.exists():
        raise RuntimeError(f"Failed to replace {src} -> {dst}: {last_err}")


def _safe_commit_dir(src: Path, dst: Path, retries: int = 6) -> None:
    if dst.exists():
        shutil.rmtree(dst, ignore_errors=True)
    last_err: Exception | None = None
    for _ in range(max(1, retries)):
        try:
            src.rename(dst)
            return
        except (PermissionError, OSError) as e:
            last_err = e
            time.sleep(0.5)
    shutil.copytree(src, dst, dirs_exist_ok=True)
    if not dst.exists():
        raise RuntimeError(f"Failed to commit {src} -> {dst}: {last_err}")
    shutil.rmtree(src, ignore_errors=True)


def _free_disk_gb(path: Path) -> float:
    path.mkdir(parents=True, exist_ok=True)
    return shutil.disk_usage(path).free / (1024 ** 3)


def _pack_duration_hours(meta: dict) -> float:
    if meta.get("duration_hours") is not None:
        return float(meta["duration_hours"])
    if meta.get("duration_sec") is not None:
        return float(meta["duration_sec"]) / 3600.0
    if meta.get("sim_hours") is not None:
        return float(meta["sim_hours"])
    nf = int(meta.get("num_frames") or 0)
    if nf > 0:
        fps = float(meta.get("fps") or 30.0)
        return nf / max(fps, 1.0) / 3600.0
    return float(meta.get("camera_hours", 0.0))


def _collect_summary() -> dict:
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    free_gb = _free_disk_gb(_OUT_DIR)
    packs = []
    tot_hours = 0.0
    tot_sec = 0.0
    tot_frames = 0
    by_cams: dict[str, dict] = {}

    def _safe_mtime(p: Path) -> float:
        try:
            return p.stat().st_mtime
        except OSError:
            return 0.0

    for rok in sorted(list(_OUT_DIR.glob("*/READY.ok")), key=_safe_mtime, reverse=True):
        try:
            mtime_val = rok.stat().st_mtime
        except OSError:
            continue
        try:
            meta = json.loads(rok.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
        hrs = _pack_duration_hours(meta)
        sec = hrs * 3600.0
        nf = int(meta.get("num_frames", 0))
        nc = int(meta.get("num_cameras") or 0)
        if nc == 0:
            vdir = rok.parent / "videos"
            if vdir.exists():
                nc = sum(1 for d in vdir.iterdir() if d.is_dir())
        cam_key = str(nc) if nc > 0 else "unknown"
        bc = by_cams.setdefault(cam_key, {"packs": 0, "duration_hours": 0.0, "frames": 0})
        bc["packs"] += 1
        bc["duration_hours"] += hrs
        bc["frames"] += nf
        tot_hours += hrs
        tot_sec += sec
        tot_frames += nf
        packs.append({
            "pack_name": rok.parent.name,
            "num_cameras": nc,
            "station_id": meta.get("station_id", "-"),
            "num_frames": nf,
            "duration_sec": round(sec, 2),
            "duration_hours": round(hrs, 5),
            "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mtime_val)),
        })

    for v in by_cams.values():
        v["duration_hours"] = round(v["duration_hours"], 5)

    return {
        "pack_count": len(packs),
        "total_frames": tot_frames,
        "total_duration_sec": round(tot_sec, 2),
        "total_duration_min": round(tot_sec / 60.0, 2),
        "total_duration_hours": round(tot_hours, 5),
        "by_cameras": by_cams,
        "free_disk_gb": round(free_gb, 2),
        "recent_packs": packs[:50],
    }


def _render_dashboard_html() -> bytes:
    summary = _collect_summary()
    free_gb = summary["free_disk_gb"]
    packs = summary["recent_packs"]
    tot_hours = summary["total_duration_hours"]
    tot_min = summary["total_duration_min"]
    rows = []
    for p in packs:
        cam_str = f"{p['num_cameras']}视角" if p["num_cameras"] > 0 else "-"
        rows.append(
            f"<tr>"
            f"<td><code>{html_lib.escape(p['pack_name'])}</code></td>"
            f"<td>{cam_str}</td>"
            f"<td>{html_lib.escape(str(p['station_id']))}</td>"
            f"<td>{p['num_frames']}</td>"
            f"<td>{p['duration_hours']:.3f} h ({p['duration_sec']/60.0:.1f} min)</td>"
            f"<td>{html_lib.escape(p['mtime'])}</td>"
            f"</tr>"
        )
    if not rows:
        rows.append('<tr><td colspan="6" style="text-align:center;color:#8b949e;padding:24px;">等待工作机上传成品包...</td></tr>')

    urls = " / ".join(f"<code>http://{ip}:{_PORT}</code>" for ip in _lan_ips())
    incoming_cnt = len(list((_OUT_DIR / "_incoming").glob("*_tmp"))) if (_OUT_DIR / "_incoming").exists() else 0
    doc = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta http-equiv="refresh" content="10">
<title>墙面交付 局域网汇总接收服务</title>
<style>
  body {{ font-family:-apple-system,'Microsoft YaHei',sans-serif; background:#0f1419; color:#e6edf3; margin:20px 24px; }}
  h1 {{ font-size:20px; margin:0 0 12px 0; }}
  .kpis {{ display:grid; grid-template-columns:repeat(4, minmax(150px, 1fr)); gap:10px; margin-bottom:14px; }}
  .kpi {{ background:#161d26; border:1px solid #263241; border-radius:8px; padding:12px 14px; }}
  .lbl {{ color:#8b949e; font-size:12px; }}
  .val {{ font-size:20px; font-weight:700; margin-top:4px; }}
  .info {{ background:#161d26; border:1px solid #263241; border-radius:8px; padding:10px 14px; margin-bottom:14px; font-size:13px; }}
  code {{ color:#79c0ff; }}
  table {{ width:100%; border-collapse:collapse; background:#161d26; border:1px solid #263241; border-radius:8px; overflow:hidden; }}
  th, td {{ padding:9px 12px; border-bottom:1px solid #263241; text-align:left; font-size:13px; }}
  th {{ background:#1d2632; color:#8b949e; }}
</style></head><body>
<h1>墙面交付 局域网汇总接收服务（每 10 秒自动刷新）</h1>
<div class="info"><b>局域网接收地址：</b>{urls} &nbsp;|&nbsp; <b>接收目录：</b><code>{html_lib.escape(str(_OUT_DIR.resolve()))}</code> &nbsp;|&nbsp; <b>保护阈值：</b>≥ {_MIN_FREE_GB:.0f} GB</div>
<div class="kpis">
  <div class="kpi"><div class="lbl">已收成品包</div><div class="val">{summary['pack_count']} 包</div></div>
  <div class="kpi"><div class="lbl">总录制时长（单视频 1×）</div><div class="val">{tot_hours:.2f} h ({tot_min:.0f} min)</div></div>
  <div class="kpi"><div class="lbl">正在接收</div><div class="val">{incoming_cnt} 包</div></div>
  <div class="kpi"><div class="lbl">剩余磁盘空间</div><div class="val">{free_gb:.1f} GB</div></div>
</div>
<table>
  <thead><tr><th>成品包名</th><th>视角数</th><th>墙号</th><th>帧数</th><th>单视频时长</th><th>接收完成时间</th></tr></thead>
  <tbody>{''.join(rows)}</tbody>
</table>
</body></html>"""
    return doc.encode("utf-8")


class CollectorHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return

    def _send_json(self, code: int, obj: dict) -> None:
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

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
        self.send_header("WWW-Authenticate", 'Basic realm="kelan-collector"')
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/healthz":
            body = b"ok"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if not self._check_auth():
            return
        if parsed.path == "/api/summary":
            self._send_json(200, _collect_summary())
            return
        if parsed.path == "/api/check":
            qs = parse_qs(parsed.query)
            pack_name = (qs.get("pack") or [""])[0].strip()
            if not _valid_pack_name(pack_name):
                self._send_json(400, {"ok": False, "error": "Invalid pack name"})
                return
            final_dir = _OUT_DIR / pack_name
            tmp_dir = _OUT_DIR / "_incoming" / f"{pack_name}_tmp"
            complete = (final_dir / "READY.ok").exists()
            existing: dict[str, int] = {}
            if not complete and tmp_dir.exists():
                for p in tmp_dir.rglob("*"):
                    if p.is_file() and not p.name.endswith(".part"):
                        rel = p.relative_to(tmp_dir).as_posix()
                        existing[rel] = p.stat().st_size
            self._send_json(200, {
                "pack_name": pack_name,
                "exists": final_dir.exists() or tmp_dir.exists(),
                "complete": complete,
                "existing": existing,
                "free_disk_gb": round(_free_disk_gb(_OUT_DIR), 2),
            })
            return
        if parsed.path in ("/", "/index.html"):
            body = _render_dashboard_html()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self._send_json(404, {"ok": False, "error": "Not found"})

    def do_PUT(self) -> None:
        if not self._check_auth():
            self.close_connection = True
            return
        parsed = urlparse(self.path)
        prefix = "/api/upload/"
        if not parsed.path.startswith(prefix):
            self.close_connection = True
            self._send_json(404, {"ok": False, "error": "Not found"})
            return
        rest = unquote(parsed.path[len(prefix):])
        if "/" not in rest:
            self.close_connection = True
            self._send_json(400, {"ok": False, "error": "Expected /api/upload/<pack>/<rel_path>"})
            return
        pack_name, raw_rel = rest.split("/", 1)
        rel_path = _sanitize_rel_path(raw_rel)
        if not _valid_pack_name(pack_name) or rel_path is None:
            self.close_connection = True
            self._send_json(400, {"ok": False, "error": "Invalid pack_name or rel_path"})
            return

        free_gb = _free_disk_gb(_OUT_DIR)
        if free_gb < _MIN_FREE_GB:
            self.close_connection = True
            self._send_json(507, {"ok": False, "error": f"Insufficient disk space: {free_gb:.1f} GB < {_MIN_FREE_GB:.1f} GB"})
            return

        cl_header = self.headers.get("Content-Length")
        if cl_header is None:
            self.close_connection = True
            self._send_json(411, {"ok": False, "error": "Content-Length required"})
            return
        try:
            total_bytes = int(cl_header)
        except ValueError:
            self.close_connection = True
            self._send_json(400, {"ok": False, "error": "Invalid Content-Length"})
            return
        if total_bytes < 0:
            self.close_connection = True
            self._send_json(400, {"ok": False, "error": "Negative Content-Length"})
            return

        expected_sha = self.headers.get("X-File-SHA256", "").strip().lower()
        target_path = _OUT_DIR / "_incoming" / f"{pack_name}_tmp" / rel_path
        target_path.parent.mkdir(parents=True, exist_ok=True)
        part_path = target_path.with_name(target_path.name + f".{threading.get_ident()}.part")

        hasher = hashlib.sha256()
        received = 0
        try:
            with part_path.open("wb") as out_f:
                remaining = total_bytes
                while remaining > 0:
                    chunk = self.rfile.read(min(_CHUNK_SIZE, remaining))
                    if not chunk:
                        break
                    out_f.write(chunk)
                    hasher.update(chunk)
                    received += len(chunk)
                    remaining -= len(chunk)
            if received != total_bytes:
                part_path.unlink(missing_ok=True)
                self.close_connection = True
                self._send_json(400, {"ok": False, "error": f"Short upload: {received} != {total_bytes}"})
                return
            actual_sha = hasher.hexdigest()
            if expected_sha and not hmac.compare_digest(actual_sha, expected_sha):
                part_path.unlink(missing_ok=True)
                self.close_connection = True
                self._send_json(400, {"ok": False, "error": f"SHA-256 mismatch: {actual_sha} != {expected_sha}"})
                return
            _safe_replace(part_path, target_path)
            self._send_json(200, {"ok": True, "bytes": received, "sha256": actual_sha})
        except Exception as e:
            part_path.unlink(missing_ok=True)
            self.close_connection = True
            self._send_json(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})

    def do_POST(self) -> None:
        if not self._check_auth():
            return
        parsed = urlparse(self.path)
        prefix = "/api/commit/"
        if not parsed.path.startswith(prefix):
            self._send_json(404, {"ok": False, "error": "Not found"})
            return
        pack_name = unquote(parsed.path[len(prefix):]).strip()
        if not _valid_pack_name(pack_name):
            self._send_json(400, {"ok": False, "error": "Invalid pack name"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            self._send_json(400, {"ok": False, "error": "Invalid JSON body"})
            return

        files = body.get("files")
        if not isinstance(files, list) or not files:
            self._send_json(400, {"ok": False, "error": "Manifest 'files' list required"})
            return

        final_dir = _OUT_DIR / pack_name
        tmp_dir = _OUT_DIR / "_incoming" / f"{pack_name}_tmp"
        with _LOCK:
            if (final_dir / "READY.ok").exists():
                if tmp_dir.exists():
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                self._send_json(200, {"ok": True, "pack_name": pack_name, "already_complete": True})
                return
            if not tmp_dir.exists():
                self._send_json(400, {"ok": False, "error": f"Staging folder missing: {tmp_dir.name}"})
                return
            has_ready_ok = False
            for item in files:
                rel = _sanitize_rel_path(str(item.get("rel_path", "")))
                if rel is None:
                    self._send_json(400, {"ok": False, "error": f"Invalid manifest rel_path: {item}"})
                    return
                if rel == "READY.ok":
                    has_ready_ok = True
                fp = tmp_dir / rel
                if not fp.exists():
                    self._send_json(400, {"ok": False, "error": f"Missing uploaded file: {rel}"})
                    return
                exp_size = int(item.get("size", -1))
                act_size = fp.stat().st_size
                if exp_size >= 0 and act_size != exp_size:
                    self._send_json(400, {"ok": False, "error": f"Size mismatch for {rel}: {act_size} != {exp_size}"})
                    return
            if not has_ready_ok or not (tmp_dir / "READY.ok").exists():
                self._send_json(400, {"ok": False, "error": "Manifest must include READY.ok"})
                return
            _safe_commit_dir(tmp_dir, final_dir)
            print(f"[COLLECTED] {pack_name} ({len(files)} files) | free={_free_disk_gb(_OUT_DIR):.1f} GB", flush=True)
        self._send_json(200, {"ok": True, "pack_name": pack_name})


def main() -> None:
    global _OUT_DIR, _AUTH_USER, _AUTH_PASS, _MIN_FREE_GB, _PORT
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--out-dir", type=Path, default=Path("collected_packs"))
    parser.add_argument("--auth-user", type=str, default=os.environ.get("COLLECTOR_USER", "kelan"))
    parser.add_argument("--auth-pass", type=str, default=os.environ.get("COLLECTOR_PASS", "kelan@123"))
    parser.add_argument("--min-free-gb", type=float, default=30.0)
    args = parser.parse_args()

    _OUT_DIR = args.out_dir.resolve()
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    _AUTH_USER = args.auth_user
    _AUTH_PASS = args.auth_pass
    _MIN_FREE_GB = float(args.min_free_gb)
    _PORT = int(args.port)

    server = ThreadingHTTPServer((args.host, args.port), CollectorHandler)
    ips = _lan_ips()
    print("=" * 64)
    print("  墙面交付 局域网自动汇总接收服务已启动")
    print(f"  接收目录: {_OUT_DIR}  (当前剩余 {_free_disk_gb(_OUT_DIR):.1f} GB | 最低保护阈值 {_MIN_FREE_GB:.0f} GB)")
    print(f"  认证账号: {_AUTH_USER} / (已启用 Basic Auth)")
    for ip in ips:
        print(f"  汇总上传地址 (填入工作机 machine_config.json 的 upload_target): http://{ip}:{args.port}")
    if os.name == "nt":
        print("  [提示] 首次启动如弹出 Windows 防火墙提示，请勾选“允许访问”以放行 8766 端口。")
    else:
        print("  [提示] 请确保系统防火墙已放行 8766/tcp 端口。")
    print("=" * 64, flush=True)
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
        print("\nCollector server stopped.")


if __name__ == "__main__":
    main()
