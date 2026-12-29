#!/usr/bin/env python3
"""Zero-dependency External-HDD Storage Hub & Auto-Routing LAN Collector.

Designed for the company PC holding `F:\\数据\\仿真`:
  - 乳胶漆喷涂    -> spray
  - 腻子打磨      -> sanding
  - 腻子喷涂收刮  -> putty_spray

Features:
  1. Incremental recursive scan with persistent cache (`hub_scan_cache.json`).
  2. Supports mixed legacy 6-camera packs AND new 3-camera packs (plus merged multi-episode
     datasets & raw `ep_*_DONE` folders). Always excludes depth maps from RGB camera count.
  3. Exact 1x single-video duration (`num_frames / fps`) AND exact per-pack camera-multiplied
     duration (`hours_1x * num_cameras` — 6-cam x6, 3-cam x3).
  4. SHA-256 deduplication for single-episode packs.
  5. Safe unplugged-drive handling (keeps last valid tally if F:\\ is temporarily offline).
  6. Background HTTPS/HTTP reporter to VPS monitor (`POST /api/storage_report`, Basic Auth).
  7. Built-in LAN HTTP Collector on `:8766` (compatible with worker_daemon.py `upload_target`)
     that automatically routes incoming packs (`spray_*` / `sand_*` / `putty_*`) into the
     matching robot subfolder and immediately triggers a fast rescan + VPS report.
  8. Auto-refreshing (10s) local status dashboard at `GET /`.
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
import subprocess
import threading
import time
import traceback
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

_CHUNK_SIZE = 1024 * 1024
_PACK_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SKIP_DIR_NAMES = {"_incoming", ".git", "$RECYCLE.BIN", "System Volume Information", "videos", "data", "__pycache__"}
_INVALID_LAN_PREFIXES = ("127.", "169.254.", "198.18.", "0.")
_VIRTUAL_ADAPTER_KEYWORDS = (
    "vethernet", "hyper-v", "wsl", "vmware", "virtualbox", "vbox",
    "docker", "virtual", "loopback", "clash", "mihomo", "meta",
    "wintun", "wireguard", "zerotier", "tailscale", "sangfor", "tap-", "tun",
)
_IPV4_RE = re.compile(r"\b(\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})\b")

_ROBOT_LABELS = {
    "spray": "喷涂机器人",
    "sanding": "打磨机器人",
    "putty_spray": "喷涂+刮腻子一体机",
}
_DEFAULT_ROBOT_FOLDERS = {
    "spray": "乳胶漆喷涂",
    "sanding": "腻子打磨",
    "putty_spray": "腻子喷涂收刮",
}


def _ipv4_key(ip: str) -> tuple[int, int, int, int]:
    try:
        parts = [int(x) for x in ip.split(".")]
        if len(parts) == 4 and all(0 <= x <= 255 for x in parts):
            return (parts[0], parts[1], parts[2], parts[3])
    except Exception:
        pass
    return (999, 999, 999, 999)


def _is_valid_lan_ip(ip: str) -> bool:
    return bool(ip) and not ip.startswith(_INVALID_LAN_PREFIXES) and _ipv4_key(ip) != (999, 999, 999, 999)


def _detect_lan_ips() -> list[str]:
    ips: set[str] = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = str(info[4][0])
            if _is_valid_lan_ip(ip):
                ips.add(ip)
    except Exception:
        pass
    outbound_ip = ""
    for probe in ("223.5.5.5", "114.114.114.114"):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.settimeout(0.5)
            try:
                s.connect((probe, 80))
                cand = str(s.getsockname()[0])
                if _is_valid_lan_ip(cand):
                    outbound_ip = cand
                    ips.add(cand)
                    break
            finally:
                s.close()
        except Exception:
            continue
    virt_ips: set[str] = set()
    if os.name == "nt":
        try:
            raw = subprocess.check_output(
                ["ipconfig"],
                stderr=subprocess.DEVNULL,
                timeout=3,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            try:
                txt = raw.decode("mbcs")
            except Exception:
                txt = raw.decode("utf-8", errors="replace")
            cur_virt = False
            for line in txt.splitlines():
                st = line.strip()
                if not st:
                    continue
                if not line[:1].isspace() and st.endswith(":"):
                    low = st.lower()
                    cur_virt = any(k in low for k in _VIRTUAL_ADAPTER_KEYWORDS)
                    continue
                if "ipv4" in st.lower() and ":" in st:
                    for m in _IPV4_RE.findall(st.split(":", 1)[1]):
                        if _is_valid_lan_ip(m):
                            if cur_virt:
                                virt_ips.add(m)
                            else:
                                ips.add(m)
        except Exception:
            pass
    else:
        try:
            raw_addr = subprocess.check_output(
                ["ip", "-j", "-4", "addr", "show"],
                stderr=subprocess.DEVNULL,
                timeout=3,
            )
            addr_items = json.loads(raw_addr.decode("utf-8", errors="replace"))
            default_dev = ""
            try:
                raw_route = subprocess.check_output(
                    ["ip", "-j", "-4", "route", "show", "default"],
                    stderr=subprocess.DEVNULL,
                    timeout=3,
                )
                routes = json.loads(raw_route.decode("utf-8", errors="replace"))
                if isinstance(routes, list) and routes:
                    default_dev = str(routes[0].get("dev") or "")
            except Exception:
                pass
            if isinstance(addr_items, list):
                for iface in addr_items:
                    ifname = str(iface.get("ifname") or "")
                    low_if = ifname.lower()
                    is_virt = low_if == "lo" or any(
                        low_if.startswith(p)
                        for p in ("docker", "br-", "veth", "virbr", "tun", "tap", "wg", "tailscale", "zt", "clash", "mihomo")
                    ) or any(k in low_if for k in _VIRTUAL_ADAPTER_KEYWORDS)
                    for ainfo in iface.get("addr_info") or []:
                        if ainfo.get("family") != "inet":
                            continue
                        cand = str(ainfo.get("local") or "")
                        if _is_valid_lan_ip(cand):
                            if is_virt:
                                virt_ips.add(cand)
                            else:
                                ips.add(cand)
                                if not outbound_ip and default_dev and ifname == default_dev:
                                    outbound_ip = cand
        except Exception:
            pass
    filtered = [ip for ip in ips if ip not in virt_ips] or list(ips)
    if not filtered:
        return ["127.0.0.1"]

    def _rank(ip: str) -> tuple[int, int, int, tuple[int, int, int, int]]:
        not_out = 0 if (outbound_ip and ip == outbound_ip) else 1
        dot1 = 1 if ip.endswith(".1") else 0
        sub = 0 if ip.startswith("172.17.") else (1 if ip.startswith(("192.168.", "10.", "172.")) else 2)
        return (not_out, dot1, sub, _ipv4_key(ip))

    return sorted(set(filtered), key=_rank)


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


def _atomic_write_json(path: Path, obj: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    for _ in range(6):
        try:
            os.replace(tmp, path)
            return
        except (PermissionError, OSError):
            time.sleep(0.05)
    try:
        shutil.copy2(tmp, path)
        tmp.unlink(missing_ok=True)
    except OSError:
        pass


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
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        shutil.rmtree(dst, ignore_errors=True)
    last_err: Exception | None = None
    for _ in range(max(1, retries)):
        try:
            src.rename(dst)
            return
        except (PermissionError, OSError) as e:
            last_err = e
            time.sleep(0.3)
    shutil.copytree(src, dst, dirs_exist_ok=True)
    if not dst.exists():
        raise RuntimeError(f"Failed to commit {src} -> {dst}: {last_err}")
    shutil.rmtree(src, ignore_errors=True)


def _dir_size_bytes(path: Path) -> int:
    total = 0
    for r, _dirs, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(r, fn))
            except OSError:
                pass
    return total


def _safe_read_json(path: Path) -> dict:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _detect_robot_key(
    rel_parts: tuple[str, ...],
    robot_folders: dict[str, str],
    ready: dict,
    ep_meta: dict,
    pack_name: str,
) -> str:
    if rel_parts:
        top = rel_parts[0].strip()
        for rkey, folder in robot_folders.items():
            if top == folder:
                return rkey
    blob = " ".join([
        str(ready.get("robot_type") or ""),
        str(ready.get("robot_id") or ""),
        str(ep_meta.get("robot_type") or ""),
        str(ep_meta.get("robot_id") or ""),
        str(ep_meta.get("robot_name") or ""),
        pack_name,
        "/".join(rel_parts),
    ]).lower()
    if any(k in blob for k in ("putty", "腻子", "收刮", "刮腻子", "dualblade", "dual_blade", "combo")):
        return "putty_spray"
    if any(k in blob for k in ("sand", "grind", "polish", "打磨", "tripledisc", "triple_disc")):
        return "sanding"
    if any(k in blob for k in ("spray", "paint", "喷涂", "乳胶漆", "p320")):
        return "spray"
    return "spray"


def _route_robot_key_for_pack_name(pack_name: str) -> str:
    low = pack_name.lower()
    if any(k in low for k in ("putty", "dualblade", "dual_blade", "combo")):
        return "putty_spray"
    if any(k in low for k in ("sand", "grind", "tripledisc", "triple_disc")):
        return "sanding"
    return "spray"


def _detect_num_cameras(pack_dir: Path, info: dict, ready: dict, ep_meta: dict) -> int:
    # 1. LeRobot v3 meta/info.json features (exclude depth maps!)
    feats = info.get("features")
    if isinstance(feats, dict):
        rgb_cams = 0
        for k, v in feats.items():
            if not str(k).startswith("observation.images."):
                continue
            if "depth" in str(k).lower():
                continue
            if isinstance(v, dict):
                vi = v.get("video_info") or v.get("info") or {}
                if isinstance(vi, dict) and vi.get("video.is_depth_map") is True:
                    continue
            rgb_cams += 1
        if rgb_cams > 0:
            return rgb_cams
    # 2. READY.ok explicit count
    try:
        nc = int(ready.get("num_cameras") or 0)
        if nc > 0:
            return nc
    except Exception:
        pass
    # 3. episode_meta.json camera list (exclude depth maps!)
    cams = ep_meta.get("cameras")
    if isinstance(cams, list) and cams:
        non_depth = [c for c in cams if "depth" not in str(c).lower()]
        if non_depth:
            return len(non_depth)
    # 4. Inspect videos/ directory
    vdir = pack_dir / "videos"
    if vdir.is_dir():
        try:
            subdirs = [d for d in vdir.iterdir() if d.is_dir() and "depth" not in d.name.lower()]
            if subdirs:
                return len(subdirs)
            mp4s = [f for f in vdir.iterdir() if f.is_file() and f.suffix.lower() == ".mp4" and "depth" not in f.name.lower()]
            if mp4s:
                return len(mp4s)
        except OSError:
            pass
    # 5. Safe fallback by hours_mode
    return 3 if ep_meta.get("hours_mode") == "sim_1x" else 6


def _parse_pack_entry(
    pack_dir: Path,
    rel_path: str,
    rel_parts: tuple[str, ...],
    robot_folders: dict[str, str],
    mtime_ns: int,
    measure_size: bool = False,
) -> dict:
    ready_f = pack_dir / "READY.ok"
    info_f = pack_dir / "meta" / "info.json"
    ep_meta_f = pack_dir / "episode_meta.json"

    ready = _safe_read_json(ready_f) if ready_f.is_file() else {}
    # Fast path for modern *_v3 packs: READY.ok already has every field we need (1 file open vs 16 on USB HDD!)
    r_nf = int(ready.get("num_frames") or 0)
    r_fps = float(ready.get("fps") or 0.0)
    r_nc = int(ready.get("num_cameras") or 0)
    r_sha = str(ready.get("state_sha256") or "").strip()
    if r_nf > 0 and r_fps > 0 and r_nc > 0 and r_sha:
        info = {}
        ep_meta = {}
        fps = r_fps
        num_frames = r_nf
        num_cameras = r_nc
        episodes = 1
        dur_sec = num_frames / fps
        sha = r_sha
        station_id = str(ready.get("station_id") or "-").strip()
    else:
        info = _safe_read_json(info_f) if info_f.is_file() else {}
        ep_meta = _safe_read_json(ep_meta_f) if ep_meta_f.is_file() else {}
        fps = float(info.get("fps") or ready.get("fps") or ep_meta.get("fps") or 30.0)
        if fps <= 0:
            fps = 30.0
        num_frames = int(info.get("total_frames") or ready.get("num_frames") or ep_meta.get("num_frames") or 0)
        num_cameras = _detect_num_cameras(pack_dir, info, ready, ep_meta)
        episodes = max(1, int(info.get("total_episodes") or 1))

        # True 1x single-video duration (NEVER treat legacy camera_hours directly as 1x!)
        if num_frames > 0:
            dur_sec = num_frames / fps
        elif ready.get("duration_sec") is not None:
            dur_sec = float(ready["duration_sec"])
        elif ep_meta.get("duration_sec") is not None:
            dur_sec = float(ep_meta["duration_sec"])
        elif ep_meta.get("sim_hours") is not None:
            dur_sec = float(ep_meta["sim_hours"]) * 3600.0
        elif ready.get("duration_hours") is not None:
            dur_sec = float(ready["duration_hours"]) * 3600.0
        elif ep_meta.get("duration_hours") is not None:
            dur_sec = float(ep_meta["duration_hours"]) * 3600.0
        elif ep_meta.get("camera_hours") is not None:
            if ep_meta.get("hours_mode") == "sim_1x":
                dur_sec = float(ep_meta["camera_hours"]) * 3600.0
            else:
                dur_sec = float(ep_meta["camera_hours"]) * 3600.0 / max(1, num_cameras)
        else:
            dur_sec = 0.0

        sha = str(ready.get("state_sha256") or ep_meta.get("state_sha256") or "").strip()
        station_id = str(ready.get("station_id") or ep_meta.get("station_id") or "-").strip()

    robot_key = _detect_robot_key(rel_parts, robot_folders, ready, ep_meta, pack_dir.name)
    size_bytes = _dir_size_bytes(pack_dir) if measure_size else 0
    if ready_f.is_file():
        layout = "ready_v3"
        try:
            pack_mtime = ready_f.stat().st_mtime
        except OSError:
            pack_mtime = time.time()
    elif info_f.is_file():
        layout = "lerobot_v3"
        try:
            pack_mtime = info_f.stat().st_mtime
        except OSError:
            pack_mtime = time.time()
    else:
        layout = "ep_done"
        try:
            pack_mtime = ep_meta_f.stat().st_mtime
        except OSError:
            pack_mtime = time.time()

    return {
        "rel_path": rel_path,
        "pack_name": pack_dir.name,
        "robot_key": robot_key,
        "station_id": station_id,
        "layout": layout,
        "episodes": episodes,
        "num_cameras": int(num_cameras),
        "num_frames": int(num_frames),
        "fps": fps,
        "duration_sec": round(dur_sec, 3),
        "hours_1x": dur_sec / 3600.0,
        "hours_cam": (dur_sec / 3600.0) * int(num_cameras),
        "state_sha256": sha,
        "size_bytes": int(size_bytes),
        "pack_mtime": float(pack_mtime),
        "meta_mtime_ns": int(mtime_ns),
    }


def _meta_signature_ns(pack_dir: Path) -> int:
    sig = 0
    for cand in (pack_dir / "READY.ok", pack_dir / "meta" / "info.json", pack_dir / "episode_meta.json"):
        try:
            st = cand.stat()
            sig ^= (st.st_mtime_ns & 0xFFFFFFFFFFFFFFFF)
            sig ^= ((st.st_size & 0xFFFFFFFF) << 1)
        except OSError:
            pass
    return sig


def _default_hub_id() -> str:
    host = "".join(ch for ch in socket.gethostname() if ch.isalnum() or ch in "-_") or "HUB"
    return f"HUB-{host}"


class StorageScanner:
    def __init__(self, cfg: dict, cache_path: Path) -> None:
        self.hub_id = str(cfg.get("hub_id") or _default_hub_id())
        self.root_dir = Path(str(cfg.get("root_dir") or r"F:\数据\仿真"))
        rf = cfg.get("robot_folders") or {}
        self.robot_folders: dict[str, str] = {
            "spray": str(rf.get("spray") or _DEFAULT_ROBOT_FOLDERS["spray"]),
            "sanding": str(rf.get("sanding") or _DEFAULT_ROBOT_FOLDERS["sanding"]),
            "putty_spray": str(rf.get("putty_spray") or _DEFAULT_ROBOT_FOLDERS["putty_spray"]),
        }
        self.cache_path = cache_path
        self.drive_cache_path = self.root_dir / "_hub_scan_cache.json"
        self._lock = threading.Lock()
        self._cache: dict[str, dict] = {}
        self._last_summary: dict = self._empty_summary(disk_online=False, disk_error="尚未完成首次扫描")
        self._load_cache()
        if self._cache:
            try:
                f_gb, t_gb = 0.0, 0.0
                if self.root_dir.is_dir():
                    try:
                        du = shutil.disk_usage(self.root_dir)
                        f_gb = du.free / (1024 ** 3)
                        t_gb = du.total / (1024 ** 3)
                    except OSError:
                        pass
                self._last_summary = self._summarize_entries(list(self._cache.values()), f_gb, t_gb, 0)
            except Exception:
                pass

    def _load_cache(self) -> None:
        # Prefer the cache with the MOST entries between local folder & on-drive _hub_scan_cache.json
        best_entries: dict[str, dict] = {}
        for cp in (self.cache_path, self.drive_cache_path):
            if not cp.is_file():
                continue
            data = _safe_read_json(cp)
            entries = data.get("entries")
            if isinstance(entries, dict) and len(entries) > len(best_entries):
                best_entries = entries
        if best_entries:
            self._cache = best_entries
            print(f"[CACHE] Loaded {len(best_entries)} cached pack entries.", flush=True)

    def _save_cache(self) -> None:
        with self._lock:
            payload = {"version": 1, "root_dir": str(self.root_dir), "entries": dict(self._cache)}
        for cp in (self.cache_path, self.drive_cache_path):
            try:
                if cp == self.drive_cache_path and not self.root_dir.is_dir():
                    continue
                _atomic_write_json(cp, payload)
            except Exception:
                pass

    def _empty_summary(self, disk_online: bool, disk_error: str = "") -> dict:
        by_robot = {
            k: {
                "label": _ROBOT_LABELS[k],
                "folder": self.robot_folders[k],
                "packs": 0,
                "episodes": 0,
                "hours_1x": 0.0,
                "hours_cam": 0.0,
                "frames": 0,
                "size_gb": 0.0,
                "by_cameras": {},
            }
            for k in ("spray", "sanding", "putty_spray")
        }
        return {
            "hub_id": self.hub_id,
            "root_dir": str(self.root_dir),
            "disk_online": disk_online,
            "disk_error": disk_error,
            "free_disk_gb": 0.0,
            "total_disk_gb": 0.0,
            "scanned_ts": 0.0,
            "scan_ms": 0,
            "total_packs": 0,
            "total_episodes": 0,
            "duplicates_skipped": 0,
            "total_frames": 0,
            "total_size_gb": 0.0,
            "total_hours_1x": 0.0,
            "total_hours_cam": 0.0,
            "by_cameras": {},
            "by_robot": by_robot,
            "recent_packs": [],
        }

    def get_summary(self) -> dict:
        with self._lock:
            return json.loads(json.dumps(self._last_summary))

    def _summarize_entries(self, found_entries: list[dict], free_gb: float, total_gb: float, dt_ms: int) -> dict:
        # Deduplicate single-episode packs by non-empty state_sha256
        seen_sha: set[str] = set()
        unique_entries: list[dict] = []
        dup_skipped = 0
        for e in sorted(found_entries, key=lambda x: (float(x.get("pack_mtime", 0)), str(x.get("rel_path", "")))):
            sha = str(e.get("state_sha256") or "")
            if int(e.get("episodes", 1)) == 1 and sha:
                if sha in seen_sha:
                    dup_skipped += 1
                    continue
                seen_sha.add(sha)
            unique_entries.append(e)

        by_cameras: dict[str, dict] = {}
        by_robot: dict[str, dict] = {
            k: {
                "label": _ROBOT_LABELS[k],
                "folder": self.robot_folders[k],
                "packs": 0,
                "episodes": 0,
                "hours_1x": 0.0,
                "hours_cam": 0.0,
                "frames": 0,
                "size_bytes": 0,
                "by_cameras": {},
            }
            for k in ("spray", "sanding", "putty_spray")
        }

        tot_eps = 0
        tot_frames = 0
        tot_bytes = 0
        tot_h1 = 0.0
        tot_hc = 0.0

        for e in unique_entries:
            nc_key = str(int(e.get("num_cameras", 0)))
            rk = str(e.get("robot_key") or "spray")
            if rk not in by_robot:
                rk = "spray"
            eps = int(e.get("episodes", 1))
            nf = int(e.get("num_frames", 0))
            sz = int(e.get("size_bytes", 0))
            h1 = float(e.get("hours_1x", 0.0))
            hc = float(e.get("hours_cam", 0.0))

            tot_eps += eps
            tot_frames += nf
            tot_bytes += sz
            tot_h1 += h1
            tot_hc += hc

            bc = by_cameras.setdefault(nc_key, {"packs": 0, "episodes": 0, "hours_1x": 0.0, "hours_cam": 0.0, "frames": 0})
            bc["packs"] += 1
            bc["episodes"] += eps
            bc["hours_1x"] += h1
            bc["hours_cam"] += hc
            bc["frames"] += nf

            rb = by_robot[rk]
            rb["packs"] += 1
            rb["episodes"] += eps
            rb["hours_1x"] += h1
            rb["hours_cam"] += hc
            rb["frames"] += nf
            rb["size_bytes"] += sz
            rbc = rb["by_cameras"].setdefault(nc_key, {"packs": 0, "episodes": 0, "hours_1x": 0.0, "hours_cam": 0.0, "frames": 0})
            rbc["packs"] += 1
            rbc["episodes"] += eps
            rbc["hours_1x"] += h1
            rbc["hours_cam"] += hc
            rbc["frames"] += nf

        for v in by_cameras.values():
            v["hours_1x"] = round(v["hours_1x"], 5)
            v["hours_cam"] = round(v["hours_cam"], 5)
        for rb in by_robot.values():
            rb["hours_1x"] = round(rb["hours_1x"], 5)
            rb["hours_cam"] = round(rb["hours_cam"], 5)
            rb["size_gb"] = round(rb.pop("size_bytes") / (1024 ** 3), 3)
            for rv in rb["by_cameras"].values():
                rv["hours_1x"] = round(rv["hours_1x"], 5)
                rv["hours_cam"] = round(rv["hours_cam"], 5)

        recent = sorted(unique_entries, key=lambda x: float(x.get("pack_mtime", 0)), reverse=True)[:30]
        recent_out = [
            {
                "pack_name": e["pack_name"],
                "rel_path": e["rel_path"],
                "robot_key": e["robot_key"],
                "robot_label": _ROBOT_LABELS.get(e["robot_key"], e["robot_key"]),
                "station_id": e["station_id"],
                "layout": e["layout"],
                "episodes": e["episodes"],
                "num_cameras": e["num_cameras"],
                "num_frames": e["num_frames"],
                "hours_1x": round(float(e["hours_1x"]), 5),
                "hours_cam": round(float(e["hours_cam"]), 5),
                "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(float(e["pack_mtime"]))),
            }
            for e in recent
        ]

        return {
            "hub_id": self.hub_id,
            "root_dir": str(self.root_dir),
            "disk_online": True,
            "disk_error": "",
            "free_disk_gb": round(free_gb, 2),
            "total_disk_gb": round(total_gb, 2),
            "scanned_ts": time.time(),
            "scan_ms": dt_ms,
            "total_packs": len(unique_entries),
            "total_episodes": tot_eps,
            "duplicates_skipped": dup_skipped,
            "total_frames": tot_frames,
            "total_size_gb": round(tot_bytes / (1024 ** 3), 3),
            "total_hours_1x": round(tot_h1, 5),
            "total_hours_cam": round(tot_hc, 5),
            "by_cameras": dict(sorted(by_cameras.items(), key=lambda x: int(x[0]) if x[0].isdigit() else 99)),
            "by_robot": by_robot,
            "recent_packs": recent_out,
        }

    def register_pack_fast(self, pack_dir: Path) -> bool:
        """O(1) incremental registration right after /api/commit/ (avoids 14s USB HDD full scan)."""
        try:
            rel_p = pack_dir.relative_to(self.root_dir)
            rel_str = rel_p.as_posix()
            sig = _meta_signature_ns(pack_dir)
            entry = _parse_pack_entry(pack_dir, rel_str, rel_p.parts, self.robot_folders, sig)
            entry["version_tag"] = 2
            with self._lock:
                self._cache[rel_str] = entry
                prev_free = float(self._last_summary.get("free_disk_gb") or 0.0)
                prev_tot = float(self._last_summary.get("total_disk_gb") or 0.0)
                entries_list = list(self._cache.values())
                self._last_summary = self._summarize_entries(entries_list, prev_free, prev_tot, 1)
            return True
        except Exception as exc:
            print(f"[FAST_REG_ERR] {pack_dir.name}: {type(exc).__name__}: {exc}", flush=True)
            return False

    def scan_once(self) -> dict:
        t0 = time.perf_counter()
        if not self.root_dir.exists() or not self.root_dir.is_dir():
            with self._lock:
                # Keep last known valid tally when external HDD is temporarily unplugged!
                s = json.loads(json.dumps(self._last_summary))
                s["disk_online"] = False
                s["disk_error"] = f"目录不存在或存储盘未挂载: {self.root_dir}"
                s["scanned_ts"] = time.time()
                self._last_summary = s
                return json.loads(json.dumps(s))

        try:
            du = shutil.disk_usage(self.root_dir)
            free_gb = du.free / (1024 ** 3)
            total_gb = du.total / (1024 ** 3)
        except OSError as e:
            with self._lock:
                s = json.loads(json.dumps(self._last_summary))
                s["disk_online"] = False
                s["disk_error"] = f"磁盘读取异常: {e}"
                s["scanned_ts"] = time.time()
                self._last_summary = s
                return json.loads(json.dumps(s))

        new_cache: dict[str, dict] = {}
        found_entries: list[dict] = []
        cache_dirty = False
        newly_parsed = 0
        with self._lock:
            prev_cache = dict(self._cache)

        def _walk_dir(dir_path: Path) -> None:
            nonlocal cache_dirty, newly_parsed
            try:
                with os.scandir(dir_path) as it:
                    entries = sorted(it, key=lambda e: e.name)
            except OSError as exc:
                print(f"[SCAN_SKIP] {dir_path}: {type(exc).__name__}: {exc}", flush=True)
                return
            for de in entries:
                name = de.name
                if name in _SKIP_DIR_NAMES or name.startswith(("_stage_", "_hub_scan_cache")) or name.endswith("_tmp"):
                    continue
                try:
                    if not de.is_dir(follow_symlinks=False):
                        continue
                except OSError:
                    continue
                cur = Path(de.path)
                rel_p = cur.relative_to(self.root_dir)
                rel_str = rel_p.as_posix()
                cached = prev_cache.get(rel_str)
                # ZERO-SEEK FAST PATH: immutable ready_v3 pack already in cache -> no stat/open inside dir!
                if (
                    cached
                    and cached.get("version_tag") == 2
                    and cached.get("layout") == "ready_v3"
                    and int(cached.get("num_frames") or 0) > 0
                ):
                    new_cache[rel_str] = cached
                    found_entries.append(cached)
                    continue

                is_pack = (
                    (cur / "READY.ok").is_file()
                    or (cur / "meta" / "info.json").is_file()
                    or ((cur / "episode_meta.json").is_file() and (cur / "videos").is_dir())
                )
                if not is_pack:
                    _walk_dir(cur)
                    continue

                sig = _meta_signature_ns(cur)
                if cached and int(cached.get("meta_mtime_ns", -1)) == sig and cached.get("version_tag") == 2:
                    entry = cached
                else:
                    try:
                        entry = _parse_pack_entry(cur, rel_str, rel_p.parts, self.robot_folders, sig, measure_size=False)
                        entry["version_tag"] = 2
                        cache_dirty = True
                        newly_parsed += 1
                        if newly_parsed % 200 == 0:
                            el = time.perf_counter() - t0
                            print(f"[SCAN] progress: {len(found_entries) + 1} packs ({newly_parsed} new, {el:.1f}s)...", flush=True)
                            with self._lock:
                                self._cache[rel_str] = entry
                            self._save_cache()
                    except Exception as exc:
                        print(f"[SCAN_SKIP] {rel_str}: {type(exc).__name__}: {exc}", flush=True)
                        if cached:
                            entry = cached
                        else:
                            continue
                new_cache[rel_str] = entry
                found_entries.append(entry)

        _walk_dir(self.root_dir)

        if len(new_cache) != len(self._cache):
            cache_dirty = True

        dt_ms = int(round((time.perf_counter() - t0) * 1000.0))
        summary = self._summarize_entries(found_entries, free_gb, total_gb, dt_ms)
        with self._lock:
            self._cache = new_cache
            self._last_summary = summary
        if cache_dirty:
            self._save_cache()
        return json.loads(json.dumps(summary))


class HubState:
    def __init__(self, scanner: StorageScanner, cfg: dict) -> None:
        self.scanner = scanner
        self.monitor_url = str(cfg.get("monitor_url") or "").strip().rstrip("/")
        self.monitor_user = str(cfg.get("monitor_user") or "kelan")
        self.monitor_pass = str(cfg.get("monitor_pass") or "kelan@123")
        self.auth_user = str(cfg.get("auth_user") or "kelan")
        self.auth_pass = str(cfg.get("auth_pass") or "kelan@123")
        self.port = int(cfg.get("listen_port") or 8766)
        self.min_free_gb = float(cfg.get("min_free_gb") or 30.0)
        self.scan_interval = max(30.0, float(cfg.get("scan_interval_sec") or 60.0))
        self.report_interval = max(5.0, float(cfg.get("report_interval_sec") or 15.0))
        self.last_report_ts = 0.0
        self.last_report_ok = False
        self.last_report_error = ""
        self.rescan_event = threading.Event()
        self.report_event = threading.Event()
        self.initial_scan_done = threading.Event()
        if len(scanner._cache) > 0:
            self.initial_scan_done.set()
        self.upload_lock = threading.Lock()

    def target_dir_for_pack(self, pack_name: str) -> Path:
        rkey = _route_robot_key_for_pack_name(pack_name)
        folder = self.scanner.robot_folders.get(rkey, _DEFAULT_ROBOT_FOLDERS["spray"])
        return self.scanner.root_dir / folder / pack_name

    def incoming_dir_for_pack(self, pack_name: str) -> Path:
        return self.scanner.root_dir / "_incoming" / f"{pack_name}_tmp"

    def push_report_once(self) -> bool:
        if not self.monitor_url:
            return False
        summary = self.scanner.get_summary()
        # Keep payload compact for VPS heartbeat
        payload = dict(summary)
        payload["recent_packs"] = summary.get("recent_packs", [])[:10]
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.monitor_user:
            tok = base64.b64encode(f"{self.monitor_user}:{self.monitor_pass}".encode("utf-8")).decode("ascii")
            headers["Authorization"] = f"Basic {tok}"
        candidates = [self.monitor_url]
        if self.monitor_url.lower().startswith("https://"):
            candidates.append("http://" + self.monitor_url[8:])
        last_err = ""
        for base in candidates:
            try:
                req = urllib.request.Request(f"{base}/api/storage_report", data=data, headers=headers, method="POST")
                with urllib.request.urlopen(req, timeout=8.0) as resp:
                    if 200 <= resp.status < 300:
                        self.last_report_ts = time.time()
                        self.last_report_ok = True
                        self.last_report_error = ""
                        return True
                    last_err = f"HTTP {resp.status}"
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
        self.last_report_ts = time.time()
        self.last_report_ok = False
        self.last_report_error = last_err[:200]
        return False


_HUB: HubState | None = None


def _render_hub_html(hub: HubState) -> bytes:
    s = hub.scanner.get_summary()
    ips = _detect_lan_ips()
    lan_urls = " / ".join(f"<code>http://{ip}:{hub.port}</code>" for ip in ips[:3])
    disk_badge = '<span class="badge ok">硬盘在线</span>' if s["disk_online"] else f'<span class="badge err">硬盘离线</span>'
    sync_age = f"{max(0, int(time.time() - hub.last_report_ts))}s 前" if hub.last_report_ts > 0 else "等待首次上报"
    sync_badge = (
        f'<span class="badge ok">已同步至总控 · {sync_age}</span>'
        if hub.last_report_ok
        else f'<span class="badge warn">同步异常: {html_lib.escape(hub.last_report_error or "等待")}</span>'
    )
    cam_parts = []
    for ck, cv in s.get("by_cameras", {}).items():
        cam_parts.append(f"{ck}路: <b>{cv['hours_1x']:.2f}h</b> ({cv['packs']}包 · 折视角 {cv['hours_cam']:.2f}h)")
    cam_line = " &nbsp;|&nbsp; ".join(cam_parts) or "暂无成品包"

    robot_rows = []
    for rk in ("spray", "sanding", "putty_spray"):
        rb = s["by_robot"][rk]
        c_mix = " / ".join(f"{ck}路:{cv['packs']}包" for ck, cv in sorted(rb.get("by_cameras", {}).items())) or "-"
        robot_rows.append(
            f"<tr>"
            f"<td><b>{html_lib.escape(rb['label'])}</b></td>"
            f"<td><code>{html_lib.escape(rb['folder'])}</code></td>"
            f"<td>{rb['packs']} 包 ({rb['episodes']} 集)</td>"
            f"<td>{html_lib.escape(c_mix)}</td>"
            f"<td><b>{rb['hours_1x']:.3f} h</b></td>"
            f"<td><b>{rb['hours_cam']:.3f} h</b></td>"
            f"<td>{rb['size_gb']:.2f} GB</td>"
            f"</tr>"
        )

    pack_rows = []
    for p in s.get("recent_packs", []):
        pack_rows.append(
            f"<tr>"
            f"<td><code>{html_lib.escape(p['pack_name'])}</code></td>"
            f"<td>{html_lib.escape(p['robot_label'])}</td>"
            f"<td>{p['num_cameras']}路</td>"
            f"<td>{html_lib.escape(str(p['station_id']))}</td>"
            f"<td>{p['num_frames']:,}</td>"
            f"<td>{p['hours_1x']:.3f} h</td>"
            f"<td>{p['hours_cam']:.3f} h</td>"
            f"<td>{html_lib.escape(p['mtime'])}</td>"
            f"</tr>"
        )
    if not pack_rows:
        pack_rows.append('<tr><td colspan="8" style="text-align:center;color:#8b949e;padding:24px;">暂未扫描到数据包</td></tr>')

    disk_err_html = f'<div style="color:#f85149;margin-top:6px;font-size:12px;">⚠ {html_lib.escape(s["disk_error"])}</div>' if s.get("disk_error") else ""
    doc = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta http-equiv="refresh" content="10">
<title>墙面交付 硬盘汇总与上报服务</title>
<style>
  body {{ font-family:-apple-system,'Microsoft YaHei',sans-serif; background:#0f1419; color:#e6edf3; margin:20px 24px; }}
  .top {{ display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:10px; margin-bottom:12px; }}
  h1 {{ font-size:20px; margin:0; }}
  .info {{ background:#161d26; border:1px solid #263241; border-radius:8px; padding:12px 14px; margin-bottom:14px; font-size:13px; line-height:1.7; }}
  .kpis {{ display:grid; grid-template-columns:repeat(4, minmax(150px, 1fr)); gap:10px; margin-bottom:14px; }}
  .kpi {{ background:#161d26; border:1px solid #263241; border-radius:8px; padding:12px 14px; }}
  .lbl {{ color:#8b949e; font-size:12px; }}
  .val {{ font-size:21px; font-weight:700; margin-top:4px; }}
  .sub {{ color:#8b949e; font-size:11px; margin-top:4px; }}
  .badge {{ padding:2px 9px; border-radius:10px; font-size:12px; font-weight:600; display:inline-block; }}
  .ok {{ background:#123d28; color:#3fb950; }} .warn {{ background:#4a3512; color:#f2cc60; }} .err {{ background:#4a1919; color:#f85149; }}
  code {{ color:#79c0ff; }}
  h2 {{ font-size:14px; color:#8b949e; margin:16px 0 8px; }}
  table {{ width:100%; border-collapse:collapse; background:#161d26; border:1px solid #263241; border-radius:8px; overflow:hidden; }}
  th, td {{ padding:8px 11px; border-bottom:1px solid #263241; text-align:left; font-size:13px; }}
  th {{ background:#1d2632; color:#8b949e; }}
</style></head><body>
<div class="top">
  <h1>💾 墙面交付 移动硬盘权威汇总与上报服务（每 10 秒刷新）</h1>
  <div style="display:flex;gap:8px;">{disk_badge}{sync_badge}</div>
</div>
<div class="info">
  <div><b>权威扫描目录：</b><code>{html_lib.escape(s['root_dir'])}</code> &nbsp;|&nbsp; <b>剩余空间：</b>{s['free_disk_gb']:.1f} / {s['total_disk_gb']:.1f} GB &nbsp;|&nbsp; <b>上次扫描耗时：</b>{s['scan_ms']} ms</div>
  <div><b>VPS 总控地址：</b><code>{html_lib.escape(hub.monitor_url or '未配置')}</code> &nbsp;|&nbsp; <b>局域网自动接收地址：</b>{lan_urls}</div>
  <div><b>视角明细：</b>{cam_line}</div>
  {disk_err_html}
</div>
<div class="kpis">
  <div class="kpi"><div class="lbl">总实录时长（1× 权威基准）</div><div class="val">{s['total_hours_1x']:.2f} h</div><div class="sub">{s['total_hours_1x']*60:.0f} 分钟</div></div>
  <div class="kpi"><div class="lbl">总视角时长（3路×3 / 6路×6）</div><div class="val">{s['total_hours_cam']:.2f} h</div><div class="sub">逐包按真实视角数精确计算</div></div>
  <div class="kpi"><div class="lbl">唯一成品包 / 总集数</div><div class="val">{s['total_packs']} 包</div><div class="sub">{s['total_episodes']} 集 · 跳过重复 {s['duplicates_skipped']} 包</div></div>
  <div class="kpi"><div class="lbl">总数据占用</div><div class="val">{s['total_size_gb']:.2f} GB</div><div class="sub">累计 {s['total_frames']:,} 帧</div></div>
</div>
<h2>一、按机器人目录汇总</h2>
<table>
  <thead><tr><th>机器人</th><th>硬盘子目录</th><th>包数 / 集数</th><th>视角分布</th><th>实录时长 (1×)</th><th>视角时长 (倍率)</th><th>占用空间</th></tr></thead>
  <tbody>{''.join(robot_rows)}</tbody>
</table>
<h2>二、最近入库成品包（最多 30 条）</h2>
<table>
  <thead><tr><th>包名</th><th>机器人</th><th>视角</th><th>墙号</th><th>帧数</th><th>实录 (1×)</th><th>视角时长</th><th>时间</th></tr></thead>
  <tbody>{''.join(pack_rows)}</tbody>
</table>
</body></html>"""
    return doc.encode("utf-8")


class HubHTTPHandler(BaseHTTPRequestHandler):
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
        assert _HUB is not None
        if not _HUB.auth_user:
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
        if hmac.compare_digest(user, _HUB.auth_user) and hmac.compare_digest(pwd, _HUB.auth_pass):
            return True
        self._send_unauthorized()
        return False

    def _send_unauthorized(self) -> None:
        body = b"Unauthorized"
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="kelan-storage-hub"')
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        assert _HUB is not None
        parsed = urlparse(self.path)
        if parsed.path == "/healthz":
            body = b"ok"
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if parsed.path in ("/", "/index.html"):
            body = _render_hub_html(_HUB)
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if not self._check_auth():
            return
        if parsed.path == "/api/summary":
            self._send_json(200, _HUB.scanner.get_summary())
            return
        if parsed.path == "/api/check":
            qs = parse_qs(parsed.query)
            pack_name = (qs.get("pack") or [""])[0].strip()
            if not _valid_pack_name(pack_name):
                self._send_json(400, {"ok": False, "error": "Invalid pack name"})
                return
            if not _HUB.scanner.root_dir.exists() or not _HUB.scanner.root_dir.is_dir():
                self._send_json(503, {"ok": False, "error": f"Storage root offline: {_HUB.scanner.root_dir}"})
                return
            final_dir = _HUB.target_dir_for_pack(pack_name)
            tmp_dir = _HUB.incoming_dir_for_pack(pack_name)
            complete = (final_dir / "READY.ok").exists()
            existing: dict[str, int] = {}
            if not complete and tmp_dir.exists():
                for p in tmp_dir.rglob("*"):
                    if p.is_file() and not p.name.endswith(".part"):
                        existing[p.relative_to(tmp_dir).as_posix()] = p.stat().st_size
            free_gb = shutil.disk_usage(_HUB.scanner.root_dir).free / (1024 ** 3)
            self._send_json(200, {
                "pack_name": pack_name,
                "target_folder": final_dir.parent.name,
                "exists": final_dir.exists() or tmp_dir.exists(),
                "complete": complete,
                "existing": existing,
                "free_disk_gb": round(free_gb, 2),
            })
            return
        self._send_json(404, {"ok": False, "error": "Not found"})

    def do_PUT(self) -> None:
        assert _HUB is not None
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
        if not _HUB.scanner.root_dir.exists() or not _HUB.scanner.root_dir.is_dir():
            self.close_connection = True
            self._send_json(503, {"ok": False, "error": f"Storage root offline: {_HUB.scanner.root_dir}"})
            return
        free_gb = shutil.disk_usage(_HUB.scanner.root_dir).free / (1024 ** 3)
        if free_gb < _HUB.min_free_gb:
            self.close_connection = True
            self._send_json(507, {"ok": False, "error": f"Insufficient disk space: {free_gb:.1f} GB < {_HUB.min_free_gb:.1f} GB"})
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
        target_path = _HUB.incoming_dir_for_pack(pack_name) / rel_path
        target_path.parent.mkdir(parents=True, exist_ok=True)
        part_path = target_path.with_name(f"{target_path.name}.{threading.get_ident()}.part")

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
                self._send_json(400, {"ok": False, "error": "SHA-256 mismatch"})
                return
            _safe_replace(part_path, target_path)
            self._send_json(200, {"ok": True, "bytes": received, "sha256": actual_sha})
        except Exception as e:
            part_path.unlink(missing_ok=True)
            self.close_connection = True
            self._send_json(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})

    def do_POST(self) -> None:
        assert _HUB is not None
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
        final_dir = _HUB.target_dir_for_pack(pack_name)
        tmp_dir = _HUB.incoming_dir_for_pack(pack_name)
        with _HUB.upload_lock:
            if (final_dir / "READY.ok").exists():
                if tmp_dir.exists():
                    shutil.rmtree(tmp_dir, ignore_errors=True)
                self._send_json(200, {"ok": True, "pack_name": pack_name, "already_complete": True, "target_folder": final_dir.parent.name})
                return
            if not tmp_dir.exists():
                self._send_json(400, {"ok": False, "error": "Staging folder missing"})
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
                exp_sz = int(item.get("size", -1))
                if exp_sz >= 0 and fp.stat().st_size != exp_sz:
                    self._send_json(400, {"ok": False, "error": f"Size mismatch for {rel}"})
                    return
            if not has_ready_ok or not (tmp_dir / "READY.ok").exists():
                self._send_json(400, {"ok": False, "error": "Manifest must include READY.ok"})
                return
            final_dir.parent.mkdir(parents=True, exist_ok=True)
            _safe_commit_dir(tmp_dir, final_dir)
            print(f"[COLLECTED] {pack_name} -> {final_dir.parent.name}/ ({len(files)} files)", flush=True)
        # O(1) incremental registration so dashboard hours update in seconds without thrashing USB HDD
        _HUB.scanner.register_pack_fast(final_dir)
        _HUB.report_event.set()
        self._send_json(200, {"ok": True, "pack_name": pack_name, "target_folder": final_dir.parent.name})


def _scan_loop(hub: HubState) -> None:
    """Dedicated resilient disk scanner thread (never blocks VPS reporting)."""
    last_scan = 0.0
    while True:
        try:
            now = time.time()
            if (last_scan == 0.0) or hub.rescan_event.is_set() or (now - last_scan >= hub.scan_interval):
                hub.rescan_event.clear()
                s = hub.scanner.scan_once()
                last_scan = time.time()
                if s.get("disk_online") and int(s.get("total_packs") or 0) > 0:
                    hub.initial_scan_done.set()
                hub.report_event.set()
                print(
                    f"[SCAN] online={s['disk_online']} | packs={s['total_packs']} (dup-{s['duplicates_skipped']}) "
                    f"| 1x={s['total_hours_1x']:.3f}h | cam={s['total_hours_cam']:.3f}h | {s['scan_ms']}ms",
                    flush=True,
                )
        except Exception as exc:
            last_scan = time.time()
            print(f"[SCAN_ERR] {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
        hub.rescan_event.wait(min(15.0, hub.scan_interval))


def _report_loop(hub: HubState) -> None:
    """Dedicated resilient VPS reporter thread (independent from slow USB HDD scans)."""
    last_report = 0.0
    while True:
        try:
            if hub.monitor_url and hub.initial_scan_done.is_set():
                now = time.time()
                fast_dirty = hub.report_event.is_set() and (now - last_report >= 5.0)
                if fast_dirty or (now - last_report >= hub.report_interval):
                    hub.report_event.clear()
                    ok = hub.push_report_once()
                    last_report = time.time()
                    print(f"[REPORT] -> {hub.monitor_url}/api/storage_report : {'OK' if ok else 'FAIL ' + hub.last_report_error}", flush=True)
        except Exception as exc:
            last_report = time.time()
            print(f"[REPORT_ERR] {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
        hub.report_event.wait(5.0)


def main() -> None:
    global _HUB
    base_dir = Path(__file__).resolve().parent
    default_cfg = base_dir / "hub_config.json"
    parser = argparse.ArgumentParser(description="墙面交付 移动硬盘权威汇总与上报服务")
    parser.add_argument("--config", type=Path, default=default_cfg)
    parser.add_argument("--root-dir", type=str, default="")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--monitor-url", type=str, default="")
    parser.add_argument("--once", action="store_true", help="Scan once, print summary JSON, optionally report, and exit")
    args = parser.parse_args()

    cfg = _safe_read_json(args.config) if args.config.is_file() else {}
    if args.root_dir:
        cfg["root_dir"] = args.root_dir
    if args.port:
        cfg["listen_port"] = args.port
    if args.monitor_url:
        cfg["monitor_url"] = args.monitor_url

    cache_path = args.config.resolve().parent / "hub_scan_cache.json"
    scanner = StorageScanner(cfg, cache_path)
    hub = HubState(scanner, cfg)
    _HUB = hub

    if args.once:
        s = scanner.scan_once()
        if hub.monitor_url:
            hub.push_report_once()
        print(json.dumps(s, ensure_ascii=False, indent=2))
        return

    print("=" * 66)
    print("  墙面交付 移动硬盘权威汇总与上报服务已启动")
    print(f"  权威扫描目录: {scanner.root_dir}")
    print(f"  子目录映射:   喷涂={scanner.robot_folders['spray']} | 打磨={scanner.robot_folders['sanding']} | 腻子一体={scanner.robot_folders['putty_spray']}")
    print(f"  VPS 总控上报: {hub.monitor_url or '未配置'}  (每 {hub.report_interval:.0f}s 自动同步)")
    for ip in _detect_lan_ips()[:3]:
        print(f"  本机统计看板 / 局域网自动接收地址: http://{ip}:{hub.port}")
    print("  [提示] 首次启动如弹出防火墙提示，请勾选“允许访问”以放行端口。")
    print("=" * 66, flush=True)

    t_scan = threading.Thread(target=_scan_loop, args=(hub,), daemon=True)
    t_scan.start()
    t_rep = threading.Thread(target=_report_loop, args=(hub,), daemon=True)
    t_rep.start()

    server = ThreadingHTTPServer(("0.0.0.0", hub.port), HubHTTPHandler)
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
        print("\nStorage Hub stopped.")


if __name__ == "__main__":
    main()
