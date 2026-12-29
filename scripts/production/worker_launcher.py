#!/usr/bin/env python3
"""Stdlib-only All-in-One Launcher & Safe Atomic Auto-Updater for Wall Delivery Workers.

Features:
  - Interactive 1 / 2 / 3 robot selector (spray / sander / putty_spray) with 5s auto-resume countdown
  - Preserves machine_config.json settings (pc_id, monitor_url, upload_target, etc.)
  - Strict whitelist + SHA-256 + backup atomic update applier (never touches output_data/, runtime/, machine_config.json)
  - Loops seamlessly on exit code 75 (EXIT_APPLY_UPDATE) and 76 (EXIT_RESTART)
  - Zero third-party dependencies (stdlib only)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

EXIT_APPLY_UPDATE = 75
EXIT_RESTART = 76

ROBOT_CHOICES: dict[str, dict[str, str]] = {
    "spray": {
        "num": "1",
        "key": "spray",
        "title": "喷涂机器人 (P320 Max · 乳胶漆喷涂 · 74面墙)",
        "profile": "configs/robots/p320_max_spray.yaml",
        "stations": "configs/approved_stations_3m2.json",
        "out_dir": "output_data/spray",
    },
    "sander": {
        "num": "2",
        "key": "sander",
        "title": "打磨机器人 (三盘打磨 · 腻子打磨 · 73面墙)",
        "profile": "configs/robots/robot_01_sander.yaml",
        "stations": "configs/approved_stations_sander_3m2.json",
        "out_dir": "output_data/sander",
    },
    "putty": {
        "num": "3",
        "key": "putty",
        "title": "喷涂+刮腻子一体机 (双刮刀+喷嘴 · 腻子喷涂收刮 · 73面墙)",
        "profile": "configs/robots/robot_03_putty_spray.yaml",
        "stations": "configs/approved_stations_putty_3m2.json",
        "out_dir": "output_data/putty",
    },
}

_ROBOT_ALIASES: dict[str, str] = {
    "1": "spray",
    "spray": "spray",
    "paint": "spray",
    "2": "sander",
    "sander": "sander",
    "sand": "sander",
    "sanding": "sander",
    "3": "putty",
    "putty": "putty",
    "putty_spray": "putty",
}

_ALLOWED_PREFIXES = ("scripts/", "configs/", "assets/")
_ALLOWED_EXACT = {"VERSION.json"}
_FORBIDDEN_PREFIXES = (
    "output_data/",
    "outputs/",
    "runtime/",
    "_updates/",
    "collected_packs/",
)
_FORBIDDEN_EXACT = {"machine_config.json"}


def is_safe_update_member(member_name: str) -> bool:
    """Strictly validate an archive member path for safe atomic hot-updates."""
    if not member_name or "\\" in member_name:
        return False
    norm = member_name.replace("\\", "/")
    if norm.startswith("/") or norm.endswith("/"):
        return False
    if ":" in norm:
        return False
    parts = norm.split("/")
    if any(p in ("", ".", "..") for p in parts):
        return False
    if norm in _FORBIDDEN_EXACT or any(norm.startswith(fp) for fp in _FORBIDDEN_PREFIXES):
        return False
    if norm in _ALLOWED_EXACT:
        return True
    return any(norm.startswith(ap) for ap in _ALLOWED_PREFIXES)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _read_version(pack_root: Path) -> str:
    for cand in (pack_root / "VERSION.json", pack_root / "scripts" / "production" / "VERSION.json"):
        if cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                ver = str(data.get("version") or "").strip()
                if ver:
                    return ver
            except Exception:
                pass
    return "dev"


def apply_pending_update(pack_root: Path) -> tuple[bool, str]:
    """Validate SHA-256 + whitelist, back up overwritten files, and atomically apply pending update."""
    updates_dir = pack_root / "_updates"
    pending_path = updates_dir / "pending_update.json"
    if not pending_path.is_file():
        return False, "No pending_update.json found"

    try:
        meta = json.loads(pending_path.read_text(encoding="utf-8"))
    except Exception as exc:
        pending_path.unlink(missing_ok=True)
        return False, f"Invalid pending_update.json: {exc}"

    version = str(meta.get("version") or "").strip()
    expected_sha = str(meta.get("sha256") or "").strip().lower()
    bundle_rel = str(meta.get("bundle_path") or "").strip()
    if not bundle_rel:
        pending_path.unlink(missing_ok=True)
        return False, "Missing bundle_path"
    bundle_path = Path(bundle_rel)
    if not bundle_path.is_absolute():
        bundle_path = pack_root / bundle_path
    if not bundle_path.is_file():
        pending_path.unlink(missing_ok=True)
        return False, f"Bundle missing: {bundle_path}"

    actual_sha = _sha256_file(bundle_path).lower()
    if not expected_sha or actual_sha != expected_sha:
        pending_path.unlink(missing_ok=True)
        return False, f"SHA-256 mismatch (expected {expected_sha[:12]}, got {actual_sha[:12]})"

    try:
        with zipfile.ZipFile(bundle_path, "r") as zf:
            bad = zf.testzip()
            if bad is not None:
                pending_path.unlink(missing_ok=True)
                return False, f"ZIP CRC failed at {bad}"
            members: list[zipfile.ZipInfo] = []
            for info in zf.infolist():
                if info.is_dir():
                    continue
                if not is_safe_update_member(info.filename):
                    pending_path.unlink(missing_ok=True)
                    return False, f"Rejected unsafe archive member: {info.filename}"
                members.append(info)
            if not members:
                pending_path.unlink(missing_ok=True)
                return False, "Empty update bundle"

            old_ver = _read_version(pack_root)
            ts_tag = time.strftime("%Y%m%d_%H%M%S", time.localtime())
            backup_dir = updates_dir / f"backup_{old_ver}_{ts_tag}"
            backup_dir.mkdir(parents=True, exist_ok=True)

            # Back up existing targets first
            backed_up: list[str] = []
            for info in members:
                rel = info.filename.replace("\\", "/")
                dst = pack_root / rel
                if dst.is_file():
                    bk = backup_dir / rel
                    bk.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(dst, bk)
                    backed_up.append(rel)

            # Extract atomically via .part + os.replace
            applied_files: list[str] = []
            try:
                for info in members:
                    rel = info.filename.replace("\\", "/")
                    dst = pack_root / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    part = dst.with_name(dst.name + ".upd_part")
                    with zf.open(info, "r") as src_f, part.open("wb") as out_f:
                        shutil.copyfileobj(src_f, out_f)
                    os.replace(part, dst)
                    if os.name != "nt" and rel.endswith(".sh"):
                        try:
                            os.chmod(dst, 0o755)
                        except OSError:
                            pass
                    applied_files.append(rel)
            except Exception as exc:
                # Roll back any files we backed up
                for rel in backed_up:
                    bk = backup_dir / rel
                    dst = pack_root / rel
                    if bk.is_file():
                        try:
                            shutil.copy2(bk, dst)
                        except OSError:
                            pass
                pending_path.unlink(missing_ok=True)
                return False, f"Apply failed (rolled back): {exc}"

            # Ensure root VERSION.json matches manifest version
            if version:
                ver_obj = {
                    "version": version,
                    "built_at": str(meta.get("built_at") or time.strftime("%Y-%m-%d %H:%M:%S")),
                    "notes": str(meta.get("notes") or ""),
                }
                _atomic_write_json(pack_root / "VERSION.json", ver_obj)

            # Prune old backups keeping only the 3 most recent
            backups = sorted((p for p in updates_dir.glob("backup_*") if p.is_dir()), key=lambda p: p.name)
            for stale in backups[:-3]:
                shutil.rmtree(stale, ignore_errors=True)

            _atomic_write_json(
                updates_dir / "last_applied.json",
                {
                    "from_version": old_ver,
                    "to_version": version or _read_version(pack_root),
                    "sha256": actual_sha,
                    "file_count": len(applied_files),
                    "backup_dir": str(backup_dir),
                    "applied_ts": time.time(),
                },
            )
            pending_path.unlink(missing_ok=True)
        # Remove bundle AFTER closing ZipFile handle (required on Windows)
        bundle_path.unlink(missing_ok=True)
        return True, (version or _read_version(pack_root))
    except Exception as exc:
        pending_path.unlink(missing_ok=True)
        return False, f"Update error: {exc}"


def _read_choice_with_timeout(default_num: str, timeout_s: float = 5.0) -> str:
    """Wait up to timeout_s for 1/2/3/Enter on interactive terminal; return default_num on timeout."""
    deadline = time.monotonic() + timeout_s
    if os.name == "nt":
        try:
            import msvcrt

            last_shown = -1
            while True:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    print("", flush=True)
                    return default_num
                sec = int(rem) + 1
                if sec != last_shown:
                    last_shown = sec
                    print(
                        f"\r  直接按回车或等待 {sec}s 自动继续上次选择 [{default_num}]（输入 1/2/3 切换）: ",
                        end="",
                        flush=True,
                    )
                if msvcrt.kbhit():
                    ch = msvcrt.getwch()
                    if ch in ("\r", "\n"):
                        print("", flush=True)
                        return default_num
                    if ch in ("1", "2", "3"):
                        print(ch, flush=True)
                        return ch
                time.sleep(0.05)
        except Exception:
            pass
    else:
        try:
            import select

            print(
                f"  {int(timeout_s)}s 内输入 1/2/3 切换机型，或直接回车继续 [{default_num}]: ",
                end="",
                flush=True,
            )
            rlist, _, _ = select.select([sys.stdin], [], [], timeout_s)
            if rlist:
                line = sys.stdin.readline().strip()
                if line in ("1", "2", "3"):
                    return line
            print("", flush=True)
            return default_num
        except Exception:
            pass
    return default_num


def _is_all_in_one_pack(pack_root: Path, mcfg: dict) -> bool:
    if mcfg.get("all_in_one") is True:
        return True
    present = sum(
        1
        for rel in (
            "assets/robots/P320_Max_mjcf",
            "assets/robots/Robot_01_TripleDisc_mjcf",
            "assets/robots/Robot_03_DualBlade_mjcf",
        )
        if (pack_root / rel).is_dir()
    )
    return present >= 2


def _consume_pending_robot_switch(pack_root: Path) -> str:
    """Read and remove _updates/pending_robot_switch.json if requested by worker_daemon."""
    sw_path = pack_root / "_updates" / "pending_robot_switch.json"
    if not sw_path.is_file():
        return ""
    try:
        obj = json.loads(sw_path.read_text(encoding="utf-8"))
        sw_key = _ROBOT_ALIASES.get(str(obj.get("robot_choice") or "").strip().lower(), "")
    except Exception:
        sw_key = ""
    finally:
        sw_path.unlink(missing_ok=True)
    return sw_key


def choose_robot(pack_root: Path, cli_robot: str = "", skip_menu: bool = False) -> dict:
    """Resolve robot choice (1/2/3) and persist into machine_config.json without touching other keys.
    On interactive manual launch in All-in-One mode, ALWAYS wait for explicit user input (no auto-countdown).
    """
    cfg_path = pack_root / "machine_config.json"
    mcfg: dict = {}
    if cfg_path.is_file():
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                mcfg = loaded
        except Exception:
            mcfg = {}

    all_in_one = _is_all_in_one_pack(pack_root, mcfg)
    saved_key = _ROBOT_ALIASES.get(str(mcfg.get("robot_choice") or "").strip().lower(), "")
    # Only infer from profile for single-robot packs; NEVER auto-infer on a fresh All-in-One pack!
    if not saved_key and not all_in_one:
        prof = str(mcfg.get("profile") or "").lower()
        if "putty" in prof:
            saved_key = "putty"
        elif "sander" in prof:
            saved_key = "sander"
        elif "spray" in prof or "p320" in prof:
            saved_key = "spray"

    chosen_key = ""
    if cli_robot:
        chosen_key = _ROBOT_ALIASES.get(cli_robot.strip().lower(), "")
        if not chosen_key:
            raise SystemExit(f"Unsupported --robot value: {cli_robot} (use 1/2/3 or spray/sander/putty)")
    elif not all_in_one:
        chosen_key = saved_key or "spray"
    elif skip_menu or not sys.stdin or not sys.stdin.isatty():
        chosen_key = saved_key or "spray"
    else:
        print("=" * 68)
        print(f"  墙面交付三合一全机型工作端  |  版本 v{_read_version(pack_root)}")
        print("=" * 68)
        for key in ("spray", "sander", "putty"):
            spec = ROBOT_CHOICES[key]
            mark = "  [上次选择]" if key == saved_key else ""
            print(f"    [{spec['num']}] {spec['title']}{mark}")
        print("-" * 68)
        if saved_key:
            default_num = ROBOT_CHOICES[saved_key]["num"]
            while not chosen_key:
                try:
                    raw = input(f"  请输入 1 / 2 / 3 切换机器人，或直接按回车继续上次选择 [{default_num}]: ").strip().lower()
                except EOFError:
                    chosen_key = saved_key
                    break
                if raw == "":
                    chosen_key = saved_key
                else:
                    chosen_key = _ROBOT_ALIASES.get(raw, "")
                    if not chosen_key:
                        print("  输入无效，请输入 1、2、3，或直接按回车。")
        else:
            while not chosen_key:
                try:
                    raw = input("  请输入数字 1 / 2 / 3 选择本机要运行的机器人: ").strip().lower()
                except EOFError:
                    chosen_key = "spray"
                    break
                chosen_key = _ROBOT_ALIASES.get(raw, "")
                if not chosen_key:
                    print("  输入无效，请输入 1、2 或 3。")

    spec = ROBOT_CHOICES[chosen_key]
    if all_in_one:
        mcfg["all_in_one"] = True
        mcfg["robot_choice"] = chosen_key
        mcfg["profile"] = spec["profile"]
        mcfg["approved_stations"] = spec["stations"]
        mcfg["out_dir"] = spec["out_dir"]
        _atomic_write_json(cfg_path, mcfg)
    return spec


def main() -> None:
    pack_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="墙面交付三合一启动器与 VPS 安全自动更新器")
    parser.add_argument("--robot", type=str, default="", help="1/2/3 or spray/sander/putty")
    parser.add_argument("--skip-menu", action="store_true", help="Skip interactive 1/2/3 menu")
    args, passthrough = parser.parse_known_args()

    # Apply any previously downloaded pending update before spawning worker_daemon
    pending_path = pack_root / "_updates" / "pending_update.json"
    if pending_path.is_file():
        ok, info = apply_pending_update(pack_root)
        if ok:
            print(f"[UPDATER] Applied pending update -> v{info}", flush=True)
        else:
            print(f"[UPDATER] Skipped pending update: {info}", flush=True)

    sw_key = _consume_pending_robot_switch(pack_root)
    eff_cli_robot = sw_key or args.robot
    eff_skip = bool(args.skip_menu or sw_key)
    spec = choose_robot(pack_root, cli_robot=eff_cli_robot, skip_menu=eff_skip)
    print(f"[LAUNCHER] 已选择: [{spec['num']}] {spec['title']}  (版本 v{_read_version(pack_root)})", flush=True)

    daemon_py = pack_root / "scripts" / "production" / "worker_daemon.py"
    first_run = True
    while True:
        cmd = [
            sys.executable,
            str(daemon_py),
            "--profile",
            str(pack_root / spec["profile"]),
            "--approved-stations",
            str(pack_root / spec["stations"]),
        ]
        # Respect explicit --out-dir in passthrough; otherwise isolate robot outputs in All-in-One mode
        has_out_dir = any(a == "--out-dir" or a.startswith("--out-dir=") for a in passthrough)
        if not has_out_dir:
            cfg_path = pack_root / "machine_config.json"
            cfg_obj = {}
            if cfg_path.is_file():
                try:
                    cfg_obj = json.loads(cfg_path.read_text(encoding="utf-8"))
                except Exception:
                    cfg_obj = {}
            if cfg_obj.get("out_dir"):
                cmd.extend(["--out-dir", str(pack_root / str(cfg_obj["out_dir"]))])
        cmd.extend(passthrough)

        env = dict(os.environ)
        env["KELAN_LAUNCHER"] = "1"
        env["KELAN_PACK_ROOT"] = str(pack_root)
        proc = subprocess.run(cmd, env=env)
        rc = proc.returncode

        if rc == EXIT_APPLY_UPDATE:
            print("[UPDATER] Worker drained cleanly. Applying VPS update bundle ...", flush=True)
            ok, info = apply_pending_update(pack_root)
            if ok:
                print(f"[UPDATER] Update applied successfully -> v{info}. Restarting launcher ...", flush=True)
                reexec_cmd = [
                    sys.executable,
                    str(pack_root / "scripts" / "production" / "worker_launcher.py"),
                    "--robot",
                    spec["key"],
                    "--skip-menu",
                    *passthrough,
                ]
                re_proc = subprocess.run(reexec_cmd, env=env)
                raise SystemExit(re_proc.returncode)
            print(f"[UPDATER] Update failed: {info}. Resuming current version ...", flush=True)
            first_run = False
            continue
        if rc == EXIT_RESTART:
            sw_key = _consume_pending_robot_switch(pack_root)
            if sw_key:
                spec = choose_robot(pack_root, cli_robot=sw_key, skip_menu=True)
                print(f"[LAUNCHER] Remote robot switch -> [{spec['num']}] {spec['title']}", flush=True)
            else:
                print("[LAUNCHER] Restart requested; relaunching worker_daemon ...", flush=True)
            first_run = False
            continue
        raise SystemExit(rc)


if __name__ == "__main__":
    main()
