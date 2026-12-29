#!/usr/bin/env python3
"""Build a lightweight zero-dependency portable package for the company PC
External-HDD Storage Hub & Auto-Routing LAN Collector.

Outputs:
  - dist/kelan_storage_hub/
  - dist/kelan_storage_hub.zip  (stdlib-only CPython 3.11 + scripts, ~15-20 MB)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIST_DIR = ROOT / "dist"
PACK_DIR = DIST_DIR / "kelan_storage_hub"
ZIP_PATH = DIST_DIR / "kelan_storage_hub.zip"

PYTHON_SKIP_DIRS = {"Doc", "tcl", "Tools", "test", "tests", "idlelib", "tkinter", "ensurepip", "__pycache__", "site-packages", "turtledemo", "venv"}


def _host_os() -> str:
    return "windows" if os.name == "nt" else "linux"


def _resolve_target_os(target_os: str) -> str:
    return _host_os() if target_os == "auto" else target_os


def _py_ver_dir() -> str:
    return f"python{sys.version_info.major}.{sys.version_info.minor}"


def _write_exec_sh(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")
    try:
        os.chmod(path, 0o755)
    except OSError:
        pass


def _copy_stdlib_python(dst_py: Path, target_os: str) -> bool:
    host_os = _host_os()
    if host_os != target_os:
        print(
            f"[1/4] WARNING: Cross-target build ({host_os} -> {target_os}); "
            "skipping incompatible CPython runtime copy. Launchers will fall back to host python3."
        )
        return False
    base = Path(sys.base_prefix)
    py_ver = _py_ver_dir()
    print(f"[1/4] Copying stdlib-only CPython runtime from {base} -> {dst_py}")

    def _ignore(directory: str, contents: list[str]) -> set[str]:
        rel = Path(directory).relative_to(base)
        ignored = set()
        for c in contents:
            p = Path(directory) / c
            if target_os == "windows":
                if rel == Path(".") and c in {"Doc", "tcl", "Tools", "include", "libs", "Scripts"}:
                    ignored.add(c)
                elif rel == Path("Lib") and c in PYTHON_SKIP_DIRS:
                    ignored.add(c)
            else:
                if rel == Path(".") and c in {"share", "include"}:
                    ignored.add(c)
                elif rel == Path("lib") / py_ver and c in PYTHON_SKIP_DIRS:
                    ignored.add(c)
            if c == "__pycache__" or (not p.is_dir() and c.endswith((".pyc", ".pyo"))):
                ignored.add(c)
        return ignored

    shutil.copytree(base, dst_py, symlinks=(target_os != "windows"), ignore=_ignore)
    if target_os == "windows":
        (dst_py / "Lib" / "site-packages").mkdir(parents=True, exist_ok=True)
    else:
        (dst_py / "lib" / py_ver / "site-packages").mkdir(parents=True, exist_ok=True)
    return True


def _write_pack_files(pack_dir: Path, target_os: str) -> None:
    print("[2/4] Copying storage_hub_server.py & count_total_duration.py ...")
    shutil.copy2(ROOT / "scripts" / "production" / "storage_hub_server.py", pack_dir / "storage_hub_server.py")
    shutil.copy2(ROOT / "scripts" / "production" / "count_total_duration.py", pack_dir / "count_total_duration.py")

    root_dir_default = r"F:\数据\仿真" if target_os == "windows" else "/data/wall_delivery"
    cfg = {
        "hub_id": "",
        "root_dir": root_dir_default,
        "robot_folders": {
            "spray": "乳胶漆喷涂",
            "sanding": "腻子打磨",
            "putty_spray": "腻子喷涂收刮",
        },
        "listen_port": 8766,
        "auth_user": "kelan",
        "auth_pass": "kelan@123",
        "min_free_gb": 30.0,
        "scan_interval_sec": 60,
        "report_interval_sec": 15,
        "monitor_url": "https://qiangmian.feiron.top",
        "monitor_user": "kelan",
        "monitor_pass": "kelan@123",
    }
    (pack_dir / "hub_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

    if target_os == "windows":
        print("[3/4] Writing hub_config.json, pure-ASCII .bat launchers & README ...")
        # Pure ASCII .bat launchers to avoid Windows cmd.exe UTF-8 line-swallowing bug
        bat_start = """@echo off
setlocal
set "ROOT=%~dp0"
set "PYTHONNOUSERSITE=1"
set "PYTHONHOME=%ROOT%runtime\\python"
set "PYTHONIOENCODING=utf-8"
"%ROOT%runtime\\python\\python.exe" "%ROOT%storage_hub_server.py" --config "%ROOT%hub_config.json"
pause
"""
        bat_open = """@echo off
start "" "http://127.0.0.1:8766/"
"""
        (pack_dir / "双击启动_硬盘汇总服务.bat").write_text(bat_start, encoding="ascii", newline="\r\n")
        (pack_dir / "查看本地统计页.bat").write_text(bat_open, encoding="ascii", newline="\r\n")

        readme = """================================================================
墙面交付 移动硬盘权威汇总与总控上报服务（公司汇总机专用）
================================================================

【默认配置（hub_config.json，可直接记事本修改）】
  - 扫描根目录：F:\\数据\\仿真
  - 机器人子目录：
      乳胶漆喷涂    -> 喷涂机器人
      腻子打磨      -> 打磨机器人
      腻子喷涂收刮  -> 喷涂+刮腻子一体机
  - 总控上报地址：https://qiangmian.feiron.top（账号 kelan / 密码 kelan@123）
  - 局域网接收端口：8766（自动分拣到上述 3 个对应子目录）

【使用方法】
  1. 确认移动硬盘已挂载为 F:\\（且存在 F:\\数据\\仿真 目录）。
  2. 解压本包到任意目录（例如 D:\\kelan_storage_hub），双击：
     “双击启动_硬盘汇总服务.bat”
  3. 保持黑框开着即可（可最小化）：
     - 每 20 秒增量扫描 F:\\数据\\仿真（兼容老 6 路与新 3 路混合数据，自动排除深度图、按 state_sha256 去重）
     - 每 15 秒将真实总时长（1× 实录时长 + 逐包按真实视角数精确折算的倍率时长 + 三机型分类）上报到 VPS 总控
     - 总控界面（https://qiangmian.feiron.top）会自动以本服务统计的总时间为权威基准！
  4. 双击“查看本地统计页.bat”可打开本机统计看板（http://127.0.0.1:8766）。
  5. （可选）局域网工作机的 machine_config.json 中将 "upload_target" 填为黑框里显示的 http://<公司电脑IP>:8766，
     完成后会自动上传并按机型前缀分拣到对应子目录，无需人工拷贝。

【移动硬盘拔插保护】
  - 若 F:\\ 临时断开或未插好，服务不会把总控时长清零，而是保留上次有效统计并提示“硬盘离线”，重插后自动恢复。
"""
        (pack_dir / "README_使用说明.txt").write_text(readme, encoding="utf-8", newline="\r\n")
    else:
        print("[3/4] Writing hub_config.json, executable .sh launchers & README ...")
        sh_start = """#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -x "$ROOT/runtime/python/bin/python3" ]; then
  PY="$ROOT/runtime/python/bin/python3"
  export PYTHONNOUSERSITE=1
  export PYTHONHOME="$ROOT/runtime/python"
elif command -v python3 >/dev/null 2>&1; then
  PY="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
  PY="$(command -v python)"
else
  echo "Error: Python 3.11+ not found." >&2
  exit 1
fi
export PYTHONIOENCODING=utf-8
exec "$PY" "$ROOT/storage_hub_server.py" --config "$ROOT/hub_config.json" "$@"
"""
        sh_open = """#!/usr/bin/env bash
set -euo pipefail
URL="http://127.0.0.1:8766/"
if command -v xdg-open >/dev/null 2>&1; then
  xdg-open "$URL" >/dev/null 2>&1 &
else
  echo "Storage Hub dashboard: $URL"
fi
"""
        _write_exec_sh(pack_dir / "start_storage_hub.sh", sh_start)
        _write_exec_sh(pack_dir / "open_dashboard.sh", sh_open)

        readme = """================================================================
墙面交付 权威汇总与总控上报服务（Linux 汇总机专用）
================================================================

【默认配置（hub_config.json，可直接编辑修改）】
  - 扫描根目录：/data/wall_delivery
  - 机器人子目录：
      乳胶漆喷涂    -> 喷涂机器人
      腻子打磨      -> 打磨机器人
      腻子喷涂收刮  -> 喷涂+刮腻子一体机
  - 总控上报地址：https://qiangmian.feiron.top（账号 kelan / 密码 kelan@123）
  - 局域网接收端口：8766（自动分拣到上述 3 个对应子目录）

【使用方法】
  1. 解压本包：
       tar -xzf kelan_storage_hub_linux.tar.gz && cd kelan_storage_hub_linux
  2. 修改 hub_config.json 中的 "root_dir" 为实际数据盘挂载路径（默认 /data/wall_delivery）。
  3. 启动汇总服务：
       ./start_storage_hub.sh
  4. 打开本机统计页：
       ./open_dashboard.sh
     或浏览器访问 http://127.0.0.1:8766。
  5. 局域网工作机将 machine_config.json 中的 "upload_target" 填为 http://<本机IP>:8766 即可自动上传并分拣。
"""
        (pack_dir / "README_使用说明.txt").write_text(readme, encoding="utf-8", newline="\n")


def _build_zip(pack_dir: Path, out_zip: Path, arc_root: str) -> None:
    print(f"[4/4] Zipping {pack_dir} -> {out_zip}")
    if out_zip.exists():
        out_zip.unlink()
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(pack_dir.rglob("*")):
            if p.is_file():
                arc = Path(arc_root) / p.relative_to(pack_dir)
                zf.write(p, arc.as_posix())
    with zipfile.ZipFile(out_zip, "r") as zchk:
        bad = zchk.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP CRC failed on: {bad}")
    sz_mb = out_zip.stat().st_size / (1024 * 1024)
    print("\n=== STORAGE HUB PACK READY (windows) ===")
    print(f"  Folder: {pack_dir}")
    print(f"  ZIP:    {out_zip} ({sz_mb:.1f} MB)")


def _build_tar_gz(pack_dir: Path, out_tar: Path, arc_root: str) -> None:
    print(f"[4/4] Archiving {pack_dir} -> {out_tar}")
    if out_tar.exists():
        out_tar.unlink()
    with tarfile.open(out_tar, "w:gz", compresslevel=6) as tf:
        for p in sorted(pack_dir.rglob("*")):
            if not p.is_file() and not p.is_symlink():
                continue
            rel = p.relative_to(pack_dir)
            arcname = (Path(arc_root) / rel).as_posix()
            tinfo = tf.gettarinfo(str(p), arcname=arcname)
            rel_posix = rel.as_posix()
            if p.suffix == ".sh" or rel_posix.startswith("runtime/python/bin/"):
                if not p.is_symlink():
                    tinfo.mode = stat.S_IFREG | 0o755
            if p.is_symlink():
                tf.addfile(tinfo)
            else:
                with p.open("rb") as f:
                    tf.addfile(tinfo, f)
    sz_mb = out_tar.stat().st_size / (1024 * 1024)
    print("\n=== STORAGE HUB PACK READY (linux) ===")
    print(f"  Folder:  {pack_dir}")
    print(f"  Archive: {out_tar} ({sz_mb:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build portable Storage Hub package")
    parser.add_argument("--target-os", choices=["auto", "windows", "linux"], default="auto", help="Target OS package format (auto uses current OS)")
    args = parser.parse_args()

    target_os = _resolve_target_os(args.target_os)
    if target_os == "windows":
        pack_dir = PACK_DIR
        out_archive = ZIP_PATH
        arc_root = "kelan_storage_hub"
    else:
        pack_dir = DIST_DIR / "kelan_storage_hub_linux"
        out_archive = DIST_DIR / "kelan_storage_hub_linux.tar.gz"
        arc_root = "kelan_storage_hub_linux"

    if pack_dir.exists():
        shutil.rmtree(pack_dir)
    pack_dir.mkdir(parents=True, exist_ok=True)
    _copy_stdlib_python(pack_dir / "runtime" / "python", target_os)
    _write_pack_files(pack_dir, target_os)
    if target_os == "windows":
        _build_zip(pack_dir, out_archive, arc_root)
    else:
        _build_tar_gz(pack_dir, out_archive, arc_root)


if __name__ == "__main__":
    main()
