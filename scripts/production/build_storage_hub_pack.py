#!/usr/bin/env python3
"""Build a lightweight zero-dependency portable package for the company PC
External-HDD Storage Hub & Auto-Routing LAN Collector.

Outputs:
  - dist/kelan_storage_hub/
  - dist/kelan_storage_hub.zip  (stdlib-only CPython 3.11 + scripts, ~15-20 MB)
"""

from __future__ import annotations

import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DIST_DIR = ROOT / "dist"
PACK_DIR = DIST_DIR / "kelan_storage_hub"
ZIP_PATH = DIST_DIR / "kelan_storage_hub.zip"

PYTHON_SKIP_DIRS = {"Doc", "tcl", "Tools", "test", "tests", "idlelib", "tkinter", "ensurepip", "__pycache__", "site-packages", "turtledemo", "venv"}


def _copy_stdlib_python(dst_py: Path) -> None:
    base = Path(sys.base_prefix)
    print(f"[1/4] Copying stdlib-only CPython runtime from {base} -> {dst_py}")

    def _ignore(directory: str, contents: list[str]) -> set[str]:
        rel = Path(directory).relative_to(base)
        ignored = set()
        for c in contents:
            p = Path(directory) / c
            if rel == Path(".") and c in {"Doc", "tcl", "Tools", "include", "libs", "Scripts"}:
                ignored.add(c)
            elif rel == Path("Lib") and c in PYTHON_SKIP_DIRS:
                ignored.add(c)
            elif c == "__pycache__" or (not p.is_dir() and c.endswith((".pyc", ".pyo"))):
                ignored.add(c)
        return ignored

    shutil.copytree(base, dst_py, ignore=_ignore)
    (dst_py / "Lib" / "site-packages").mkdir(parents=True, exist_ok=True)


def _write_pack_files() -> None:
    print("[2/4] Copying storage_hub_server.py & count_total_duration.py ...")
    shutil.copy2(ROOT / "scripts" / "production" / "storage_hub_server.py", PACK_DIR / "storage_hub_server.py")
    shutil.copy2(ROOT / "scripts" / "production" / "count_total_duration.py", PACK_DIR / "count_total_duration.py")

    print("[3/4] Writing hub_config.json, pure-ASCII .bat launchers & README ...")
    cfg = {
        "hub_id": "",
        "root_dir": r"F:\数据\仿真",
        "robot_folders": {
            "spray": "乳胶漆喷涂",
            "sanding": "腻子打磨",
            "putty_spray": "腻子喷涂收刮",
        },
        "listen_port": 8766,
        "auth_user": "kelan",
        "auth_pass": "kelan@123",
        "min_free_gb": 30.0,
        "scan_interval_sec": 20,
        "report_interval_sec": 15,
        "monitor_url": "https://qiangmian.feiron.top",
        "monitor_user": "kelan",
        "monitor_pass": "kelan@123",
    }
    (PACK_DIR / "hub_config.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")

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
    (PACK_DIR / "双击启动_硬盘汇总服务.bat").write_text(bat_start, encoding="ascii", newline="\r\n")
    (PACK_DIR / "查看本地统计页.bat").write_text(bat_open, encoding="ascii", newline="\r\n")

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
    (PACK_DIR / "README_使用说明.txt").write_text(readme, encoding="utf-8", newline="\r\n")


def _build_zip() -> None:
    print(f"[4/4] Zipping {PACK_DIR} -> {ZIP_PATH}")
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in sorted(PACK_DIR.rglob("*")):
            if p.is_file():
                arc = Path("kelan_storage_hub") / p.relative_to(PACK_DIR)
                zf.write(p, arc.as_posix())
    with zipfile.ZipFile(ZIP_PATH, "r") as zchk:
        bad = zchk.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP CRC failed on: {bad}")
    sz_mb = ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f"\n=== STORAGE HUB PACK READY ===")
    print(f"  Folder: {PACK_DIR}")
    print(f"  ZIP:    {ZIP_PATH} ({sz_mb:.1f} MB)")


def main() -> None:
    if PACK_DIR.exists():
        shutil.rmtree(PACK_DIR)
    PACK_DIR.mkdir(parents=True, exist_ok=True)
    _copy_stdlib_python(PACK_DIR / "runtime" / "python")
    _write_pack_files()
    _build_zip()


if __name__ == "__main__":
    main()
