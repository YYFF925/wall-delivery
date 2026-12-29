#!/usr/bin/env python3
"""Build a self-contained zero-dependency offline Windows portable pack & ZIP
for tonight's colleague test and Monday's 8-PC 2,000-hour rollout.

Output:
  - dist/wall_delivery_pack/
  - dist/wall_delivery_worker_pack.zip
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
PACK_DIR = DIST_DIR / "wall_delivery_pack"
ZIP_PATH = DIST_DIR / "wall_delivery_worker_pack.zip"

PYTHON_SKIP_DIRS = {"Doc", "tcl", "Tools", "test", "tests", "idlelib", "tkinter", "ensurepip", "__pycache__"}
SITE_PKG_KEEP_PREFIXES = (
    "mujoco",
    "glfw",
    "OpenGL",
    "pyopengl",
    "numpy",
    "scipy",
    "cv2",
    "opencv_python",
    "PIL",
    "pillow",
    "pyarrow",
    "pandas",
    "yaml",
    "_yaml",
    "pyyaml",
    "dateutil",
    "python_dateutil",
    "pytz",
    "tzdata",
    "six",
    "absl",
    "etils",
    "zipp",
    "importlib_resources",
    "typing_extensions",
    "packaging",
)
SITE_PKG_SKIP_EXACT = {
    "__pycache__",
    "sapien",
    "pxr",
    "setuptools",
    "_distutils_hack",
    "distutils-precedence.pth",
    "_virtualenv.pth",
    "_virtualenv.py",
}


def _should_skip_py(path: Path, is_dir: bool) -> bool:
    name = path.name
    if name in PYTHON_SKIP_DIRS:
        return True
    if not is_dir and name.endswith((".pyc", ".pyo")):
        return True
    return False


def _host_os() -> str:
    return "windows" if os.name == "nt" else "linux"


def _resolve_target_os(target_os: str) -> str:
    if target_os == "auto":
        return _host_os()
    return target_os


def _py_ver_dir() -> str:
    return f"python{sys.version_info.major}.{sys.version_info.minor}"


def _copy_python_runtime(dst_py: Path, target_os: str) -> bool:
    host_os = _host_os()
    if host_os != target_os:
        print(
            f"[1/6] WARNING: Cross-target build ({host_os} -> {target_os}); "
            "skipping incompatible CPython runtime copy. Launchers will fall back to host python."
        )
        return False
    base = Path(sys.base_prefix)
    print(f"[1/6] Copying CPython runtime from {base} -> {dst_py}")
    py_ver = _py_ver_dir()

    def _ignore(directory: str, contents: list[str]) -> set[str]:
        rel = Path(directory).relative_to(base)
        ignored = set()
        for c in contents:
            p = Path(directory) / c
            if target_os == "windows":
                if rel == Path(".") and c in {"Doc", "tcl", "Tools", "include", "libs", "Scripts"}:
                    ignored.add(c)
                elif rel == Path("Lib") and c in {"site-packages", "test", "idlelib", "tkinter", "turtledemo", "ensurepip", "venv"}:
                    ignored.add(c)
                elif _should_skip_py(p, p.is_dir()):
                    ignored.add(c)
            else:
                if rel == Path(".") and c in {"share", "include"}:
                    ignored.add(c)
                elif rel == Path("lib") / py_ver and c in {"site-packages", "test", "idlelib", "tkinter", "turtledemo", "ensurepip", "venv", "config-" + py_ver.removeprefix("python") + "-x86_64-linux-gnu"}:
                    ignored.add(c)
                elif _should_skip_py(p, p.is_dir()):
                    ignored.add(c)
        return ignored

    shutil.copytree(base, dst_py, symlinks=(target_os != "windows"), ignore=_ignore)
    if target_os == "windows":
        (dst_py / "Lib" / "site-packages").mkdir(parents=True, exist_ok=True)
    else:
        (dst_py / "lib" / py_ver / "site-packages").mkdir(parents=True, exist_ok=True)
    return True


def _find_src_site_packages(target_os: str) -> Path:
    if target_os == "windows":
        return ROOT / ".venv" / "Lib" / "site-packages"
    py_ver = _py_ver_dir()
    cand = ROOT / ".venv" / "lib" / py_ver / "site-packages"
    if cand.is_dir():
        return cand
    lib_dir = ROOT / ".venv" / "lib"
    if lib_dir.is_dir():
        for child in sorted(lib_dir.glob("python*/site-packages")):
            if child.is_dir():
                return child
    return cand


def _copy_site_packages(dst_sp: Path, target_os: str) -> None:
    src_sp = _find_src_site_packages(target_os)
    if not src_sp.is_dir():
        print(f"[2/6] WARNING: site-packages not found at {src_sp}; skipping copy.")
        return
    dst_sp.mkdir(parents=True, exist_ok=True)
    print(f"[2/6] Copying minimal site-packages from {src_sp} -> {dst_sp}")
    kept = []
    for item in sorted(src_sp.iterdir()):
        name = item.name
        if name in SITE_PKG_SKIP_EXACT or name.endswith(".whl"):
            continue
        low = name.lower()
        if any(low.startswith(pref.lower()) for pref in SITE_PKG_KEEP_PREFIXES):
            target = dst_sp / name
            if item.is_dir():
                shutil.copytree(
                    item,
                    target,
                    ignore=lambda d, cs: {c for c in cs if c in {"__pycache__", "tests"} or c.endswith((".pyc", ".pyo"))},
                )
            else:
                shutil.copy2(item, target)
            kept.append(name)
    print(f"      Kept {len(kept)} entries: {', '.join(kept)}")


def _copy_ffmpeg(dst_bin: Path, target_os: str) -> None:
    host_os = _host_os()
    if host_os != target_os:
        print(
            f"[3/6] WARNING: Cross-target build ({host_os} -> {target_os}); "
            "skipping incompatible ffmpeg/ffprobe binaries. Target host must provide ffmpeg & ffprobe in PATH."
        )
        return
    dst_bin.mkdir(parents=True, exist_ok=True)
    print(f"[3/6] Copying ffmpeg & ffprobe -> {dst_bin}")
    ext = ".exe" if target_os == "windows" else ""
    for exe in ("ffmpeg", "ffprobe"):
        found = shutil.which(exe)
        if not found:
            raise RuntimeError(f"Required binary not found in PATH: {exe}")
        dst_file = dst_bin / f"{exe}{ext}"
        shutil.copy2(found, dst_file)
        if target_os != "windows":
            os.chmod(dst_file, 0o755)
        print(f"      {exe}{ext} <- {found}")


ROBOT_PACK_SPECS = {
    "spray": {
        "model_dir": "assets/robots/P320_Max_mjcf",
        "profile_rel": "configs/robots/p320_max_spray.yaml",
        "approved_rel": "configs/approved_stations_3m2.json",
        "pack_dir_name": "wall_delivery_pack",
        "zip_name": "wall_delivery_spray.zip",
        "arc_root": "wall_delivery_spray",
        "robot_title": "喷涂机器人",
        "pack_prefix": "spray_",
    },
    "sander": {
        "model_dir": "assets/robots/Robot_01_TripleDisc_mjcf",
        "profile_rel": "configs/robots/robot_01_sander.yaml",
        "approved_rel": "configs/approved_stations_sander_3m2.json",
        "pack_dir_name": "wall_delivery_sander_pack",
        "zip_name": "wall_delivery_sander.zip",
        "arc_root": "wall_delivery_sander",
        "robot_title": "打磨机器人",
        "pack_prefix": "sand_",
    },
    "putty": {
        "model_dir": "assets/robots/Robot_03_DualBlade_mjcf",
        "profile_rel": "configs/robots/robot_03_putty_spray.yaml",
        "approved_rel": "configs/approved_stations_putty_3m2.json",
        "pack_dir_name": "wall_delivery_putty_pack",
        "zip_name": "wall_delivery_putty.zip",
        "arc_root": "wall_delivery_putty",
        "robot_title": "喷涂+刮腻子一体机",
        "pack_prefix": "putty_",
    },
    "all": {
        "all_in_one": True,
        "model_dirs": [
            "assets/robots/P320_Max_mjcf",
            "assets/robots/Robot_01_TripleDisc_mjcf",
            "assets/robots/Robot_03_DualBlade_mjcf",
        ],
        "profile_rel": "configs/robots/p320_max_spray.yaml",
        "approved_rel": "configs/approved_stations_3m2.json",
        "pack_dir_name": "wall_delivery_all_in_one_pack",
        "zip_name": "wall_delivery_all_in_one.zip",
        "arc_root": "wall_delivery_all_in_one",
        "robot_title": "三合一全机型（启动选 1/2/3）",
        "pack_prefix": "spray_/sand_/putty_",
    },
}


def _copy_project_assets(pack_dir: Path, robot_spec: dict) -> None:
    print(f"[4/6] Copying assets, configs, and production scripts for {robot_spec['robot_title']} ...")
    def _copy_dir(rel: str, ignore_fn=None) -> None:
        src = ROOT / rel
        dst = pack_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst, ignore=ignore_fn)

    _copy_dir("assets/scenes/interior_baked_3m2_mjcf")
    _copy_dir("assets/scenes/interior_baked_mjcf/textures")
    model_dirs = robot_spec.get("model_dirs") or [robot_spec["model_dir"]]
    for md in model_dirs:
        _copy_dir(md)
    _copy_dir("configs")
    _copy_dir(
        "scripts/production",
        ignore_fn=lambda d, cs: {
            c for c in cs
            if c in {"__pycache__", "build_portable_pack.py", "build_update_bundle.py", "build_vps_pack.py", "screen_new_robots_stations.py"}
            or c.endswith(".pyc")
        },
    )
    shutil.copy2(ROOT / "scripts" / "fast_rgbd_renderer.py", pack_dir / "scripts" / "fast_rgbd_renderer.py")
    ver_src = ROOT / "scripts" / "production" / "VERSION.json"
    if ver_src.is_file():
        shutil.copy2(ver_src, pack_dir / "VERSION.json")


def _write_exec_sh(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")
    try:
        os.chmod(path, 0o755)
    except OSError:
        pass


def _write_launchers(
    pack_dir: Path,
    robot_spec: dict,
    target_os: str = "windows",
    use_system_python: bool = False,
    pc_id: str | None = None,
    approved_rel: str = "configs/approved_stations_3m2.json",
    target_hours: float = 250.0,
    monitor_url: str = "https://qiangmian.feiron.top",
    monitor_user: str = "kelan",
    monitor_pass: str = "kelan@123",
    upload_target: str = "",
    upload_user: str = "kelan",
    upload_pass: str = "kelan@123",
    delete_after_upload: bool = False,
) -> None:
    label = "Windows .bat" if target_os == "windows" else "Linux .sh"
    print(f"[5/6] Writing {label} launchers, machine_config.json & README ...")
    profile_rel = robot_spec["profile_rel"]
    robot_title = robot_spec["robot_title"]
    pack_prefix = robot_spec["pack_prefix"]
    is_aio = bool(robot_spec.get("all_in_one"))
    n_walls = len(json.loads((ROOT / approved_rel).read_text(encoding="utf-8")))
    mcfg = {
        "all_in_one": is_aio,
        "robot_choice": "",
        "pc_id": pc_id or "",
        "pc_label": "",
        "target_hours": target_hours,
        "monitor_url": monitor_url,
        "monitor_user": monitor_user,
        "monitor_pass": monitor_pass,
        "upload_target": upload_target,
        "upload_user": upload_user,
        "upload_pass": upload_pass,
        "delete_after_upload": bool(delete_after_upload),
        "workers": "auto",
        "encoder": "auto",
        "gl_backend": "auto",
        "approved_stations": approved_rel,
        "profile": profile_rel,
        "out_dir": "output_data",
    }
    (pack_dir / "machine_config.json").write_text(json.dumps(mcfg, indent=2, ensure_ascii=False), encoding="utf-8")

    entry_script = "worker_launcher.py" if is_aio else "worker_daemon.py"
    if target_os == "windows":
        bat_one_click = f"""@echo off
setlocal
set "ROOT=%~dp0"
set "PATH=%ROOT%runtime\\bin;%PATH%"
set "PYTHONNOUSERSITE=1"
set "PYTHONHOME=%ROOT%runtime\\python"
set "PYTHONIOENCODING=utf-8"
"%ROOT%runtime\\python\\python.exe" "%ROOT%scripts\\production\\{entry_script}"
pause
"""
        bat_status = """@echo off
setlocal
set "ROOT=%~dp0"
if exist "%ROOT%output_data\\live_status.html" (
  start "" "%ROOT%output_data\\live_status.html"
) else (
  echo live_status.html not ready yet. Please run start bat and wait 10s.
  pause
)
"""
        bat_smoke = f"""@echo off
setlocal
set "ROOT=%~dp0..\\"
set "PATH=%ROOT%runtime\\bin;%PATH%"
set "PYTHONNOUSERSITE=1"
set "PYTHONHOME=%ROOT%runtime\\python"
set "PYTHONIOENCODING=utf-8"
"%ROOT%runtime\\python\\python.exe" "%ROOT%scripts\\production\\{entry_script}" --out-dir "%ROOT%outputs\\smoke_test" --smoke-test
pause
"""
        bat_merge = """@echo off
setlocal
set "ROOT=%~dp0..\\"
set "PATH=%ROOT%runtime\\bin;%PATH%"
set "PYTHONNOUSERSITE=1"
set "PYTHONHOME=%ROOT%runtime\\python"
set "PYTHONIOENCODING=utf-8"
set "SRC=%ROOT%output_data\\episodes"
set "DST=%ROOT%output_lerobot_v3"
echo Merging %SRC% -^> %DST%
"%ROOT%runtime\\python\\python.exe" "%ROOT%scripts\\production\\assemble_lerobot_v3.py" --episodes-root "%SRC%" --out-dir "%DST%"
pause
"""
        bat_collector = """@echo off
setlocal
set "ROOT=%~dp0..\\"
set "PATH=%ROOT%runtime\\bin;%PATH%"
set "PYTHONNOUSERSITE=1"
set "PYTHONHOME=%ROOT%runtime\\python"
set "PYTHONIOENCODING=utf-8"
"%ROOT%runtime\\python\\python.exe" "%ROOT%scripts\\production\\collector_server.py" --out-dir "%ROOT%collected_packs" --port 8766
pause
"""
        bat_count = """@echo off
setlocal
set "ROOT=%~dp0..\\"
set "PATH=%ROOT%runtime\\bin;%PATH%"
set "PYTHONNOUSERSITE=1"
set "PYTHONHOME=%ROOT%runtime\\python"
set "PYTHONIOENCODING=utf-8"
"%ROOT%runtime\\python\\python.exe" "%ROOT%scripts\\production\\count_total_duration.py" %*
pause
"""
        if is_aio:
            readme = f"""================================================================
墙面交付 2,000 小时无头仿真 & LeRobot v3.0 三合一全机型工作端
================================================================

包含机型（启动时输入 1 / 2 / 3 选择，后续重启 5 秒自动续跑上次选择）：
  [1] 喷涂机器人          (output_data\\spray\\ready_to_copy\\)
  [2] 打磨机器人          (output_data\\sander\\ready_to_copy\\)
  [3] 喷涂+刮腻子一体机    (output_data\\putty\\ready_to_copy\\)

【新机器使用步骤】
  1. 解压本包到剩余空间 >= 150 GB 的盘（建议 D: 或 E:）。
  2. 双击“双击开始运行.bat”，按提示输入 1 / 2 / 3 即可全自动开工。
  3. 随时双击“查看实时进度.bat”打开本机状态页。

【从旧包升级 & 迁移旧包未上传数据（零丢包）】
  1. 最稳妥：先让旧包把待传包上传完，再停旧包、启动本三合一新包。
  2. 也可直接迁移：把旧包里的 output_data\\ready_to_copy\\ 整个文件夹复制到本新包的
     output_data\\ready_to_copy\\ 下；新包启动后会自动扫描并续传所有未带 UPLOADED.ok 的包！
     （已有 READY.ok 且已上传过的包会自动跳过，汇总机还会按 state_sha256 去重，不会重复统计。）

【公网总控远程控制 & 后续自动更新（无需再重下大包）】
  - 网址：{monitor_url}（账号：{monitor_user} / 密码：{monitor_pass}）
  - 可在网页端免重启热切换：运行模式（生产+上传 / 仅上传 / 暂停）、Worker 数量、
    上传接收地址（例如从 40.22 切到另一台电脑）、上传后是否自动删本地包、
    一键删除已上传的本地包（仅删除同时含 READY.ok 与 UPLOADED.ok 的目录），以及推送 VPS 自动更新。
  - 上传服务未运行或暂时断开时，网页只显示黄色提醒，不会报错、不会超时丢包，恢复后自动续传。

【辅助工具（tools\\ 子目录）】
  - tools\\统计总录制时长.bat     — 双击自动统计单视频 1× 总时长
  - tools\\启动汇总接收服务.bat   — 启动局域网 HTTP 接收服务（端口 8766）
  - tools\\1_自检测试.bat         — 跑 2 集短片烟雾自检
  - tools\\手动汇总合并多个包.bat  — 合并多个 ep_*_DONE 目录为单个 LeRobot v3.0 库
"""
        else:
            readme = f"""================================================================
墙面交付 2,000 小时无头仿真 & LeRobot v3.0 独立傻瓜包【{robot_title}】
================================================================

当前机型：{robot_title}（{profile_rel}）
本机编号：{pc_id or '启动自动生成 PC-<主机名>-<网卡MAC后4位>（稳定续跑且不撞车）'}
预置总控地址：{monitor_url}
固化黄金墙面：{approved_rel}（{n_walls} 面已通过精确凸包 5 层安全门禁）
单机默认目标：{target_hours:.0f} 小时（3 路独立 720P 30fps RGB：Left + Right + Top；按 1× 实录时长计算，无深度图）

【普通工作机使用步骤 —— 根目录只需双击 1 个文件】
  1. 解压本包到剩余空间 >= 150 GB 的盘（建议 D: 或 E:）。
  2. 双击“双击开始运行.bat”即可全自动开工（零输入、无需联网、无需装 Python/FFmpeg、无需准备场景/模型）。
  3. 随时双击“查看实时进度.bat”打开本机状态页（实时显示当前墙号、百分比、帧数与 min/h 速率）；关闭或断电后下次重新双击会自动续跑。
  4. 每完成一整面墙，立刻自动导出独立可拷走的 LeRobot v3.0 包（不含任何机器信息）：
     output_data\\ready_to_copy\\{pack_prefix}<墙号>_<时间>_<哈希>_v3\\
     内含单视频时长字段（duration_sec / duration_min / duration_hours），出现 READY.ok 即可拷走！

【公网总控监控看板（公司与家里电脑均可看到）】
  - 网址：{monitor_url}
  - 用户名：{monitor_user}
  - 密码：{monitor_pass}
  - 支持总/单机进度条、逐帧实时百分比进度与速率、可拷成品包计数、报错提示、质检缩略图点击放大与浅/深色主题切换。

【局域网自动汇总上传（可选，不阻塞渲染，默认保留本机副本）】
  1. 在汇总电脑（建议预留 >= 1 TB 硬盘）解压本包后，双击：
     tools\\启动汇总接收服务.bat
     黑框里会显示局域网接收地址（例如 http://192.168.1.100:8766），并可浏览器访问查看已收包汇总页。
  2. 在每台公司内网工作机打开根目录 machine_config.json：
     - HTTP 模式（推荐）：把 "upload_target": "" 改为 "http://192.168.1.100:8766"
     - 共享盘/NAS 模式：也可填共享目录路径，例如 "\\\\192.168.1.100\\wall_data" 或 "Z:\\wall_data"
     - 保存后重启“双击开始运行.bat”，每完成一面墙会自动后台上传并校验，上传完成会写入 UPLOADED.ok。
  3. 副本保留策略：默认 "delete_after_upload": false（工作机保留本地副本，人工定期清理）；
     如果希望上传校验成功后自动删本地包腾空间，改为 true 即可（仍保留 completed_ledger 续跑回执）。
  4. 家里外网电脑："upload_target" 保持 "" 即可，照常本地出包。

【辅助工具（tools\\ 子目录）】
  - tools\\统计总录制时长.bat     — 双击自动统计（或将任意汇总目录拖到脚本上），汇总单视频 1× 总时长
  - tools\\启动汇总接收服务.bat   — 在局域网汇总机启动 HTTP 接收服务（端口 8766）
  - tools\\1_自检测试.bat         — 跑 2 集短片烟雾自检
  - tools\\手动汇总合并多个包.bat  — 将多个 ep_*_DONE 目录合并为单个 LeRobot v3.0 库
"""
        (pack_dir / "双击开始运行.bat").write_text(bat_one_click, encoding="ascii", newline="\r\n")
        (pack_dir / "查看实时进度.bat").write_text(bat_status, encoding="ascii", newline="\r\n")
        tools_dir = pack_dir / "tools"
        tools_dir.mkdir(parents=True, exist_ok=True)
        (tools_dir / "1_自检测试.bat").write_text(bat_smoke, encoding="ascii", newline="\r\n")
        (tools_dir / "手动汇总合并多个包.bat").write_text(bat_merge, encoding="ascii", newline="\r\n")
        (tools_dir / "启动汇总接收服务.bat").write_text(bat_collector, encoding="ascii", newline="\r\n")
        (tools_dir / "统计总录制时长.bat").write_text(bat_count, encoding="ascii", newline="\r\n")
        (pack_dir / "README_使用说明.txt").write_text(readme, encoding="utf-8", newline="\r\n")
    else:
        py_detect_root = """if [ -x "$ROOT/runtime/python/bin/python3" ]; then
  PY="$ROOT/runtime/python/bin/python3"
  export PYTHONNOUSERSITE=1
  export PYTHONHOME="$ROOT/runtime/python"
elif [ -x "$ROOT/.venv/bin/python" ]; then
  PY="$ROOT/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
  PY="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
  PY="$(command -v python)"
else
  echo "Error: Python 3.11+ not found." >&2
  exit 1
fi
if [ -d "$ROOT/runtime/bin" ]; then
  export PATH="$ROOT/runtime/bin:$PATH"
fi
export PYTHONIOENCODING=utf-8"""

        sh_start = f"""#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"
{py_detect_root}
exec "$PY" "$ROOT/scripts/production/{entry_script}" "$@"
"""
        sh_status = """#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATUS_FILE="$ROOT/output_data/live_status.html"
if [ -f "$STATUS_FILE" ]; then
  if command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$STATUS_FILE" >/dev/null 2>&1 &
  else
    echo "Status page: $STATUS_FILE"
  fi
else
  echo "live_status.html not ready yet. Please run ./start_worker.sh and wait 10s."
  exit 1
fi
"""
        sh_smoke = f"""#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${{BASH_SOURCE[0]}}")/.." && pwd)"
{py_detect_root}
exec "$PY" "$ROOT/scripts/production/{entry_script}" --out-dir "$ROOT/outputs/smoke_test" --smoke-test "$@"
"""
        sh_merge = f"""#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${{BASH_SOURCE[0]}}")/.." && pwd)"
{py_detect_root}
SRC="$ROOT/output_data/episodes"
DST="$ROOT/output_lerobot_v3"
echo "Merging $SRC -> $DST"
exec "$PY" "$ROOT/scripts/production/assemble_lerobot_v3.py" --episodes-root "$SRC" --out-dir "$DST" "$@"
"""
        sh_collector = f"""#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${{BASH_SOURCE[0]}}")/.." && pwd)"
{py_detect_root}
exec "$PY" "$ROOT/scripts/production/collector_server.py" --out-dir "$ROOT/collected_packs" --port 8766 "$@"
"""
        sh_count = f"""#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${{BASH_SOURCE[0]}}")/.." && pwd)"
{py_detect_root}
exec "$PY" "$ROOT/scripts/production/count_total_duration.py" "$@"
"""
        py_note = "（已精简系统 Python 模式，需宿主机预装 Python 3.11+ 与依赖）" if use_system_python else "（优先使用内置 runtime/python，未包含时自动回退至 .venv/python3）"
        readme = f"""================================================================
墙面交付 2,000 小时无头仿真 & LeRobot v3.0 便携包（Linux）【{robot_title}】
================================================================

当前机型：{robot_title}（{profile_rel}）
本机编号：{pc_id or '启动自动生成 PC-<主机名>-<网卡MAC后4位>（稳定续跑且不撞车）'}
预置总控地址：{monitor_url}
固化黄金墙面：{approved_rel}（{n_walls} 面已通过精确凸包 5 层安全门禁）
单机默认目标：{target_hours:.0f} 小时（3 路独立 720P 30fps RGB：Left + Right + Top；按 1× 实录时长计算）
Python 运行时：{py_note}

【Linux 使用步骤】
  1. 解压到剩余空间 >= 150 GB 的目录：
       tar -xzf <archive>.tar.gz && cd <pack_dir>
  2. 先做一次自检测试：
       ./tools/1_smoke_test.sh
  3. 正式启动（支持透传 --encoder / --gl-backend / --gpu-ids 等参数）：
       ./start_worker.sh
  4. 查看本机状态页：
       ./view_status.sh
     或直接打开 output_data/live_status.html。
  5. 成品包位置：
       output_data/ready_to_copy/{pack_prefix}<墙号>_<时间>_<哈希>_v3/

【硬件渲染与编码配置（machine_config.json）】
  - "encoder": "auto"      （可选 auto / nvenc / vaapi / qsv / amf / x264）
  - "gl_backend": "auto"   （可选 auto / egl / glfw / osmesa）
  - AMD/Intel 核显或独显建议确认当前用户在 video / render 组，且 /dev/dri/renderD* 可读写。
  - 无 GPU 服务器可使用：./start_worker.sh --gl-backend osmesa --encoder x264

【公网总控监控看板】
  - 网址：{monitor_url}
  - 用户名：{monitor_user}
  - 密码：{monitor_pass}

【辅助工具（tools/ 子目录）】
  - ./tools/1_smoke_test.sh      — 跑 2 集短片烟雾自检
  - ./tools/merge_packs.sh       — 合并多个 ep_*_DONE 目录为单个 LeRobot v3.0 库
  - ./tools/start_collector.sh   — 启动局域网 HTTP 接收服务（端口 8766）
  - ./tools/count_duration.sh    — 统计总录制时长（1× 单视频时长）
"""
        _write_exec_sh(pack_dir / "start_worker.sh", sh_start)
        _write_exec_sh(pack_dir / "view_status.sh", sh_status)
        tools_dir = pack_dir / "tools"
        tools_dir.mkdir(parents=True, exist_ok=True)
        _write_exec_sh(tools_dir / "1_smoke_test.sh", sh_smoke)
        _write_exec_sh(tools_dir / "merge_packs.sh", sh_merge)
        _write_exec_sh(tools_dir / "start_collector.sh", sh_collector)
        _write_exec_sh(tools_dir / "count_duration.sh", sh_count)
        (pack_dir / "README_使用说明.txt").write_text(readme, encoding="utf-8", newline="\n")


def _build_zip(pack_dir: Path, out_zip: Path, arc_root: str = "wall_delivery_pack") -> None:
    print(f"[6/6] Zipping {pack_dir} -> {out_zip}")
    if out_zip.exists():
        out_zip.unlink()
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for p in sorted(pack_dir.rglob("*")):
            if p.is_file():
                arc = Path(arc_root) / p.relative_to(pack_dir)
                zf.write(p, arc.as_posix())


def _build_tar_gz(pack_dir: Path, out_tar: Path, arc_root: str = "wall_delivery_pack") -> None:
    print(f"[6/6] Archiving {pack_dir} -> {out_tar}")
    if out_tar.exists():
        out_tar.unlink()
    with tarfile.open(out_tar, "w:gz", compresslevel=3) as tf:
        for p in sorted(pack_dir.rglob("*")):
            if not p.is_file() and not p.is_symlink():
                continue
            rel = p.relative_to(pack_dir)
            arcname = (Path(arc_root) / rel).as_posix()
            tinfo = tf.gettarinfo(str(p), arcname=arcname)
            rel_posix = rel.as_posix()
            if p.suffix == ".sh" or rel_posix.startswith("runtime/bin/") or rel_posix.startswith("runtime/python/bin/"):
                if not p.is_symlink():
                    tinfo.mode = stat.S_IFREG | 0o755
            if p.is_symlink():
                tf.addfile(tinfo)
            else:
                with p.open("rb") as f:
                    tf.addfile(tinfo, f)


def _dir_size_mb(path: Path) -> float:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file() and not p.is_symlink()) / (1024 * 1024)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", choices=sorted(ROBOT_PACK_SPECS.keys()), default="spray", help="Which standalone robot pack to build")
    parser.add_argument("--target-os", choices=["auto", "windows", "linux"], default="auto", help="Target OS package format (auto uses current OS)")
    parser.add_argument("--use-system-python", action="store_true", default=False, help="Skip bundling Python/site-packages and rely on host python/uv (recommended for lighter Linux packs)")
    parser.add_argument("--pc-ids", nargs="*", default=[], help="Generate pre-configured foolproof packs per PC ID (e.g. PC-01 PC-02)")
    parser.add_argument("--approved-stations", type=Path, default=None)
    parser.add_argument("--out-zip", type=Path, default=None, help="Override output archive path (.zip for Windows, .tar.gz for Linux)")
    parser.add_argument("--target-hours", type=float, default=250.0)
    parser.add_argument("--monitor-url", type=str, default="https://qiangmian.feiron.top")
    parser.add_argument("--monitor-user", type=str, default="kelan")
    parser.add_argument("--monitor-pass", type=str, default="kelan@123")
    parser.add_argument("--upload-target", type=str, default="")
    parser.add_argument("--upload-user", type=str, default="kelan")
    parser.add_argument("--upload-pass", type=str, default="kelan@123")
    parser.add_argument("--delete-after-upload", action="store_true", default=False)
    args = parser.parse_args()

    target_os = _resolve_target_os(args.target_os)
    robot_spec = ROBOT_PACK_SPECS[args.robot]
    pack_dir_name = robot_spec["pack_dir_name"] if target_os == "windows" else f"{robot_spec['pack_dir_name']}_linux"
    pack_dir = DIST_DIR / pack_dir_name
    approved_path = args.approved_stations or (ROOT / robot_spec["approved_rel"])
    if target_os == "windows":
        default_archive = DIST_DIR / robot_spec["zip_name"]
    else:
        default_archive = DIST_DIR / f"{Path(robot_spec['zip_name']).stem}_linux.tar.gz"

    if pack_dir.exists():
        shutil.rmtree(pack_dir)
    pack_dir.mkdir(parents=True, exist_ok=True)
    if args.use_system_python:
        print("[1/6] Skipping bundled Python runtime (--use-system-python).")
        print("[2/6] Skipping bundled site-packages (--use-system-python).")
    else:
        copied_py = _copy_python_runtime(pack_dir / "runtime" / "python", target_os)
        if copied_py:
            if target_os == "windows":
                _copy_site_packages(pack_dir / "runtime" / "python" / "Lib" / "site-packages", target_os)
            else:
                _copy_site_packages(pack_dir / "runtime" / "python" / "lib" / _py_ver_dir() / "site-packages", target_os)
        else:
            print("[2/6] Skipping site-packages copy due to cross-target build.")
    _copy_ffmpeg(pack_dir / "runtime" / "bin", target_os)
    _copy_project_assets(pack_dir, robot_spec)
    approved_rel = str(approved_path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    if not (pack_dir / approved_rel).exists():
        (pack_dir / approved_rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(approved_path, pack_dir / approved_rel)

    archive_fn = _build_zip if target_os == "windows" else _build_tar_gz
    archive_ext = ".zip" if target_os == "windows" else ".tar.gz"
    os_suffix = "" if target_os == "windows" else "_linux"

    if args.pc_ids:
        for pc_id in args.pc_ids:
            _write_launchers(
                pack_dir, robot_spec,
                target_os=target_os, use_system_python=args.use_system_python,
                pc_id=pc_id, approved_rel=approved_rel, target_hours=args.target_hours,
                monitor_url=args.monitor_url, monitor_user=args.monitor_user, monitor_pass=args.monitor_pass,
                upload_target=args.upload_target, upload_user=args.upload_user, upload_pass=args.upload_pass,
                delete_after_upload=args.delete_after_upload,
            )
            out_arc = DIST_DIR / f"wall_delivery_{args.robot}{os_suffix}_{pc_id}{archive_ext}"
            archive_fn(pack_dir, out_arc, arc_root=f"{robot_spec['arc_root']}{os_suffix}_{pc_id}")
            print(f"  PACK READY ({args.robot}/{target_os}/{pc_id}): {out_arc} ({out_arc.stat().st_size / (1024 * 1024):.1f} MB)")
    else:
        _write_launchers(
            pack_dir, robot_spec,
            target_os=target_os, use_system_python=args.use_system_python,
            pc_id=None, approved_rel=approved_rel, target_hours=args.target_hours,
            monitor_url=args.monitor_url, monitor_user=args.monitor_user, monitor_pass=args.monitor_pass,
            upload_target=args.upload_target, upload_user=args.upload_user, upload_pass=args.upload_pass,
            delete_after_upload=args.delete_after_upload,
        )
        out_arc = args.out_zip.resolve() if args.out_zip else default_archive.resolve()
        out_arc.parent.mkdir(parents=True, exist_ok=True)
        archive_fn(pack_dir, out_arc, arc_root=f"{robot_spec['arc_root']}{os_suffix}")
        print(f"\n=== PORTABLE PACK READY ({args.robot}/{target_os}) ===")
        print(f"  Folder:  {pack_dir} ({_dir_size_mb(pack_dir):.1f} MB)")
        print(f"  Archive: {out_arc} ({out_arc.stat().st_size / (1024 * 1024):.1f} MB)")


if __name__ == "__main__":
    main()