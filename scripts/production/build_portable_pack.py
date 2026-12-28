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
import sys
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


def _copy_python_runtime(dst_py: Path) -> None:
    base = Path(sys.base_prefix)
    print(f"[1/6] Copying CPython runtime from {base} -> {dst_py}")
    def _ignore(directory: str, contents: list[str]) -> set[str]:
        rel = Path(directory).relative_to(base)
        ignored = set()
        for c in contents:
            p = Path(directory) / c
            # Skip large unused stdlib / dev folders, keep Lib/site-packages empty for clean venv copy
            if rel == Path(".") and c in {"Doc", "tcl", "Tools", "include", "libs", "Scripts"}:
                ignored.add(c)
            elif rel == Path("Lib") and c in {"site-packages", "test", "idlelib", "tkinter", "turtledemo", "ensurepip", "venv"}:
                ignored.add(c)
            elif _should_skip_py(p, p.is_dir()):
                ignored.add(c)
        return ignored
    shutil.copytree(base, dst_py, ignore=_ignore)
    (dst_py / "Lib" / "site-packages").mkdir(parents=True, exist_ok=True)


def _copy_site_packages(dst_sp: Path) -> None:
    src_sp = ROOT / ".venv" / "Lib" / "site-packages"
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


def _copy_ffmpeg(dst_bin: Path) -> None:
    dst_bin.mkdir(parents=True, exist_ok=True)
    print(f"[3/6] Copying ffmpeg & ffprobe -> {dst_bin}")
    for exe in ("ffmpeg", "ffprobe"):
        found = shutil.which(exe)
        if not found:
            raise RuntimeError(f"Required binary not found in PATH: {exe}")
        shutil.copy2(found, dst_bin / f"{exe}.exe")
        print(f"      {exe}.exe <- {found}")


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
    _copy_dir(robot_spec["model_dir"])
    _copy_dir("configs")
    _copy_dir("scripts/production", ignore_fn=lambda d, cs: {c for c in cs if c in {"__pycache__", "build_portable_pack.py", "screen_new_robots_stations.py"} or c.endswith(".pyc")})
    shutil.copy2(ROOT / "scripts" / "fast_rgbd_renderer.py", pack_dir / "scripts" / "fast_rgbd_renderer.py")


def _write_launchers(
    pack_dir: Path,
    robot_spec: dict,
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
    print("[5/6] Writing Windows .bat launchers, machine_config.json & README ...")
    profile_rel = robot_spec["profile_rel"]
    robot_title = robot_spec["robot_title"]
    pack_prefix = robot_spec["pack_prefix"]
    n_walls = len(json.loads((ROOT / approved_rel).read_text(encoding="utf-8")))
    mcfg = {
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
        "approved_stations": approved_rel,
        "profile": profile_rel,
        "out_dir": "output_data",
    }
    (pack_dir / "machine_config.json").write_text(json.dumps(mcfg, indent=2, ensure_ascii=False), encoding="utf-8")
    bat_one_click = """@echo off
setlocal
set "ROOT=%~dp0"
set "PATH=%ROOT%runtime\\bin;%PATH%"
set "PYTHONNOUSERSITE=1"
set "PYTHONHOME=%ROOT%runtime\\python"
set "PYTHONIOENCODING=utf-8"
"%ROOT%runtime\\python\\python.exe" "%ROOT%scripts\\production\\worker_daemon.py"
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
    bat_smoke = """@echo off
setlocal
set "ROOT=%~dp0..\\"
set "PATH=%ROOT%runtime\\bin;%PATH%"
set "PYTHONNOUSERSITE=1"
set "PYTHONHOME=%ROOT%runtime\\python"
set "PYTHONIOENCODING=utf-8"
"%ROOT%runtime\\python\\python.exe" "%ROOT%scripts\\production\\worker_daemon.py" --out-dir "%ROOT%outputs\\smoke_test" --smoke-test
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


def _build_zip(pack_dir: Path, out_zip: Path, arc_root: str = "wall_delivery_pack") -> None:
    print(f"[6/6] Zipping {pack_dir} -> {out_zip}")
    if out_zip.exists():
        out_zip.unlink()
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
        for p in sorted(pack_dir.rglob("*")):
            if p.is_file():
                arc = Path(arc_root) / p.relative_to(pack_dir)
                zf.write(p, arc.as_posix())


def _dir_size_mb(path: Path) -> float:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / (1024 * 1024)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", choices=sorted(ROBOT_PACK_SPECS.keys()), default="spray", help="Which standalone robot pack to build")
    parser.add_argument("--pc-ids", nargs="*", default=[], help="Generate pre-configured foolproof packs per PC ID (e.g. PC-01 PC-02)")
    parser.add_argument("--approved-stations", type=Path, default=None)
    parser.add_argument("--out-zip", type=Path, default=None)
    parser.add_argument("--target-hours", type=float, default=250.0)
    parser.add_argument("--monitor-url", type=str, default="https://qiangmian.feiron.top")
    parser.add_argument("--monitor-user", type=str, default="kelan")
    parser.add_argument("--monitor-pass", type=str, default="kelan@123")
    parser.add_argument("--upload-target", type=str, default="")
    parser.add_argument("--upload-user", type=str, default="kelan")
    parser.add_argument("--upload-pass", type=str, default="kelan@123")
    parser.add_argument("--delete-after-upload", action="store_true", default=False)
    args = parser.parse_args()

    robot_spec = ROBOT_PACK_SPECS[args.robot]
    pack_dir = DIST_DIR / robot_spec["pack_dir_name"]
    approved_path = args.approved_stations or (ROOT / robot_spec["approved_rel"])
    default_zip = DIST_DIR / robot_spec["zip_name"]

    if pack_dir.exists():
        shutil.rmtree(pack_dir)
    pack_dir.mkdir(parents=True, exist_ok=True)
    _copy_python_runtime(pack_dir / "runtime" / "python")
    _copy_site_packages(pack_dir / "runtime" / "python" / "Lib" / "site-packages")
    _copy_ffmpeg(pack_dir / "runtime" / "bin")
    _copy_project_assets(pack_dir, robot_spec)
    approved_rel = str(approved_path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    if not (pack_dir / approved_rel).exists():
        (pack_dir / approved_rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(approved_path, pack_dir / approved_rel)

    if args.pc_ids:
        for pc_id in args.pc_ids:
            _write_launchers(
                pack_dir, robot_spec,
                pc_id=pc_id, approved_rel=approved_rel, target_hours=args.target_hours,
                monitor_url=args.monitor_url, monitor_user=args.monitor_user, monitor_pass=args.monitor_pass,
                upload_target=args.upload_target, upload_user=args.upload_user, upload_pass=args.upload_pass,
                delete_after_upload=args.delete_after_upload,
            )
            out_zip = DIST_DIR / f"wall_delivery_{args.robot}_{pc_id}.zip"
            _build_zip(pack_dir, out_zip, arc_root=f"{robot_spec['arc_root']}_{pc_id}")
            print(f"  PACK READY ({args.robot}/{pc_id}): {out_zip} ({out_zip.stat().st_size / (1024 * 1024):.1f} MB)")
    else:
        _write_launchers(
            pack_dir, robot_spec,
            pc_id=None, approved_rel=approved_rel, target_hours=args.target_hours,
            monitor_url=args.monitor_url, monitor_user=args.monitor_user, monitor_pass=args.monitor_pass,
            upload_target=args.upload_target, upload_user=args.upload_user, upload_pass=args.upload_pass,
            delete_after_upload=args.delete_after_upload,
        )
        out_zip = args.out_zip.resolve() if args.out_zip else default_zip.resolve()
        out_zip.parent.mkdir(parents=True, exist_ok=True)
        _build_zip(pack_dir, out_zip, arc_root=robot_spec["arc_root"])
        print(f"\n=== PORTABLE PACK READY ({args.robot}) ===")
        print(f"  Folder: {pack_dir} ({_dir_size_mb(pack_dir):.1f} MB)")
        print(f"  ZIP:    {out_zip} ({out_zip.stat().st_size / (1024 * 1024):.1f} MB)")


if __name__ == "__main__":
    main()