# 跨平台与多 GPU 部署指南（Windows / Linux / Docker）

本文档说明 **WallDelivery** 仿真数据生成集群在 Windows、Linux（桌面与无头服务器）以及 Docker 下的安装、运行、渲染后端选择、视频编码器配置、便携包制作与常见故障排查。

---

## 1. 支持的操作系统与 GPU 矩阵

| 平台 | GPU / 运行模式 | MuJoCo GL 后端 (`--gl-backend`) | 默认推荐编码器 (`--encoder`) | 备注 |
| --- | --- | --- | --- | --- |
| Windows 10/11 | NVIDIA 独显 | `auto`（通常 `glfw`） | `h264_nvenc` -> `libx264` | 64 位显存读取（避免 24GB 显卡溢出） |
| Windows 10/11 | AMD 独显 / 核显 | `auto`（通常 `glfw`） | `h264_amf` -> `h264_mf` -> `libx264` | 自动过滤虚拟显示适配器 |
| Windows 10/11 | Intel 核显 / Arc | `auto`（通常 `glfw`） | `h264_qsv` -> `h264_mf` -> `libx264` | 支持 Media Foundation 兜底 |
| Windows 10/11 | 纯 CPU | `auto` / `glfw` / `osmesa` | `libx264` | 若硬件编码探测失败自动降级 |
| Linux 桌面 / 无头 | NVIDIA 独显 | `egl`（无桌面首选）/ `glfw` | `h264_nvenc` -> `libx264` | 需驱动支持 EGL & NVENC |
| Linux 桌面 / 无头 | AMD 独显 / APU | `egl` / `glfw` | `h264_vaapi` -> `libx264` | 需 `/dev/dri/renderD*` + `mesa-va-drivers` |
| Linux 桌面 / 无头 | Intel 核显 / Arc | `egl` / `glfw` | `h264_qsv` -> `h264_vaapi` -> `libx264` | 需 `intel-media-va-driver` |
| Linux 无头服务器 | 纯 CPU | `osmesa` | `libx264` | 需安装 `libosmesa6` |
| Docker | AMD / Intel (`amd-intel`) | `egl` | `auto` (`vaapi`/`qsv`/`libx264`) | 挂载 `/dev/dri` 并加入 `video`/`render` 组 |
| Docker | NVIDIA (`nvidia`) | `egl` | `auto` (`nvenc`/`libx264`) | 需 `nvidia-container-toolkit` |
| Docker | 纯 CPU (`cpu`) | `osmesa` | `libx264` | 无需 GPU 设备透传 |

> **依赖说明**：`pyproject.toml` 核心依赖已移除 `usd-core` 与 `sapien`，Python 版本放宽为 `>=3.11,<3.14`。如需可选依赖可按需安装：
> `pip install -e ".[dev]"`、`pip install -e ".[usd]"`、`pip install -e ".[sapien]"`、`pip install -e ".[all]"`。

---

## 2. Windows 部署（NVIDIA / AMD / Intel / CPU）

### 2.1 源码环境准备
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```
确保 `ffmpeg` 与 `ffprobe` 在 `PATH` 中可用（例如通过 `winget install --id Gyan.FFmpeg -e` 或将其 `bin` 目录加入 `PATH`）。

### 2.2 快捷启动
- **烟雾自检（2 集短片）**：
  ```powershell
  run_smoke_test.bat
  # 或指定编码器：
  run_smoke_test.bat --encoder libx264 --monitor-url ""
  ```
- **正式运行**（透传所有参数至 `scripts\production\worker_daemon.py`）：
  ```powershell
  run_worker.bat
  run_worker.bat --encoder auto --gl-backend auto
  ```

### 2.3 指定编码器与多卡
- `--encoder`: `auto` | `nvenc` | `amf` | `qsv` | `vaapi` | `mf` | `x264`
- `--gl-backend`: `auto` | `egl` | `glfw` | `osmesa`
- `--gpu-ids`: 例如 `--gpu-ids 0,1`（多卡轮询分配给子进程）

也可写入根目录 `machine_config.json`：
```json
{
  "encoder": "auto",
  "gl_backend": "auto",
  "workers": "auto",
  "monitor_url": "https://qiangmian.feiron.top",
  "monitor_user": "kelan",
  "monitor_pass": "kelan@123"
}
```

---

## 3. Linux 桌面与无头服务器部署

### 3.1 系统依赖安装（Ubuntu / Debian 示例）
```bash
sudo apt-get update
sudo apt-get install -y \
  python3-venv ffmpeg \
  libegl1 libgl1 libgles2 libosmesa6 libgl1-mesa-dri \
  mesa-va-drivers vainfo pciutils iproute2 fonts-dejavu-core
# Intel 核显/独显（amd64）可选安装：
sudo apt-get install -y intel-media-va-driver || true
```

如需使用 AMD/Intel 硬件渲染与 VAAPI 编码，请将当前用户加入 `video` 和 `render` 组（重新登录后生效）：
```bash
sudo usermod -aG video,render "$USER"
ls -la /dev/dri
vainfo --display drm --device /dev/dri/renderD128
```

### 3.2 Python 环境与运行
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

chmod +x run_worker.sh run_smoke_test.sh
./run_smoke_test.sh --monitor-url ""
./run_worker.sh --encoder auto --gl-backend auto
```

### 3.3 不同 GPU 推荐参数
- **NVIDIA 无头服务器（EGL + NVENC）**：
  ```bash
  ./run_worker.sh --gl-backend egl --encoder nvenc
  ```
- **多块 NVIDIA / AMD GPU**：
  ```bash
  ./run_worker.sh --gl-backend egl --encoder auto --gpu-ids 0,1
  ```
- **AMD / Intel（EGL + Mesa + VAAPI/QSV）**：
  ```bash
  ./run_worker.sh --gl-backend egl --encoder vaapi
  ```
- **纯 CPU 无头服务器（OSMesa + libx264）**：
  ```bash
  ./run_worker.sh --gl-backend osmesa --encoder libx264
  ```
- **Linux 桌面有显示环境（GLFW）**：
  ```bash
  ./run_worker.sh --gl-backend glfw --encoder auto
  ```

---

## 4. Docker 部署（3 种 Profile）

镜像基于 `python:3.11-slim`（Debian Bookworm），已内置 `ffmpeg`、EGL/OSMesa/Mesa VAAPI、字体与硬件检测工具。启动脚本 `docker/entrypoint.sh` 会打印 OS、`/dev/dri`、`nvidia-smi` 与 `MUJOCO_GL` 信息后执行 `worker_daemon.py`。

### 4.1 AMD / Intel GPU（VAAPI + EGL）
```bash
docker compose --profile amd-intel up --build
```
该 profile 挂载 `/dev/dri:/dev/dri`，附加 `video` 和 `render` 用户组，设置 `MUJOCO_GL=egl`。

### 4.2 NVIDIA GPU（NVENC + EGL）
宿主机需安装 NVIDIA 驱动及 `nvidia-container-toolkit`：
```bash
docker compose --profile nvidia up --build
```
该 profile 声明 NVIDIA GPU 设备并设置 `NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics,video`。

### 4.3 纯 CPU 模式（OSMesa + libx264）
```bash
docker compose --profile cpu up --build
```

### 4.4 自定义运行参数（如烟雾自检）
```bash
docker compose --profile cpu run --rm worker-cpu --smoke-test --out-dir /app/output_data/smoke_test --encoder libx264 --monitor-url ""
```

---

## 5. 便携包制作（Worker 便携包 & Storage Hub）

### 5.1 工作机便携包（`build_portable_pack.py`）
- **Windows `.bat` + `.zip`（在 Windows 上构建）**：
  ```powershell
  python scripts/production/build_portable_pack.py --robot spray --target-os windows
  ```
  生成 `dist/wall_delivery_spray.zip`，保留所有既有默认配置（`https://qiangmian.feiron.top`、`kelan`/`kelan@123`），并在 `machine_config.json` 中预置 `"encoder": "auto"`、`"gl_backend": "auto"`。

- **Linux `.sh` + `.tar.gz`（推荐在 Linux 上构建，保留可执行权限与 POSIX Python）**：
  ```bash
  python3 scripts/production/build_portable_pack.py --robot spray --target-os linux
  ```
  生成 `dist/wall_delivery_spray_linux.tar.gz`，内含 `start_worker.sh`、`view_status.sh` 与 `tools/*.sh`（LF 行尾 + `0755` 权限）。

- **轻量 Linux 便携包（不内置 Python/site-packages，依赖宿主机环境）**：
  ```bash
  python3 scripts/production/build_portable_pack.py --robot spray --target-os linux --use-system-python
  ```
  若跨平台构建（例如在 Windows 上指定 `--target-os linux`），打包脚本会自动跳过不兼容的宿主二进制并打印告警，生成仅含脚本/资产的归档包供目标机配合系统 Python 与 FFmpeg 使用。

### 5.2 汇总机 Storage Hub 便携包（`build_storage_hub_pack.py`）
- **Windows 汇总包（默认 `root_dir` = `F:\数据\仿真`）**：
  ```powershell
  python scripts/production/build_storage_hub_pack.py --target-os windows
  ```
  生成 `dist/kelan_storage_hub.zip`。

- **Linux 汇总包（默认 `root_dir` = `/data/wall_delivery`）**：
  ```bash
  python3 scripts/production/build_storage_hub_pack.py --target-os linux
  ```
  生成 `dist/kelan_storage_hub_linux.tar.gz`，内含 `start_storage_hub.sh` 与 `open_dashboard.sh`。

> **总控与接收服务（纯标准库，零第三方依赖）**：
> - `scripts/production/monitor_server.py`（默认端口 `8765`）：支持 `SIGTERM` 优雅退出，在硬件列自动展示可选心跳字段 `os_name`、`gpu_vendor`、`gl_backend`、`encoder_summary`（对旧版 Windows 工作机完全兼容）。
> - `scripts/production/storage_hub_server.py`（默认端口 `8766`）：Linux 使用 `ip -j -4` 检测物理网卡 IP，Windows 保持 `ipconfig` 逻辑不变。
> - `scripts/production/collector_server.py`（默认端口 `8766`）：增强跨平台 `_lan_ips()` 与 `SIGTERM` 优雅退出。

---

## 6. 常见问题排查

1. **Linux 无头环境报 `Could not create OpenGL context` / `DISPLAY` 错误**
   - 确认未设置无效的 `DISPLAY`，尝试显式传入 `--gl-backend egl`。
   - 无 GPU 或容器未挂载 `/dev/dri` 时改用 `--gl-backend osmesa --encoder libx264`。
   - 确认已安装 `libegl1`、`libgl1`、`libgles2`、`libosmesa6`、`libgl1-mesa-dri`。

2. **AMD / Intel VAAPI 编码器不可用或报权限拒绝**
   - 检查 `/dev/dri/renderD128` 是否存在以及当前用户是否在 `render` / `video` 组。
   - 运行 `vainfo --display drm --device /dev/dri/renderD128` 检查是否输出 `VAProfileH264Main`。
   - 容器中确认使用 `--profile amd-intel` 或手工加上 `--device /dev/dri:/dev/dri --group-add video --group-add render`。

3. **硬件编码器探测失败或中途异常**
   - `video_encoder.py` 会通过真实合成帧管道预检 `h264_nvenc` / `h264_amf` / `h264_qsv` / `h264_vaapi` / `h264_mf`。
   - 失败时会自动回退到 `libx264`；也可手动传入 `--encoder libx264` 强制使用软件编码。

4. **多平台产出合并（`assemble_lerobot_v3.py`）报错**
   - 混合来自 NVENC / AMF / VAAPI / libx264 的分段视频时，无损 `-c copy` 可能因编码参数差异失败；`assemble_lerobot_v3.py` 会自动回退为 CFR H.264 重编码以保证合成成功。

5. **提示 `ffprobe` 或 `ffmpeg` 未找到**
   - 确认已安装 FFmpeg 且 `ffmpeg`、`ffprobe` 均在系统 `PATH` 中；便携包中确认 `runtime/bin/` 下存在对应可执行文件。

6. **监控看板或汇总服务局域网无法访问**
   - 确认防火墙放行 TCP `8765`（Monitor）和 `8766`（Collector / Storage Hub）。
   - 若多网卡机器显示了虚拟网卡地址，检查 `ip -4 addr`（Linux）或 `ipconfig`（Windows）并使用物理局域网 IP。
