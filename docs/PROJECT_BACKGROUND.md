# 项目背景与资产说明

> 更新时间：2026-12-26  
> 交付截止：**2026-12-30（倒计时 4 天）**  
> 工作区：`e:\项目\墙面交付`

## 1. 项目目标

交付 **视频总时长 2000 小时**的墙面作业视频（**已确认口径**：各相机视频时长累加 = 2000h；若按每点位 6 相机计，对应仿真总时长约 **333.3 小时**），并同步记录机器人作业过程中的状态与控制数据（如关节角度、关节速度、底盘位姿、末端状态/动作等），用于后续算法训练或交付验收。

### 总体生成思路

- **紧急时间线**：2026-12-26 启动，**2026-12-30 交付**；同事同步推进，**周一（2026-12-28）起会有其他电脑接入协同渲染**；本机核心职责是**率先跑通多路同时录制 + 超实时无头渲染 + LeRobot v3.0 交付闭环**，并保证环境可一键复制到其他机器并行运行。
- 采用 **无头渲染（Headless Rendering）+ 多路并行 + 超实时倍速录制**（目标：1 分钟真实时间产出 10+ 分钟视频时长）；
- 在多个场景中选取多个作业点位（如 **10 个以上点位**），每个点位布置多台相机（如 **6 台相机**）；
- 结合不同点位的不同做工方式（轨迹模式、高度区间、底盘姿态、光照/外观变化等），通过组合拼凑达到 **2000 小时视频总时长**；
- 当前无现成机器人控制策略（Policy），计划通过**脚本化控制 / 运动学规划**驱动机器人完成墙面作业。

---

## 2. 数据交付格式规范（LeRobot v3.0）

根据群内沟通截图（见 [lerobot_v3_format_spec.png](references/lerobot_v3_format_spec.png)），技术中心-安连武提出参考 LeRobot 数据格式与记录字段，杨顺淘确认按 **v3 标准** 组织，并给出样例目录树：

```text
dataset/
├── data/
│   └── chunk-000/
│       └── file-000.parquet
├── meta/
│   ├── info.json
│   ├── stats.json
│   ├── tasks.parquet
│   └── episodes/
│       └── chunk-000/
│           └── file-000.parquet
└── videos/
    ├── observation.images.front/
    │   └── chunk-000/
    │       └── file-000.mp4
    └── observation.images.wrist/
        └── chunk-000/
            └── file-000.mp4
```

**关键含义：**
- `data/chunk-XXX/file-XXX.parquet`：按时间步存储机器人状态（`observation.state`）、动作（`action`）、时间戳（`timestamp`）、任务索引、episode 索引等结构化数值数据；
- `meta/`：`info.json`（数据集元信息、fps、特征 schema、chunk/file 规则）、`stats.json`（各字段统计信息）、`tasks.parquet`（任务文本与索引映射）、`episodes/chunk-XXX/file-XXX.parquet`（各 episode 起止范围、时长与视频文件索引）；
- `videos/observation.images.<camera_name>/chunk-XXX/file-XXX.mp4`：每台相机独立目录存放 MP4 视频，需与 `data/` 中的帧序号及时间戳严格对齐。

---

## 3. 机器人与传感器背景

### 3.1 当前机型：喷涂机器人（`P320_Max.usd`）

- 资产来源：AI 生成/制作的机器人模型（位于 `assets/robots/P320_Max/P320_Max.usd`）；
- 工艺与运动机构参考 `docs/manuals/` 中的两份丰坦产品使用手册：
  - **3.2M 2.8代**（`3.2M2.8代用户手册.docx`）与 **6米机型 V4.0**（`(新）丰坦喷涂机器人6米机型-产品使用手册V4.0(1).docx`）；
  - 核心参数参考：
    - 全向移动底盘：最大速度 ≤ 0.5 m/s，定位精度 ±30 mm；
    - 机械结构：升降机构 + 6 轴协作机械臂；
    - 有效工作半径：约 1400 mm / 920 mm（视机型配置）；
    - 作业高度覆盖：0–3.2 m（3.2m 机型）/ 0–6 m（6m 机型）；
    - 喷涂系统：喷涂压力 ≤ 22 MPa。
- 当前状态：**无现成策略模型**，需通过脚本 / 运动学（IK）方式生成墙面作业动作与关节数据；用户曾在另一台电脑上将该机器人转为 **MJCF** 并通过 **MuJoCo Python** 验证可模拟动作。

### 3.2 后续机型：墙面打磨机器人

- 后续可能扩展打磨机器人，参考现场实拍视频 [ref_grinding_robot_site.mp4](references/ref_grinding_robot_site.mp4)（`1280×720`, H.264/AAC, `30 fps`, 时长 `85.20 s`）。
- 建议在当前喷涂阶段就把机器人抽象、轨迹控制器与数据导出管线设计为可扩展架构，后续打磨机型仅需替换机器人模型、末端工具与工艺参数即可复用。

### 3.3 实机视觉传感器参考

- 实机视觉参考 Orbbec Gemini 336L RGB-D 深度相机，参考视频 [ref_orbbec_gemini336l_rgbd.mp4](references/ref_orbbec_gemini336l_rgbd.mp4)（`1280×720`, H.264/AAC, `21 fps`, 时长 `5.67 s`）。
- **已确认规格**：同事已明确先按 **`1280×720 @ 30fps`** 推进（见 [video_spec_720p30.png](references/video_spec_720p30.png)）；**深度图（Depth）大概率需要交付**（编码与存储格式待领导最终确认）。

---

## 4. 现有资产与文件映射清单

| 原始文件 | 归档 / 解压位置 | 大小 | 说明 |
| --- | --- | ---: | --- |
| `(新）丰坦喷涂机器人6米机型-产品使用手册V4.0(1).docx` | `docs/manuals/(新）丰坦喷涂机器人6米机型-产品使用手册V4.0(1).docx` | 12.77 MB | 6 米机型产品使用手册 |
| `3.2M2.8代用户手册.docx` | `docs/manuals/3.2M2.8代用户手册.docx` | 11.74 MB | 3.2 米 2.8 代用户手册 |
| `25135e35fcbc2480c0566008025121c0.mp4` | `docs/references/ref_grinding_robot_site.mp4` | 7.74 MB | 打磨机器人现场参考视频（1280×720@30fps, 85.2s） |
| `25135e35fcbc2480c0566008025121c0_thumb.jpg` | `docs/references/ref_grinding_robot_site_thumb.jpg` | 6.7 KB | 打磨机器人参考视频缩略图 |
| `f073509d6aa8f8834cb8d94eb86d29a0.mp4` | `docs/references/ref_orbbec_gemini336l_rgbd.mp4` | 1.11 MB | Orbbec Gemini 336L RGB-D 参考视频（1280×720@21fps, 5.7s） |
| 用户上传截图 | `docs/references/lerobot_v3_format_spec.png` | — | LeRobot v3.0 目录格式确认截图 |
| `mjcf.zip` | `assets/raw_archives/mjcf.zip` | 2.85 MB | 原始压缩包备份（含双机型 MJCF、STL、脚本及 Isaac USD payload） |
| ↳ `fengtan_p320_sander.xml` | `assets/robots/fengtan_p320_mjcf/fengtan_p320_sander.xml` | — | **打磨机器人完整 MJCF**（MuJoCo 4.2.0 实测零报错：`nq=35, nv=34, njnt=29, nu=17, neq=8, site=sander_tcp`） |
| ↳ `fengtan_p320_spray.xml` | `assets/robots/fengtan_p320_mjcf/fengtan_p320_spray.xml` | — | **喷涂机器人完整 MJCF**（MuJoCo 4.2.0 实测零报错：`nq=33, nv=32, njnt=27, nu=17, neq=9, site=spray_tcp`） |
| ↳ `includes/` & `meshes/` & `scripts/` | `assets/robots/fengtan_p320_mjcf/` | 119 文件 | 共享 PBR 材质库、160L 供料站、参数化 STL 生成脚本（已过滤 118 个 macOS `._*` 垃圾文件） |
| ↳ `.asset-transformer-*/payloads/` | `assets/robots/fengtan_p320_mjcf/` | — | 含 `MuJoCo USD Converter v0.6.1` 生成的 `IsaacRobotAPI` USD payload（可直连 Isaac Sim） |
| 用户上传截图（720p 30帧） | `docs/references/video_spec_720p30.png` | 7.6 KB | 确认 `720p @ 30fps` 输出规格 |
| `USD_Models.zip` | `assets/raw_archives/USD_Models.zip` | 8.22 MB | 原始压缩包备份 |
| `USD(1).zip` | `assets/raw_archives/USD(1).zip` | 18.59 MB | 原始压缩包备份 |
| ↳ `P320_Max.usd` | `assets/robots/P320_Max/P320_Max.usd` | 9.08 MB | 喷涂机器人模型（PXR-USDC 二进制） |
| ↳ `Factory.usd` | `assets/scenes/factory_office/Factory.usd` | 100.7 KB | 工厂场景（PXR-USDC 二进制） |
| ↳ `Office.usd` | `assets/scenes/factory_office/Office.usd` | 32.3 KB | 办公室场景（PXR-USDC 二进制） |
| ↳ `textures/Factory_00..05.png`, `Office_00..04.png` | `assets/scenes/factory_office/textures/` | 11 张 | 与 `Factory.usd`/`Office.usd` 同级，保持相对路径 |
| ↳ `USD/无标题.usdc` | `assets/scenes/interior_baked/无标题.usdc` | 2.26 MB | 室内场景（PXR-USDC，保留原名避免破坏潜在引用） |
| ↳ `USD/textures/*_CompleteMap.png` | `assets/scenes/interior_baked/textures/` | 8 张 | 烘焙 CompleteMap 贴图，与 `无标题.usdc` 同级 |

> **OpenUSD (`pxr`) 全面体检结论**（完整报告见 [USD_INSPECTION_REPORT.md](USD_INSPECTION_REPORT.md)，结构化数据见 [usd_inspection.json](usd_inspection.json)）：
> - 4 个 USD/USDC 资产全部为 **`upAxis=Z`、`metersPerUnit=1.0`**，**贴图引用全部完好（0 缺失）**：
>   - `P320_Max.usd`：`1.56×0.76×1.78 m`，**705 个独立 Mesh**（126,241 顶点 / 117,650 面），**0/705 含 UV**（15 个纯色材质 `M00..M14`），0 个 `UsdPhysics.Joint`，但**自带清晰的 16 节点嵌套 Xform 树（`Joint_00..Joint_15`）**：主链 `Joint_00→…→Joint_07`（底盘/升降/6 轴臂/末端）+ 4 条底盘轮腿分支（`Joint_08/09`、`10/11`、`12/13`、`14/15`），可直接转换为可动 MJCF。
>   - `Factory.usd`：`8.40×16.40×7.20 m`，8 Mesh（1,038 顶点 / 1,051 面），8/8 含 `st` UV，6/6 贴图完好（含 3 个带 `GeomSubset` 多材质网格）。
>   - `Office.usd`：`4.40×8.40×3.50 m`，8 Mesh（264 顶点 / 314 面），8/8 含 `st` UV，5/5 贴图完好（含 3 个带 `GeomSubset` 多材质网格）。
>   - `interior_baked/无标题.usdc`：`104.66×44.60×5.97 m`（注意世界包围盒 **Z 最小值约 `4.70 m`**，放置机器人时需对齐地面），12 Mesh（79,302 顶点 / 31,854 面），8/12 含 `UVMap`，9/9 贴图引用完好（8 张独立 CompleteMap）。

---

## 5. 当前本机环境基线

- **操作系统**：Windows
- **GPU**：NVIDIA GeForce RTX 4070 Ti（12 GB VRAM，驱动 610.88，CUDA UMD 13.3）
- **磁盘空间**：`E:` 盘剩余约 `1520.4 GB`（约 1.52 TB）
- **视频编码**：`ffmpeg` 已支持 `h264_nvenc`、`hevc_nvenc`、`av1_nvenc`、`libx264`、`libsvtav1`
- **项目隔离环境（可跨机复现）**：已通过 `uv`（`pyproject.toml` + `uv.lock`）建立 `.venv`（CPython `3.11.15`），核心已装：
  - `usd-core 26.11`（`pxr`）
  - `mujoco 4.2.0`（系统 Python 3.13 另装有 `mujoco 3.8.1`）
  - `sapien 3.0.3`（Vulkan PBR 渲染验证，**注意 Windows C++ 层不支持中文路径**）
  - `pyarrow 27.0.0`、`pandas 3.1.2`、`numpy 2.4.6`、`scipy 1.17.1`
  - `opencv-python 5.1.0.95`、`pillow 13.0.0`、`pyyaml 6.0.5`、`tqdm 4.70.2`
- **尚未安装**：NVIDIA Isaac Sim / Isaac Lab、Blender、`lerobot`（可按需追加）。

---

## 6. 边界条件确认状态

1. **“2000 小时”统计口径**：✅ **已确认** = 各相机视频总时长累加 **2000 小时**（6 相机 ≈ 333.3 小时仿真时长）。
2. **交付截止与协同**：✅ **已确认** = **2026-12-30 交付**；周一（12-28）起增派其他电脑协同并行，本机先跑通完整可复用管线。
3. **输出规格要求**：🟡 **已初定 `1280×720 @ 30fps`**（见 [video_spec_720p30.png](references/video_spec_720p30.png)）；**深度图大概率需要**，待领导最终拍板编码与落盘格式。
4. **喷涂/打磨动态视觉效果**：✅ **已确认** = 能做到最好，做不到优先保证机器人动作到位。
5. **机器人资产状态**：✅ **已大幅升级** = 新增 `mjcf.zip`，同时自带高质量的**打磨 + 喷涂双机型完整 MJCF**（含 4 轮舵轮底盘、2 级升降 + 8 节联动风琴罩、6 轴臂、末端工具及 160L 供料站）以及 `IsaacRobotAPI` USD payload；`P320_Max.usd` 亦可备用。
6. **渲染引擎选型**：⏳ **对比评估中** — 已完成 MuJoCo 4.2 OpenGL 与 SAPIEN 3.0.3 Vulkan PBR 的 **720p30 × 6 相机**实测出图与测速，详见 [RENDERER_COMPARISON.md](RENDERER_COMPARISON.md)。
