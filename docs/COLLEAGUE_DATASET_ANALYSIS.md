# 同事 `datasetTest1.zip` 数据格式与性能分析

> 分析时间：2026-12-26  
> 源文件：`e:\项目\墙面交付\datasetTest1.zip`（190.3 MB，原始包保留在根目录未改动）

## 1. 基线画质已获领导确认（重要里程碑）

根据沟通截图，技术中心-安连武已对 **MuJoCo 4.2 + 烘焙大厅的基线 720p 渲染图**明确回复：**“可以”交付**。

- 因此，后续新增的**无气喷涂雾化效果**和**墙面微纹理 + 实时上色**均定位为**独立可开关的加分实验**（隔离在 `scripts/render_spray_fx_preview.py` 与 `outputs/poc/fx_eval/`）；
- 若用户审片认为效果不佳，**一键关闭/撤回即可无损回到领导已批准的基线方案**。

---

## 2. 同事 `datasetTest1.zip` 实测概况

- **生成引擎**：NVIDIA Isaac Sim（RTX 4060 Ti，单视口 `1280×720`）
- **实测耗时与吞吐**：**31 分钟现实时间 → 5 分钟仿真 / 5 路相机 = 25 分钟视频**（即 **`0.81×` 实时**，且显存/资源限制导致**无法再多开第二个进程**）
  - 对比：照此速度单台 4060 Ti 跑完 2,000 小时视频需要约 **2,480 小时（103 天）**；即便 10 台同时跑也要 10+ 天，**12/30 死线前不可能仅靠 Isaac Sim 完成**。
- **数据规模**：`9,000` 帧（300 秒 @ 30 fps），共 5 路 1280×720 H.264 MP4，总体积 `190.3 MB`：
  - `FollowCamera`: 53.20 MB
  - `RightCamera`: 37.19 MB
  - `LeftCamera`: 34.32 MB
  - `TopCamera`: 34.49 MB
  - `BackCamera`: 31.71 MB

> **顺便检查出的两个小瑕疵（抽帧观察）**：  
> - `FollowCamera` 20s 与 120s 抽帧构图非常漂亮（肩侧俯拍机械臂 + 蓝喷嘴 + 沉稳灰墙对比度），但该段 5 分钟视频没有明显墙面纹理/喷雾变化，且缺失 `wrist` 特写视角；  
> - `LeftCamera` 120s 画面质感极佳（软阴影与地面反射很真实），但机器人占画幅较小。

---

## 3. 完整结构与字段清单

```text
datasetTest1/
├── data/chunk-000/file-000.parquet          # 9,000 行, 464 KB
├── meta/
│   ├── info.json                            # LeRobot v3.0, fps=30, 17 个 feature
│   ├── stats.json                           # 含 min/max/mean/std/count + q01/q10/q50/q90/q99
│   ├── tasks.parquet                        # task_index, task
│   └── episodes/chunk-000/file-000.parquet  # 199 列（含单集视频时间索引与 stats/* 列）
└── videos/
    ├── observation.images.BackCamera/chunk-000/file-000.mp4
    ├── observation.images.FollowCamera/chunk-000/file-000.mp4
    ├── observation.images.LeftCamera/chunk-000/file-000.mp4
    ├── observation.images.RightCamera/chunk-000/file-000.mp4
    └── observation.images.TopCamera/chunk-000/file-000.mp4
```

**`observation.state` / `action`（11 维 float32）：**
```text
[base_x_m, base_y_m, base_z_m, lift_m,
 ArmBaseSwivel_offset_rad, ShoulderLink_offset_rad, UpperArmLink_offset_rad,
 ElbowAndForearmLink_offset_rad, WristLink_offset_rad, SprayGunAssembly_offset_rad,
 spray_active]
```

**每路相机额外记录世界位姿（`float32[7]`）：**
```text
observation.camera_pose.<CamName>: [x_m, y_m, z_m, qx, qy, qz, qw]
```

---

## 4. 值得我们直接吸收到量产 LeRobot v3.0 导出器的 5 项设计

1. **增加 `observation.camera_pose.<CamName>`（7 维世界位姿）**：方便下游算法直接做多视角几何重投影、3D 标注或与深度图融合；
2. **`meta/info.json` 补全 `splits: {"train": "0:N"}` 与 `video.is_depth_map` 布尔标志**：完全对齐官方 LeRobot v3.0 Schema；
3. **`meta/stats.json` 补全分位数 `q01 / q10 / q50 / q90 / q99`**：便于训练侧做稳健归一化；
4. **`meta/episodes/chunk-000/file-000.parquet` 写入单集 `stats/*` 列**：完整兼容最新 LeRobot v3.0 读取器；
5. **参考其 `FollowCamera` 俯拍视角与沉稳灰墙对比度**：既保留机械臂大幅动作可见性，又让蓝色喷嘴与白色喷雾/漆面更醒目。
