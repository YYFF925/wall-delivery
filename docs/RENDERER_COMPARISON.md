# 渲染引擎选型对比报告（720p @ 30fps × 6 相机实测）

> 测试日期：2026-12-26  
> 测试硬件：NVIDIA GeForce RTX 4070 Ti（12 GB VRAM）  
> 目标规模：**视频总时长 2000 小时**（`1280×720 @ 30fps` = **2.16 亿相机帧**；6 相机 = **333.3 小时仿真**）  
> 交付死线：**2026-12-30（倒计时 4 天，周一 12/28 起增派多机协同）**

## 1. 实测对比图（可点击查看原图）

- **并排总对比图**：[compare_mujoco_vs_sapien_720p.png](../outputs/poc/render_compare/compare_mujoco_vs_sapien_720p.png)
- **MuJoCo 4.2.0 OpenGL**：[打磨 720p](../outputs/poc/render_compare/sander_mujoco_720p.png) · [喷涂 720p](../outputs/poc/render_compare/spray_mujoco_720p.png) · [打磨深度伪彩](../outputs/poc/render_compare/sander_mujoco_depth_720p.png)
- **SAPIEN 3.0.3 Vulkan PBR**：[打磨 720p](../outputs/poc/render_compare/sander_sapien_pbr_720p.png) · [喷涂 720p](../outputs/poc/render_compare/spray_sapien_pbr_720p.png) · [打磨深度伪彩](../outputs/poc/render_compare/sander_sapien_depth_720p.png)
- **原始基准 JSON**：[benchmark_results.json](../outputs/poc/render_compare/benchmark_results.json)

---

## 2. 本机实测吞吐与 2000 小时耗时账本（单进程基准）

测试条件：真实 `fengtan_p320_sander.xml`（90 网格 / 29 关节）与 `fengtan_p320_spray.xml`（87 网格 / 27 关节），**6 路 `1280×720` 相机 × 30 仿真步 = 180 相机帧**：

| 引擎与机器人 | 纯 RGB 吞吐 (cam-fps) | 相对 30fps 倍速 | RGB+D 吞吐 (pairs/s) | 相对 30fps 倍速 | 单机单进程跑完 2000h（RGB / RGB+D） | 4 台同级电脑并行（RGB / RGB+D） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **MuJoCo 4.2 OpenGL**（打磨） | **521.2** | **17.37×** | **97.2** | **3.24×** | 115 h / 617 h | **28.8 h / 154 h** |
| **MuJoCo 4.2 OpenGL**（喷涂） | **524.7** | **17.49×** | **98.0** | **3.27×** | 114 h / 612 h | **28.6 h / 153 h** |
| **SAPIEN 3.0.3 PBR**（打磨） | 72.3 | 2.41× | 48.6 | 1.62× | 830 h / 1,235 h | 207 h / 309 h |
| **SAPIEN 3.0.3 PBR**（喷涂） | 73.2 | 2.44× | 52.1 | 1.74× | 820 h / 1,152 h | 205 h / 288 h |

> **关键优化洞察（MuJoCo RGB+D 为何从 524 掉到 98？）**  
> 本次基准脚本使用了最朴素的两次 `update_scene() + render()`（分别渲染 RGB 和 Depth），导致场景同步与绘制做了两遍。工程落地时可进一步通过**同 pass OpenGL 深度缓冲直读（或单场景多相机优化 + 单卡多进程）**显著拉近 RGB+D 与纯 RGB 的速度差距。  
> 另注意：上述耗时尚未计入 `ffmpeg NVENC` 异步编码开销（异步管道下 NVENC 通常不成为瓶颈，将在 1 分钟 POC 中实测确认）。

---

## 3. 四大候选方案综合评估

| 维度 | **1. MuJoCo 4.2 OpenGL** | **2. MuJoCo + SAPIEN 3 Vulkan PBR** | **3. MuJoCo + Blender 4.x EEVEE Next** | **4. NVIDIA Isaac Sim / Isaac Lab** |
| --- | --- | --- | --- | --- |
| **基础画质（720p）** | 干净锐利、工业感强；Blinn-Phong 光栅化，**加载烘焙 `CompleteMap` 场景后观感会显著提升** | PBR 金属/粗糙度、柔和阴影、高光质感明显更细腻（注：测试图中墙面高光过曝仅为测试点光偏近） | 影视级实时光栅化，原生读取 USD + 贴图，材质最丰富 | **天花板**，光追/RTX PBR，物理与视觉完全统一 |
| **真实吞吐（6 路 720p）** | **极快（520+ cam-fps / 17.5×）** | 中等（~73 cam-fps / 2.4×） | 偏慢（预计 10–40 cam-fps，受 Python 同步开销拖累） | 重负载（RTX 12GB 显存 6 路 720p 吃紧，难超实时） |
| **Depth 深度图** | 原生支持，几何精度高 | 原生 `Position` 通道，几何精度高 | 原生 Z-Pass，需要导出合成 | 原生 Replicator Depth |
| **现有资产契合度** | `mjcf.zip` 双机型**零报错直载**；场景 USD 需转 MJCF/OBJ+PNG（仅 19 张贴图，成本极低） | 需处理 `mesh_pos/mesh_quat` 逆变换对齐（已验证）；**Windows C++ 层不支持中文路径** | 需从 MuJoCo 导动画再在 Blender 重建，工程胶水多 | `mjcf.zip` 内**已有 `IsaacRobotAPI` USD payload** + 3 个原生 USD 场景 |
| **部署与周一多机协同** | **极佳**：`uv sync` 1–2 分钟一键复现，无路径限制 | **较好**：`uv sync` 可装，但**全员仓库必须放在纯英文路径** | 一般：每台机需安装 ~350MB 便携 Blender | **极差**：20GB+ 下载、驱动/显存挑剔，周一部署极易翻车 |
| **能否在 12/30 前交付 2000h** | **✅ 最稳妥**（4 机纯 RGB 仅 ~29h，优化深度后也能赶上） | ⚠️ 需 12–20+ 张显卡或降帧率/降分辨率 | ❌ 4 天内风险极高 | ❌ 除非周一现成提供多台已装好 Isaac Sim 的高显存服务器 |

---

## 4. 工程选型建议

1. **保底与主力推荐：MuJoCo 4.2.0 OpenGL + 烘焙 `CompleteMap` 场景（+ 优化单 pass RGB+D）**
   - 从实测 720p 对比图可以看到，`fengtan_p320_sander` 与 `fengtan_p320_spray` 自身的建模精度极高（钣金、控制按钮、警示灯、风琴罩、协作臂、打磨盘/喷枪细节丰富），在 MuJoCo 4.2 下**基础观感已经相当干净耐看**；
   - 一旦把 `interior_baked`（自带 8 张烘焙光照贴图）、`Factory`、`Office` 真正装进去，视觉效果会远超本次的纯色盒子测试房，同时保留 **17× 以上的超实时速度**，是 **12/30 按时交付 2000 小时唯一稳妥的底座**。
2. **备选加分项：SAPIEN 3.0.3 Vulkan PBR（仅在画质明确不达标且算力充裕时启用）**
   - 如果看过对比图后觉得“必须有更真实的金属反光与软阴影”，SAPIEN 3 是最轻量且纯 Python 可装的 PBR 方案（但需提前确认：能调来足够多显卡，且所有机器工程目录放在纯英文路径如 `D:\wall_delivery`）。
3. **Isaac Sim 何时启用？**
   - 仅当确认**周一提供的多台机器已经预装好 Isaac Sim 且显存 ≥ 24GB** 时，才考虑直接复用 `mjcf.zip` 中的 `IsaacRobotAPI` payload 与原生 USD 场景；本机 4070 Ti 12GB 不建议押宝从零部署 Isaac Sim。

---

## 5. 下一步建议

请用户先直接打开 [compare_mujoco_vs_sapien_720p.png](../outputs/poc/render_compare/compare_mujoco_vs_sapien_720p.png) 对比观感并拍板引擎。确认后，立即推进：
1. 把 `interior_baked`（对齐 Z 地面至 0）、`Factory`、`Office` 的贴图与几何导入所选引擎，先拍一张**“真实室内场景 + 双机型机器人”的 720p 实景效果定妆照**（让同事/领导一眼确认画质够不够）；
2. 跑通 **1 分钟 × 6 相机 × 720p30（RGB+Depth）+ NVENC 管道编码 + LeRobot v3.0 原子打包 POC**，同步测算单卡多进程最优并发度。
