# 墙面交付专题项目

本项目目标是在仿真环境中通过**无头渲染（Headless Rendering）+ 多路并行**方式，批量生成 **2000 小时**的墙面作业视频，并同步记录机器人运动与关节数据，最终按 **LeRobot v3.0** 数据集标准组织交付。

## 目录结构

```text
墙面交付/
├── README.md                          # 项目总览与目录导航（本文件）
├── docs/                              # 项目文档与参考资料
│   ├── PROJECT_BACKGROUND.md          # 项目背景、需求、规范、资产清单与环境基线
│   ├── ARCHITECTURE_PROPOSAL.md       # 技术方案思考、量化账本与分阶段路线图
│   ├── manuals/                       # 机器人产品使用手册
│   │   ├── (新）丰坦喷涂机器人6米机型-产品使用手册V4.0(1).docx
│   │   └── 3.2M2.8代用户手册.docx
│   └── references/                    # 交付规范截图与实机参考视频
│       ├── lerobot_v3_format_spec.png # 群内确认的 LeRobot v3.0 格式样例截图
│       ├── ref_grinding_robot_site.mp4       # 打磨机器人现场参考视频（1280×720@30fps, 85.2s）
│       ├── ref_grinding_robot_site_thumb.jpg # 打磨机器人参考视频缩略图
│       └── ref_orbbec_gemini336l_rgbd.mp4    # Orbbec Gemini 336L RGB-D 参考视频（1280×720@21fps, 5.7s）
├── assets/                            # 原始压缩包与解压后的 USD 资产
│   ├── raw_archives/                  # 原始压缩包备份（勿删）
│   │   ├── USD_Models.zip
│   │   └── USD(1).zip
│   ├── robots/
│   │   └── P320_Max/
│   │       └── P320_Max.usd           # 喷涂机器人 USD 模型
│   └── scenes/
│       ├── factory_office/            # 工厂与办公室场景（含 textures/ 下 11 张贴图）
│       │   ├── Factory.usd
│       │   ├── Office.usd
│       │   └── textures/
│       └── interior_baked/            # 室内烘焙贴图场景（含 textures/ 下 8 张 CompleteMap）
│           ├── 无标题.usdc
│           └── textures/
├── configs/                           # 点位、相机、工艺轨迹与随机化配置（待建）
├── scripts/                           # USD 体检、轨迹控制、无头渲染与打包脚本（待建）
└── outputs/                           # 渲染输出与 LeRobot v3.0 数据集产物（待建）
```

## 文档入口

- [项目背景与资产说明](docs/PROJECT_BACKGROUND.md) — 需求目标、LeRobot v3.0 规范、机器人与相机背景、资产映射与本机环境基线。
- [技术方案与落地建议](docs/ARCHITECTURE_PROPOSAL.md) — 2000 小时量化账本、渲染引擎与并发架构、USD 绑定与 IK 控制策略、多样性设计及分阶段路线图。

## 当前进度

- [x] 完成项目目录标准化整理、原始文件归档及 USD 资产安全解压（保留贴图相对路径）。
- [x] 完成项目背景记录与初步技术方案文档。
- [ ] 待确认 5 项关键边界条件（见 `docs/PROJECT_BACKGROUND.md` 第 6 节）。
- [ ] 待执行 `P320_Max.usd` 关节/层级结构体检及最小 1 分钟 6 相机无头渲染 POC。
