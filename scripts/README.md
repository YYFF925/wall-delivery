# 脚本目录（scripts）

后续规划存放以下模块脚本：
- `inspect_usd.py`：检查 `P320_Max.usd` 及场景 USD 的层级、单位、贴图引用与关节绑定状态；
- `trajectory_planner.py`：参数化墙面作业轨迹与 IK 求解；
- `render_worker.py`：无头渲染多相机并同步记录关节数据（输出单 Episode 原子包）；
- `assemble_lerobot_v3.py`：汇总切片产物、生成 `meta/` 统计与索引并校验对齐性；
- `qc_validate.py`：帧数/行数一致性检查、坏帧检测与 LeRobot 官方加载回读测试。
