# 自用笔记（RoboTwin 数据收集 / CycleManip / endpose→joint_action）

## 关键结论速记
- **endpose→joint_action 没有直接映射**：
  - endpose 是观测；joint_action 是执行过程的关节驱动目标记录。
  - 真正的 pose→joint 在规划器里完成（`planner.plan_path`）。
- joint_action 读取来源：`robot.get_left_arm_jointState / get_right_arm_jointState`（drive_target）。
- endpose 保存格式：左右臂各 7 维（xyz + rpy + gripper），拼成 14 维。

## 主要脚本/模块路径
- 入口脚本（loop 采集）：
  - `/home/liaohaoran/code/RoboTwin/collect_data_loop.sh`
  - `/home/liaohaoran/code/RoboTwin/script/collect_data_loop.py`

- 核心环境与采集：
  - `/home/liaohaoran/code/RoboTwin/envs/_base_task.py`
    - `get_obs()`：组装 `observation / joint_action / endpose / pointcloud / loop_counter / object_pos`
    - `_take_picture()`：每帧缓存 `.cache/episodeX/*.pkl`
    - `merge_pkl_to_hdf5_video()`：缓存转 HDF5 + 视频
    - `save_traj_data()`：保存规划轨迹 `left/right_joint_path`
    - `save_loop_times()`：写 HDF5 `loop_times`

- 规划器与 kinematics：
  - `/home/liaohaoran/code/RoboTwin/envs/robot/planner.py`
    - `MplibPlanner.plan_path / plan_pose / plan_screw`
    - `CuroboPlanner.plan_path / plan_batch`
  - `/home/liaohaoran/code/RoboTwin/envs/robot/robot.py`
    - `left_plan_path/right_plan_path`
    - `get_left_endpose/get_right_endpose`
    - `get_left_arm_jointState/get_right_arm_jointState`

- PKL→HDF5：
  - `/home/liaohaoran/code/RoboTwin/envs/utils/pkl2hdf5.py`
    - `parse_dict_structure` / `append_data_to_structure`
    - `create_hdf5_from_dict`

## endpose vs joint_action 采样链路
1. 任务生成目标 pose（end-effector/gripper pose）。
2. `Base_Task.left/right/together_move_to_pose` → `Robot.left/right_plan_path` → `planner.plan_path` 生成关节轨迹。
3. 执行时 `take_dense_action` 和 `_take_picture` 触发 `get_obs`：
   - endpose 来自 `robot.get_*_endpose()`（世界系 + rpy）。
   - joint_action 来自 `robot.get_*_arm_jointState()`（drive_target）。

## 数据结构速记（PKL/HDF5）
- `observation/<camera>/{rgb, depth, seg...}`
- `joint_action/{left_arm, left_gripper, right_arm, right_gripper, vector}`
- `endpose`：14 维
- `pointcloud`（可选）
- `third_view_rgb`（可选）
- `loop_counter`
- `object_pos/<obj_name>`：每物体 7 维 pose
- `loop_times`：写入 HDF5 顶层 dataset

## CycleManip / 项目链接
- 论文（HTML）：https://arxiv.org/html/2512.01022v1
- 项目页（主页/资源）：https://cyclemanip.github.io/

## 可能需要回看/验证点
- joint_action 是否需要从 real qpos 记录：`robot.get_*_real_jointState()`
- 任务中 endpose 作为目标 pose 的具体构造：查看具体 loop env（例如 `shake_bottle_loop.py` 等）

