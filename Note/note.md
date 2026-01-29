# 自用笔记（RoboTwin 数据收集 / DemoGen 增强 / CycleManip 循环任务）

> 融合三篇论文的实践经验：
> - [RoboTwin 2.0](https://arxiv.org/html/2506.18088v2): 仿真数据收集框架（domain randomization）
> - [DemoGen](https://arxiv.org/html/2502.16932v1): 合成演示生成（空间增强 + TAMP）
> - [CycleManip](https://arxiv.org/html/2512.01022v1): 循环任务操作（historical modeling）

## 核心流程（三系统整合）

```
┌─────────────────────────────────────────────────────────────────┐
│ [1. RoboTwin数据收集] → [2. DemoGen空间增强] → [3. 策略训练]   │
│      │                       │                      │             │
│   脚本策略                TAMP-based生成          DP3/RDT/Pi0   │
│   endpose记录             IK合成joint_action      循环任务支持  │
│      │                       │                      │             │
│   loop_counter            L2 validation           CycleManip框架│
│   (循环计数)               (质量控制)              (历史建模)    │
└─────────────────────────────────────────────────────────────────┘
```

## 关键结论速记（跨系统集成点）
### 2026-01-30 更新（可视化/链路统一）
- DemoGen 端全链路统一为 `end_pose`（生成/写盘/IK/可视化均不再使用 state/action）
- `compare_endpose.py` 增强：重合点紫色、时间分层、新点覆盖旧点、旧点渐隐（最小不透明度>0）
- `auto_visualize_dataset.py` 已同步上述 endpose 渲染逻辑，并降低播放速度（FPS=6）

### 1. endpose→joint_action映射（RoboTwin + DemoGen）

**RoboTwin采集**：
- `endpose`：观测量（`robot.get_*_endpose()`）
  - 世界坐标系 xyz + rpy + gripper
  - 左右臂各7维，拼成14维
- `joint_action`：执行记录（`robot.get_*_arm_jointState()`）
  - drive_target（关节驱动目标）
  - 来自实时关节状态读取
- **规划过程**：pose→joint在`planner.plan_path`完成
  - 使用Mplib/Curobo motion planner
  - 输出关节轨迹用于执行

**DemoGen增强**：
- **输入**：RoboTwin的endpose轨迹（源演示）
- **处理**：
  - Motion段：motion planning（IK + 插值）
  - Skill段：刚体变换（跟随物体）
- **输出**：IK合成的`/joint_action/vector`（用于训练）
- **质量保证**（实践核心，论文未涉及）：
  - L2 validation：0.214±0.069 rad（平均误差）
  - Threshold：ik_l2_threshold=0.9
  - Resampling：~10% retry rate
  - Result：100% pass rate

**训练使用**：
- State：endpose（观测）
- Action：joint_action/vector（IK合成，监督信号）
- **语义对齐**：DemoGen论文假设EE-space，RoboTwin实践用joint-space

### 2. 空间增强策略（DemoGen核心）

**论文理论**（Sec IV-C, IV-D）：
- **TAMP-based Action Generation**：
  - Motion段：自由空间移动，用motion planning重规划
  - Skill段：接触式操作，整体刚体变换
  - 手部命令：空间不变
- **Point Cloud Synthesis**：
  - to-do阶段：物体静止，按初始配置变换
  - doing阶段：物体与EE合并，随proprioception变换
  - done阶段：保持最终状态
- **Spatial Generalization发现**（论文Figure 2-3）：
  - 有效范围 ≈ 演示配置的并集
  - 需要足够覆盖workspace才能泛化

**实践配置**：
- **增强范围**（收窄后）：
  - `trans_range: [[-0.05, -0.05], [0.05, 0.05]]`（±5cm）
  - 原始范围过大（±10-20cm）导致IK多解问题
- **Point Cloud处理**：
  - 单视角RGBD（Intel RealSense L515/D435）
  - Grounded SAM分割首帧物体
  - DBSCAN去噪 + FPS降采样（512/1024点）
- **IK配置**：
  - `ik_urdf_path`：ARX-X5 URDF
  - `ik_end_link_name`：link6（**非camera_joint**）
  - `ik_l2_threshold: 0.9`（质量控制阈值）

**关键风险与解决**：
- ⚠️ **IK多解问题**（论文未涉及）：
  - 原因：增强范围过大，endpose偏差超IK可靠范围
  - 现象：joint2跳变~4 rad（310-332°）
  - 解决：收窄trans_range + L2 validation + resampling
- ⚠️ **Mask/Camera不匹配**：
  - 原因：相机参数配置错误
  - 解决：可视化验证（debug_masks目录）

### 3. 循环任务支持（CycleManip）

**论文核心技术**（Sec 3）：
- **Historical Perception**（有效历史感知）：
  - **Cost-aware sampling strategy**：
    - 低开销观测（proprioception）：dense sampling（所有历史帧）
    - 高开销观测（point cloud/RGB）：heuristic sampling（指数采样）
  - **实践选择**：
    - 低开销：pose difference of end-effector（突出循环特性）
    - 高开销：point cloud（FPS降采样1024点）
    
- **Historical Understanding**（有效历史理解）：
  - **Multi-task learning**：预测当前进度（10-way classification）
  - 避免特征收敛到局部最优（论文Figure 2(b)问题）
  - 联合学习：manipulation + cycle-stage prediction

**RoboTwin数据支持**：
- **loop_counter字段**：记录当前完成的循环次数
  - 数据收集时自动更新
  - 训练时提供progress ground truth
- **loop_times字段**：目标循环次数（顶层dataset）
- **循环定义**：预定义单次循环的起止点（initiation/termination）

**评估系统**（CycleManip Benchmark）：
- **接触任务**：state-machine collision detection
  - 例：block hammering（锤击检测）
- **非接触任务**：peak detection（基于物体pose轨迹）
  - 例：bottle shaking（摇晃检测）
- **指标**：
  - Success Rate：任务完成 + 循环次数正确
  - Cycle Count Deviation：循环次数偏差
## 主要脚本/模块路径

**DemoGen 入口脚本**：
- `/home/liaohaoran/code/DemoGen/scripts_sh/demogen.sh`
  - 通用入口，支持 extract/wait_mask/gen/all 四个阶段
  - 用法：`bash demogen.sh <task> <src_task> <src_config> <ep_idx> gen test random 100 False`
- `/home/liaohaoran/code/DemoGen/scripts_sh/bbhl_demogen.sh`
  - BBHL 任务专用一键脚本（假设 mask 已就绪）
  - 用法：`./scripts_sh/bbhl_demogen.sh 100 false`（100 条，不渲染）
  - 用法：`./scripts_sh/bbhl_demogen.sh 100 true`（100 条，渲染 MP4/GIF/PNG）

**DemoGen 核心实现（当前目录）**：
- `/home/liaohaoran/code/DemoGen/demo-generation/demogen.py`
- `/home/liaohaoran/code/DemoGen/demo-generation/utils/*`
- `/home/liaohaoran/code/DemoGen/demo-generation/tools/*`
- `/home/liaohaoran/code/DemoGen/demo-generation/config/*`

**调试/可视化工具**：
- `/home/liaohaoran/code/DemoGen/scripts/visualize/*`
- `/home/liaohaoran/code/DemoGen/scripts/validate/*`
- `/home/liaohaoran/code/DemoGen/real_world/pcd_visualizer/`（点云可视化）

**RoboTwin 数据采集**：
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

**RoboTwin采集格式**：
- `observation/<camera>/{rgb, depth, seg...}`：多相机观测
- `joint_action/{left_arm, left_gripper, right_arm, right_gripper, vector}`：
  - vector (T, 14)：左右臂拼接（训练监督信号）
  - 来源：`robot.get_*_arm_jointState()` drive_target
- `endpose` (T, 14)：左右臂末端位姿（xyz+rpy+gripper）
- `pointcloud`（可选）：场景点云
- `third_view_rgb`（可选）：第三视角
- `loop_counter` (T,)：当前完成循环次数（CycleManip支持）
- `loop_times`：目标循环次数（顶层dataset）
- `object_pos/<obj_name>` (T, 7)：物体pose（xyz+quat）

**DemoGen输出格式**（与RoboTwin对齐）：
- `endpose` (T, 14)：空间增强后的endpose
- `joint_action/vector` (T, 14)：IK合成（**与源dtype严格匹配**）
- `pointcloud` (T, N, 3)：合成点云（to-do/doing/done三阶段）
- `observation/*`：保留相机观测（如果源有）
- **不再写**：`/action`（顶层），`demogen_*` attrs
- **质量保证**：L2 validation通过才写盘

## 论文链接与资源

**三篇核心论文**：
1. **DemoGen**：
   - 论文：https://arxiv.org/html/2502.16932v1
   - 项目页：https://demo-generation.github.io/
   - 核心：Spatial generalization via synthetic data
   
2. **RoboTwin 2.0**：
   - 论文：https://arxiv.org/html/2506.18088v2
   - 项目页：http://robotwin-platform.github.io/
   - Leaderboard：http://robotwin-platform.github.io/leaderboard
   - 核心：Scalable data generation + domain randomization
   
3. **CycleManip**：
   - 论文：https://arxiv.org/html/2512.01022v1
   - 项目页：https://cyclemanip.github.io/
   - 核心：Cyclic task manipulation via historical modeling

## IK 质量控制与重采样机制（DemoGen + RoboTwin集成）

### 问题回顾：训练时右臂折叠/抖动

**现象**：训练阶段右臂在接近目标块时出现折叠/抖动

**根本原因**：空间增强范围过大导致 IK 多解问题
- **论文vs实践差异**：
  - **DemoGen论文**：假设operational space control（直接用EE pose）
  - **RoboTwin实践**：使用joint space control（需IK合成joint_action）
  - **论文未涉及**：IK质量问题（这是实践核心痛点）
  
- **触发条件**：
  - 原始 `trans_range: [[-0.1,-0.2],[0.1,0.15]]`（过大）
  - Frame 57 处 endpose 偏差达 0.07~0.16m（超出IK可靠范围）
  - IK 求解器跳入替代解空间：joint2 从 ~0 rad 跳到 ~3.6-4.0 rad
  - 总偏差 5.4~5.8 rad（310~332°），物理上不可能

- **理论分析**（DemoGen论文Sec III）：
  - 空间泛化有效范围 ≈ 演示配置并集（Figure 2实验）
  - 超出范围会导致spatial generalization失败
  - **实践扩展**：超出范围还会导致IK多解问题（论文未考虑）

### 解决方案
1. **收窄增强范围**：
   - `target` 范围缩小至 `[[-0.05,-0.05],[0.05,0.05]]`（减少 66%）
   - 平均 L2 从 0.83 → 0.55 → 0.21 rad（改善 74%）

2. **完整重采样机制**（参考 RoboTwin 数据收集）：
   - **流程**：生成 → 保存 → 验证 L2 → 不合格则删除并重新生成
   - **位置**：`augment_two_stage.py` 第 420-480 行
   - **验证函数**：`hdf5_io.py::validate_episode_l2()`
   - **配置参数**：`ik_l2_threshold: 0.9`（右臂 6 关节平均 L2 阈值）
   - **无需 seed 池**：每次重试用 `ctx._reset_episode_seed()` 重置
   - **无 max_retries**：持续重试直到满足质量要求

3. **验证结果**（20 条数据测试）：
   - 数据质量：100% 满足 L2 ≤ 0.9
   - 平均 L2：0.214 ± 0.069 rad
   - 最大 L2：0.384 rad
   - 重试率：约 10%（平均 0.1 次/episode）

### 关键文件
- **配置**：`demo-generation/config/beat_block_hammer_loop_1.yaml`
- **核心逻辑**：`utils/augment/augment_two_stage.py`
- **验证函数**：`utils/io/hdf5_io.py`
- **可视化工具**：`tools/auto_visualize_dataset.py`

## 可能需要回看/验证点
- joint_action 是否需要从 real qpos 记录：`robot.get_*_real_jointState()`
- 任务中 endpose 作为目标 pose 的具体构造：查看具体 loop env（例如 `shake_bottle_loop.py` 等）

