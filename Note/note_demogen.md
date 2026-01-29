# DemoGen 自用笔记（流程/风险点/核对项）

> 目的：记录 DemoGen 当前流程、关键模块、常见问题点与待排查项。内容面向自己，方便后续排错。
> 论文：[DemoGen arXiv](https://arxiv.org/html/2502.16932v1) - Synthetic Demonstration Generation for Data-Efficient Visuomotor Policy Learning

## 核心理念（论文 vs 实践）
**论文定位**：从单个人类演示生成空间增强数据，提升空间泛化能力（Spatial Generalization）
- **核心发现**（Sec III，Figure 2-3）：visuomotor policy的空间有效范围 ≈ 演示配置的并集
- **解决方案**：synthetic data generation避免重复人工采集

**核心技术**：
1. **Action Generation**（Sec IV-C）：TAMP-based
   - Motion segments：自由空间移动，用motion planning（IK+插值）
   - Skill segments：接触式操作，整体刚体变换
2. **Observation Generation**（Sec IV-D）：3D point cloud + segment-and-transform
   - to-do/doing/done三阶段
   - 单视角RGBD + SAM mask分割
3. **Spatial Augmentation**：从一个演示生成多个空间配置

**实践集成要点**：
- ✅ **已实现**：motion/skill分段，点云三阶段合成，IK backend
- ⚠️ **扩展点**：IK质量控制（论文未涉及，RoboTwin实践核心）
- ⚠️ **限制**：当前仅平移增强，未实现旋转增强（论文支持SE(3)完整变换）

## 运行环境（集群）
- **DemoGen 代码库**：先 `conda activate demogen`
- **注意**：在集群上跑命令时，尽量拆分步骤；若必须长命令，请在命令中加入中文注释与输出提示，便于沟通与追踪。

## 0. 你刚刚补充的真实数据结构（关键）
- 真实 `episode*.hdf5` **有 action**，但位于 **`/joint_action/*` 组**：
  - `joint_action/left_arm`
  - `joint_action/right_arm`
  - `joint_action/left_gripper`
  - `joint_action/right_gripper`
  - `joint_action/vector`
- 当前 DemoGen 行为（**全链路统一 end_pose**）：
  - 生成与保存阶段 **只使用 `end_pose`**（内部与写盘都不再出现 `state/action`）
  - `generated_episode` 仅包含：`end_pose` 与 `point_cloud`
  - `save_episodes()` 只读取 `end_pose`，写入 HDF5 的 `endpose` 数据集
  - `joint_action/vector` 仅在 `synth_joint_action_from_endpose: true` 且 `joint_action_synth_backend: ik` 时由 IK 合成
  - **不再复用源 `joint_action`**（与源数据彻底解耦）

参考 HDF5：
- `/home/liaohaoran/code/RoboTwin/data/beat_block_hammer_loop/loop1-8-all/data/episode0.hdf5`

已实际读取的顶层结构（episode0.hdf5）：
- top-level keys：`endpose`, `joint_action`, `loop_counter`, `loop_times`, `object_pos`, `observation`, `pointcloud`
- `joint_action/*` 形状（T=65）：
  - `left_arm` (65, 6) float64
  - `left_gripper` (65,) float64
  - `right_arm` (65, 6) float64
  - `right_gripper` (65,) float64
  - `vector` (65, 14) float64
- `endpose`：(65, 14) float64
- `observation` cameras：`head_camera`, `left_camera`, `right_camera`

---

## 1. DemoGen 当前主流程（脚本层）
入口：`scripts_sh/demogen.sh`
- extract → `export_frame.sh`（导出首帧RGB）
- wait_mask → `wait_mask.sh`（**使用Grounded SAM获取mask**，论文Sec IV-B）
- gen → `gen.sh`（核心生成流程，TAMP-based）

关键辅助脚本：
- `scripts_sh/common.sh`：
  - `resolve_source_h5()` 自动拼路径
  - `run_in_demogen_env` 控制 conda env
- `tools/h5_export_rgb.py`：导出首帧（mask 输入）
- `tools/demogen_cfg_info.py`：读取 config 获取 mask 名称
- `tools/check_generated_joint_action.py`：验 joint_action/vector 是否变化（IK质量控制）

**论文对应**（Sec IV-B Pre-processing）：
- Grounded SAM用于首帧物体分割
- 分割结果投影到3D点云（pixel-aligned depth → 3D projection）
- Clustering + FPS降采样（512/1024点）

---

## 2. DemoGen 核心模块（Python 侧）
入口：`scripts/core/gen_demo.py` → `demo-generation/demogen.py`

### 2.1 TAMP-based Action Generation（论文 Sec IV-C）
**论文理论**：
- **Trajectory Parsing**：
  - **Motion Segments**（运动段）：自由空间移动，需motion planning连接
  - **Skill Segments**（技能段）：接触式操作，整体刚体变换
  - 解析依据：物体mask（判断是否接触）
- **变换公式**：
  - Skill段：`A_EE_hat = A_EE * (T_O_k)^-1 * T_O_k'`（跟随物体变换）
  - Motion段：motion planning重规划（IK求解 + 线性插值）
  - Hand命令：空间不变（`a_hand_hat = a_hand`）

**实践实现**：
- Motion段：IK backend（`mink` library）+ 线性插值
- Skill段：SE(3)刚体变换（4x4 homogeneous matrix）
- **关键配置**：
  - `ik_urdf_path`：机器人URDF
  - `ik_end_link_name`：末端链路（link6，**非camera_joint**）
  - `ik_revolute_joint_names`：可旋转关节列表
  - `ik_use_orientation`：是否用姿态约束（默认true）

### 2.2 Point Cloud Observation Synthesis（论文 Sec IV-D）
**论文策略**（Figure 6）：
- **Segment-and-Transform**：
  - **to-do阶段**：物体静止，变换 `(T_O_k)^-1 * T_O_k'`
  - **doing阶段**：物体与end-effector合并，随proprioception变换 `(A_EE_t)^-1 * A_EE_hat_t`
  - **done阶段**：保持最终状态
- **优势**：
  - 3D点云易于空间变换（vs 2D图像的视角变化问题）
  - 物理过程准确反映（接触时物体与EE整体移动）
  - 最小化real-synthetic gap

**实践实现**：
- 单视角RGBD（Intel RealSense L515/D435）
- 裁剪workspace避免背景（`crop_box`参数）
- DBSCAN聚类去除噪点
- FPS降采样（512点仿真，1024点实物）
- **关键函数**：`get_objects_pcd_from_sam_mask()`

### 2.3 当前实现（RoboTwin集成）
关键逻辑：
- `_load_from_hdf5()`
  - 仅支持 HDF5 读取（移除 zarr 支持）
  - 仅加载 `endpose`，内部统一命名为 `end_pose`
  - replay buffer 仅存 `end_pose` 与 `point_cloud`
  - 输出不写顶层 `/action`（仅写 `/joint_action/vector`）
- `get_objects_pcd_from_sam_mask()`
  - 用 mask + 相机参数筛点云
  - **风险点**：mask/camera不匹配导致空点云（**已通过可视化验证解决**）
- `synth_joint_action_from_endpose` / `joint_action_synth_backend`
  - `none | ik`（RoboTwin 扩展，**DemoGen 论文未涉及**）
  - IK 逐帧生成关节角目标（轻量，无碰撞约束）
  - **质量控制**：L2 validation + resampling（见 Section 8，**RoboTwin 实践核心**）

- **action/state 语义控制（RoboTwin扩展）**
  - 当前实现已统一为 **end_pose-only**：不再对 action/state 做内部切换
  - 旧配置项 `action_source/state_source/action_repr` 仅用于兼容旧流程

---

## 3. 需要重点排查的风险点（优先级高）
### A) 动作语义与 IK 一致性（核心矛盾）
- **核心判断**：A 是当前最可能出问题的核心因素。
- 现状：训练监督依赖 `joint_action/vector`，而 DemoGen 目前通过 IK 从 `endpose` 合成。
- 结论：若 IK 合成与真实 RoboTwin 关节驱动分布不一致，会直接破坏训练语义一致性。

### B) IK 参数/坐标系不匹配（导致 A 的主因）
- **核心判断**：B 是导致 A 出问题的主要原因。
- “任意一项不匹配”包括但不限于：
  - **URDF 与链路选择**：`ik_urdf_path`、`ik_end_link_name`、`ik_base_elements`、`ik_revolute_joint_names`、`ik_arm_dof`。
  - **坐标系逆变换参数**：
    - `ik_global_trans_matrix_left/right`
    - `ik_delta_matrix_left/right`
    - `ik_gripper_bias_left/right`
    - `ik_is_endpose`、`ik_gripper_offset`
  - **IK 求解/约束策略**：`ik_use_orientation`、`ik_unwrap`、`ik_clip_to_limits`。
  - **可控侧选择**：`active_arm` 与 `_ee_xyz_start` 的推断。
  - **链末端不一致（已确认问题）**：
    - endpose 语义对齐 `link6`（腕端），但 IK 链若未截断会落到 `camera_joint`。
    - 这会导致 IK 用“相机末端”去对齐 endpose，关节解系统性偏差。
    - 修复：强制截断 IK 链到末端（支持 `link6 -> joint6` 名称映射）。

### C) mask 与相机不一致
- 已通过可视化验证 **无误**（暂不作为主要风险）。

### D) 自动分割阶段
- 当前采用 **手动指定分割帧**，不会走自动解析，**可忽略该风险**。

### E) 平移-only 变换（非主要矛盾）
- 不是主要矛盾，暂不作为 P1 风险。

---

## 3.5 漏洞章节（差异汇总）
> 目标：把“论文语义 vs RoboTwin 真值 vs DemoGen 后端实现”的差异集中整理，避免误用。

### 漏洞 1：动作语义不一致（EE-space vs joint-space）
- 论文/环境层面：action 通常是 **EE-space（末端位姿 + 夹爪）**。
- RoboTwin 数据：真实监督信号是 **关节空间 drive_target**，保存在 `/joint_action/vector`。
- 当前 DemoGen：`state=endpose`，`action` 仅内部使用；训练所需 joint-space 需依赖 **IK 合成**。
**风险**：IK 轨迹分布可能与真实驱动信号不一致。

### 漏洞 2：后端选择不清晰导致“语义漂移”
同一任务若混用 `ik / 原始 joint_action`，会导致 action 分布不一致。
**建议**：明确指定后端与用途（见下表）。

### 后端选择建议表（用途 → 后端）

| 使用目的 / 场景 | 推荐后端 | 理由与注意事项 |
| --- | --- | --- |
| 与真实 RoboTwin 数据**严格对齐**（做监督/模仿） | **原始 `/joint_action/vector`** | 真值驱动信号，最一致；前提是 HDF5 中存在该字段。 |
| 无真值 action 但需要可用轨迹 | **IK 后端** | 依赖少、速度快；轨迹真实感弱，可能无碰撞约束。 |

---

## 7. 待处理风险清单（需继续跟进）
- [P1] **A) 语义一致性**：确认 IK 合成的 `joint_action/vector` 与 RoboTwin 真值分布一致。
- [P1] **B) IK 参数/坐标系校验**：逐项核对 `ik_*` 与 RoboTwin 真机参数。
- [P2] **B) Hydra config 名称**：`.yaml` 后缀可能导致找不到 config。

---

## 8. 最近变更与验证结果（beat_block_hammer_loop）
### end_pose 全链路与可视化（2026-01-30）
- 生成/写盘/IK 全链路统一使用 `end_pose`，不再出现 `state/action`
- `infer_ee_xyz_start()` 已改为基于 `end_pose` 推断，避免选错臂切片
- 可视化对比脚本 `compare_endpose.py` 支持：重合点紫色、时间分层、新点覆盖旧点、旧点渐隐（有最小不透明度）
- `auto_visualize_dataset.py` 的 endpose GIF 已同步上述渲染逻辑（颜色/分层/渐隐/慢速）
### 配置简化
- 移除模糊匹配与交互式 source 选择：找不到源 HDF5 直接报错。
- 仅支持 HDF5（移除 zarr 读写）。
- ✅ HDF5 输出严格对齐：
  - 不再写顶层 `/action`
  - 不再写 `demogen_*` attrs
  - `strict_output_match_source: true`（默认开启）
    - `endpose`/`joint_action`/`pointcloud` 会强制 cast 到源数据 dtype（若源存在）

### 动作/IK 相关变更
- 不再复用源 `joint_action`，合成时仅走 IK。
- 移除 `joint_action` 右移一帧。
- IK 加入 RoboTwin endpose 的逆变换（global/delta/bias）。
- IK 参数改为强制配置（缺失直接报错）。
- 修复 IK 链末端对齐：强制截断到 `link6`（或映射到 `joint6`），避免 `camera_joint` 作为末端。

### end_pose 全链路统一（最新）
- 生成阶段与写盘阶段全部只使用 `end_pose`（不再出现 `state/action`）
- `generated_episode` 仅包含：`end_pose` 与 `point_cloud`
- `save_episodes()` 只读取 `end_pose`，用于写 `endpose` 数据集和 IK 合成
- `translate_all_frames()` 返回 `end_pose`（不再返回 `state/action`）
- `debug_utils` 与 `augment_one_stage/augment_two_stage` 已切到 `end_pose`

### 小样本生成与检查（已完成）
- 生成目录：`/home/liaohaoran/code/DemoGen/data/datasets/generated/beat_block_hammer_loop_1_test_5_episodes`
- `check_generated_joint_action.py` 结果：**5/5 OK**
  - `vec_per_dim_std_gt_1e-6=7/14`（有变化）
  - backend：已不再记录到 HDF5 attrs

### 备注：joint_action 写入已改为 fail-fast
- joint_action 写入异常将直接抛错，不再静默 fallback。

### 写盘 IK 对齐验证（最新）
- 采用源 `joint_action/vector` 作为 seed，写盘阶段 IK 对齐良好：
  - Right Avg L2 ≈ 0.0057，Right Max L2 ≈ 0.0106
  - 误差大幅降低的原因：末端链路与 endpose 语义一致（`link6`），不再使用 `camera_joint`。

### 生成脚本回归（最新）
- `bash scripts_sh/bbhl_demogen.sh 20` 已跑通
- 首次 L2 验证出现 `vector` 缺失提示，自动删除并重生后正常通过（后续 20/20 合格）

### 合成数据逐条 L2 直方图（最新）
- 已生成 10 条合成数据并逐条绘制 L2 直方图（右臂）：
  - 输出目录：`/home/liaohaoran/code/DemoGen/data/datasets/generated/beat_block_hammer_loop_1_test_10_episodes/l2_plots`
  - 脚本：`scripts/visualize/plot_l2_per_episode.py`
  - 用途：仅观察分布形态，不做数值对比结论。

---

## 9. 论文一致性检查（DemoGen Methods 对照）
对照论文 Sec. IV（Problem Formulation / Action Generation / Observation Generation）：

### 9.1 关键量定义（论文）
- **Action**：$a_t=(a^{arm}_t,a^{hand}_t)$，$a^{arm}_t=A^{EE}_t$（**绝对 EE 目标位姿**），$a^{hand}_t$ 为夹爪/手部命令（**不随空间变换**）。
- **Observation**：$o_t=(o^{pcd}_t,o^{arm}_t,o^{hand}_t)$，其中 $o^{arm}_t$ 与动作同维；变换遵循 $o^{arm}_t \cdot (A^{EE}_t)^{-1} \cdot \hat{A}^{EE}_t$；$o^{hand}_t$ 不变。
- **动作生成**：技能段整体刚体变换；运动段通过 motion planning（简单场景可线性插值）。
- **点云合成**：对象 to-do/doing/done 三阶段；doing 阶段与 EE 合并并随其变换。

### 9.2 当前实现对应关系（DemoGen/RoboTwin）
- **Action（训练用）**：
  - DemoGen 内部仍保存 `action` 用于生成流程，但**输出 HDF5 已禁写 `/action`**。
  - RoboTwin 训练所需 **joint-space 真值** 依赖 IK 合成的 `/joint_action/vector`。

- **Proprioception（state/endpose）**：
  - 目前主要做 **平移修正**（xy/z），**不做完整 SE(3) 旋转变换**。
  - 与论文“SE(3) 变换”在**有旋转增广时不完全一致**。

- **Motion/Skill 处理**：
  - 已有 motion/skill 分段与插值（线性/分段步进），与论文“motion 可线性插值”的假设一致。
  - 未做显式碰撞规划（论文允许简单场景线性）。

- **点云合成**：
  - 使用 SAM mask + 分离 object/robot/target，to-do/doing/done 逻辑基本一致。
  - doing 阶段对象与机器人合并后随 EE 平移，符合论文策略（不含旋转）。

### 9.3 一致性结论
- **动作语义**：当前与论文 **不完全一致**（论文是 EE 绝对位姿；RoboTwin 实际使用 joint_action）。
- **观测变换**：平移场景下**基本一致**；若引入姿态变换，当前实现**缺旋转项**。
- **点云策略**：基本一致。

## 10. RoboTwin ready-to-train 判断（排除 instruction/loop_times）
**结论：条件性 ready。**

### ✅ 可直接训练的前提
- 训练端**使用 `/joint_action/vector` 作为动作监督**（由 IK 合成）。
- `state` 使用 endpose 或 joint 均可，但需与训练脚本一致。
- 点云点数/维度匹配（当前已做 FPS/clip，且输出 dtype 与源一致）。

### ⚠️ 仍需注意
- 若训练期望 **EE-space action**（论文语义），需显式切到 `action_source: ee` + `action_repr: absolute`。
- 若任务涉及 **旋转增广**，当前平移-only 的 state/pcd 变换会与论文假设不一致。

---

## 4. 后续建议的核验步骤（可复用）
1. **确认 HDF5 action 读取逻辑**
   - 是否需要调整优先级，让 `/joint_action/vector` 成为 action 源。
2. **验证 mask 投影是否合理**
   - 看 `debug_masks` 输出
3. **跑 5 条小样本并检查 joint_action**
   - `tools/check_generated_joint_action.py`
4. **检查 config-name 调用方式**
   - 是否应去掉 `.yaml`

---

## 5. 常用参考命令（后续可更新）
- 生成 5 条 & 检查：
  - `bash scripts_sh/demogen.sh ... gen ... 5 ...`
  - `python tools/check_generated_joint_action.py --episodes_dir ... --max 5`

-- 检查 joint_action 是否随时间变化（推荐先做）：
  - `python tools/check_generated_joint_action.py --episodes_dir /abs/episodes --max 5`

---

## 6. 关键文件路径速查
- 主流程脚本：`scripts_sh/*.sh`
- 生成核心：`demo-generation/demogen.py`
- 工具：`demo-generation/tools/*.py`

