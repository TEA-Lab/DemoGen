# DemoGen 自用笔记（流程/风险点/核对项）

> 目的：记录 DemoGen 当前流程、关键模块、常见问题点与待排查项。内容面向自己，方便后续排错。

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
- 当前 DemoGen 行为：
  - `state` 固定为 `endpose`
  - `action` 仅用于内部生成过程（**不再写入输出 HDF5**）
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
入口：`demo_generation/scripts_sh/demogen.sh`
- extract → `export_frame.sh`
- wait_mask → `wait_mask.sh`
- gen → `gen.sh`

关键辅助脚本：
- `scripts_sh/common.sh`：
  - `resolve_source_h5()` 自动拼路径
  - `run_in_demogen_env` 控制 conda env
- `tools/h5_export_rgb.py`：导出首帧（mask 输入）
- `tools/demogen_cfg_info.py`：读取 config 获取 mask 名称
- `tools/check_generated_joint_action.py`：验 joint_action/vector 是否变化

---

## 2. DemoGen 核心模块（Python 侧）
入口：`demo_generation/gen_demo.py` → `demo_generation/demogen.py`

关键逻辑：
- `_load_from_hdf5()`
  - 仅支持 HDF5 读取
  - `state` 固定读取 `endpose`
  - `action` 内部固定等于 `endpose`（用于生成流程），输出时不写顶层 `/action`
- `get_objects_pcd_from_sam_mask()`
  - 用 mask + 相机参数筛点云
  - 可能因 mask/camera 不匹配导致空点云
- `synth_joint_action_from_endpose` / `joint_action_synth_backend`
  - `none | ik`
  - IK 会逐帧生成关节角目标（轻量，无碰撞约束）

- **action/state 语义控制（新增）**
  - `action_source`: `ee | joint | auto`
  - `state_source`: `ee | joint | auto`
  - `action_repr`: `delta | absolute`（仅当 `action_source=ee`）
  - 当前默认：`action_source=ee`、`action_repr=absolute`。
  - 简化后仅通过 **yaml 配置** 控制（不再使用环境变量覆盖）。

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

### 合成数据逐条 L2 直方图（最新）
- 已生成 10 条合成数据并逐条绘制 L2 直方图（右臂）：
  - 输出目录：`/home/liaohaoran/code/DemoGen/data/datasets/generated/beat_block_hammer_loop_1_test_10_episodes/l2_plots`
  - 脚本：`demo_generation/tools/plot_l2_per_episode.py`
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
- 主流程脚本：`demo_generation/scripts_sh/*.sh`
- 生成核心：`demo_generation/demogen.py`
- 工具：`demo_generation/tools/*.py`

