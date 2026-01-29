# Debug 路线记录（2026-01-30）

> 目标：基于部署现象，**优先从数据侧定位问题**（不改模型）。
> 任务：BBHL（锤子敲击）
> 源数据：`/home/liaohaoran/code/DemoGen/data/datasets/source/bbhl_loop1/episode0.hdf5`
> 生成：`bbhl_demogen.sh` → 100 条 target 空间增强
> 部署模型：Baseline DP3 + CycleManip

---

## 0. 现象复述（用于对照）

### A. 共同问题（优先级最高）
1. **模型对红色物块/target位置变化不敏感**，动作几乎一致。
   - 怀疑：点云写盘存在坐标系错误或增强未正确写入。

2. **机械臂晃动严重**，左臂也被“带着晃”。
   - 怀疑：基座/坐标变换参数不一致，或右臂动作序列不连续（zig-zag）。

### B. DP3 特有问题
- 进入方块上空后呆滞，不敲也不收，左右晃动（skill2段）。

### C. CycleManip 特有问题
- 夹爪反复开合但夹不起锤子（skill1段）。
- 怀疑控制量/状态量语义不一致（绝对量、是否“已闭合但无法完全闭合”）。

---

## 1. Debug 路线总览（仅数据侧）

**P0（必须先做）：确认数据写盘是否符合空间增强语义**
- 确认 `pointcloud` 写盘的**坐标系**是否为世界坐标系（或训练脚本预期坐标系）。
- 确认 `endpose` 与 `joint_action/vector` 是否与增强后的 target 变化**一致**。
- 确认 `object_pos/<target>` 是否被正确增强（若存在）。

**P1（次优先）：动作连续性与关节运动稳定性**
- 检查 `joint_action/vector` 的关节速度/加速度峰值与跳变。
- 检查右臂是否存在“分支跳变”（多解/unwrap 问题）。

**P1（较高）：夹爪语义一致性**
- 验证 `joint_action/*_gripper` 是**控制量**还是**状态量**。
- 对比源数据与生成数据的夹爪数值分布与范围。

**P2（排除项）：mask/点云视觉正常但仍不一致**
- 即使相机视角可视化正常，也需核实写盘坐标系是否一致。

---

## 2. P0：点云 & 目标增强一致性检查

### 2.1 坐标系一致性（world vs camera）
**目标**：确认 `pointcloud` 中 target 位置变化是否与增强配置一致。

**检查方法（建议）**
1. 读取生成数据中 `pointcloud` 的质心变化。
2. 读取 `object_pos/<target>` 的变化（若存在）。
3. 对比二者是否一致（同向/同尺度）。

**判定标准**
- 若点云质心变化与 `object_pos` 无关：写盘坐标系可能不一致。
- 若点云几乎不变：增强可能未生效或写盘覆盖失败。

---

### 2.2 endpose 与 target 变化一致性
**目标**：确认增强后 endpose 有“合理响应”。

**检查方法**
- 对不同增强样本，计算 endpose（右臂末端）与 target 的相对位姿差异：
  - 若 target 改变但 endpose 轨迹几乎一致 → 数据侧增强失效。

---

### 2.3 训练输入的“可区分性”
**目标**：确认观测（点云/端姿）中包含可区分的 target 变化信息。

**检查方法**
- 随机取 5 个增强样本，对 `pointcloud` 做简单统计（质心/主轴）。
- 若统计几乎一致 → 模型难以感知变化。

---

## 3. P1：动作序列稳定性（晃动/zig-zag）

**目标**：定位右臂关节轨迹是否不连续，并推断是否导致基座“带动”左臂。

**检查方法**
- 对 `joint_action/vector` 计算：
  - 每关节速度峰值
  - 相邻帧角度跳变（绝对值）
  - 是否存在周期性振荡（zig-zag）

**判定标准**
- 若局部跳变显著（例如单关节 > ~1rad/step）→ motion 合成或IK异常。
- 若 only right arm 有问题 → 基座参数可后置检查。

---

## 4. P1：夹爪语义一致性（CycleManip 夹不起锤子）

**目标**：确认 `joint_action/*_gripper` 在 RoboTwin 数据中**是控制量**还是**状态量**。

**检查路径**
1. 在 RoboTwin 源数据中统计 `*_gripper` 的范围分布。
2. 对比生成数据中 `*_gripper` 的分布。
3. 结合 RoboTwin 代码确认：
   - `robot.get_*_arm_jointState()` 返回的是 **drive_target** 还是 **current_state**。

**判定标准**
- 若训练使用的“控制量”与实际执行的“状态量”语义不一致 → 夹爪动作会“看似闭合但抓不住”。

---

## 5. DP3 特有问题（skill2 停滞）

**目标**：确认 skill2 段动作在数据中是否出现“目标变化但动作不变”。

**检查方法**
- 对比源 vs 生成的 skill2 段 endpose 与 joint_action。
- 若 skill2 动作几乎一致 → 数据侧增强在 skill2 没有正确反映。

---

### 5. 发现与修复 (2026-01-30)

#### 5.1 T-Problem (目标变化但动作不变)
- **根本原因**：生成代码中，`one_stage` 和 `two_stage` 增强逻辑修改了物体位置、更新了 `point_cloud` 和 `state` (EndPose)，但直接复制了源数据的原始 `action`。由于配置文件中未启用 IK 重算后端，导致保存的 `joint_action` 仍然是去往旧位置的动作。
- **修复措施**：在用户配置文件 `beat_block_hammer_loop_1.yaml` 中强制启用：
  ```yaml
  synth_joint_action_from_endpose: true
  joint_action_synth_backend: ik
  ```
- **预期效果**：生成的 `joint_action` 将根据增强后的 EndPose 重新通过 IK 解算，从而正确跟随目标移动。

#### 5.2 Shaking (机械臂抖动/Zig-Zag)
- **根本原因**：
  1. 代码中 `ik_synth.py` 存在硬编码，强制启用了 `use_orientation` (即便配置文件设为 false)。
  2. 配置文件默认关闭了 orientation 约束 (`false`)。
  3. 对于 6-DoF 机械臂，若无姿态约束 (3-DoF Position Only)，IK 解在零空间内具有 3 个冗余自由度，极易产生剧烈抖动。
  4. 若强制启用姿态约束但坐标系定义有偏差，也会导致 Solver 震荡。
- **修复措施**：
  1. 移除了 `ik_synth.py` 中的硬编码，恢复配置文件的控制权。
  2. 在配置文件中显式设置 `ik_use_orientation: true`，以提供全约束 (6-DoF)。
- **后续**：若 `true` 依然导致抖动（因姿态本身噪声或坐标系不兼容），可尝试改回 `false` 进行对比测试。

#### 5.3 配置文件修正
- 已针对用户实际使用的 `beat_block_hammer_loop_1.yaml` 进行了以上两点配置补全。

#### 5.4 end_pose 全链路统一与可视化增强
- DemoGen 已移除 state/action，生成/写盘/IK/可视化全部使用 `end_pose`
- 修复 `infer_ee_xyz_start` 误判臂切片导致增强无效
- endpose 对比可视化加入：重合点紫色、时间分层、新点覆盖旧点、旧点渐隐（最小不透明度>0）
- `auto_visualize_dataset.py` 已同步新渲染逻辑（FPS=6）

---

## 6. 需要优先确认的关键字段

1. `pointcloud` 坐标系（world vs camera）
2. `object_pos/<target>` 是否存在及是否被增强
3. `endpose` 与 `joint_action/vector` 是否同步响应增强
4. `joint_action/*_gripper` 的语义（控制量 or 状态量）

---

## 7. 下一步执行建议（按顺序）

1. **P0-1**：验证 `pointcloud` 质心是否随 target 变化
2. **P0-2**：验证 `endpose` 是否随 target 变化
3. **P1-1**：分析 `joint_action/vector` 跳变与振荡
4. **P1-2**：确认 gripper 语义与分布

---

## 8. 结论记录模板（执行后填写）

- [ ] 点云坐标系确认：`world` / `camera` / `不一致`
- [ ] target 变化 → 点云质心变化：`一致` / `不一致`
- [ ] target 变化 → endpose 变化：`一致` / `不一致`
- [ ] joint_action 连续性：`正常` / `存在跳变`
- [ ] gripper 语义：`控制量` / `状态量` / `不确定`
- [ ] DP3 skill2 停滞与数据关系：`一致` / `未解释`
- [ ] 下一步动作：`__________`
