# DemoGen 调试历史与关键经验

**项目目标**: RoboTwin (单源 HDF5) → DemoGen (100x 合成数据) → DP3 训练就绪

---

## 核心问题解决历程

### 0. 相机参数与 Mask 对齐验证（已解决）
**问题**: SAM mask 与点云投影不匹配，导致物体点云分割错误或为空  
**根因**: 相机内参/外参配置错误，或点云投影到相机视角时坐标变换不正确

**调试方法**:
1. **可视化点云在相机视角**: 将点云投影到相机坐标系，渲染为 2D 深度图/彩色图
2. **叠加 mask 对齐检查**: 将 SAM mask 覆盖在投影后的点云图像上，检查边界是否一致
3. **验证相机参数**: 
   - 内参 `fx, fy, cx, cy` 从 RoboTwin 相机配置读取
   - 外参（相机到世界系变换）从源数据 `observation/<camera>/extrinsic` 读取

**解决**:
- 确认相机参数与源数据一致
- 验证点云投影算法正确（世界系 → 相机系 → 像素坐标）
- 通过可视化确认 mask 边界与投影点云对齐

**工具**: `debug_masks/` 目录下生成的调试图像，叠加显示点云投影和 mask

---

### 1. Endpose/Joint_action 数据对齐（已解决）
**问题**: RoboTwin 用 `/joint_action/vector` (关节空间) 训练，DemoGen 内部用 `endpose` (笛卡尔空间)  
**解决**: 启用 IK 后端 (`synth_joint_action_from_endpose: true`) 从增强后 endpose 合成 joint_action

**关键配置**:
```yaml
synth_joint_action_from_endpose: true
joint_action_synth_backend: ik
strict_output_match_source: true  # dtype 对齐，禁写顶层 /action
```

**早期踩坑**: Endpose 轨迹跳变（Z 轴丢失、坐标系混淆）、IK 链末端错误（`camera_joint` vs `link6`）已修复。

### 1.5 end_pose 全链路统一与可视化升级（2026-01-30）
- 生成/写盘/IK/可视化统一使用 `end_pose`，不再出现 state/action
- 修复 `infer_ee_xyz_start` 误判导致右臂增强失效
- endpose 可视化新增重合点紫色、时间分层、旧点渐隐（最小不透明度>0），并同步到 `auto_visualize_dataset.py`

---

### 2. 配置系统最佳实践（已完成）
**改进**:
- 共享基础配置 `_base_arx_x5.yaml` 减少重复
- `strict_config: true` 强制显式声明，避免隐式 fallback
- `overwrite_episodes: true` 避免数据混合

**单臂切分配置**:
- 右臂: `arm_split_value: -0.2`
- 左臂: `arm_split_value: 0.2` + `arm_split_left_is_less: false`

---

## 3. IK 质量控制：训练问题根因与解决方案（已解决 ✅）

### 问题现象
训练阶段右臂在接近目标块时折叠/抖动，10-20% 生成数据有高 L2 误差。

### 根因定位
**空间增强范围过大导致 IK 多解问题**:
- 原配置 `target: [[-0.1,-0.2],[0.1,0.15]]` → endpose 偏差达 0.16m
- IK 求解器跳入替代解空间: joint2 从 ~0 rad 跳到 ~3.6-4.0 rad
- **触发条件**: endpose 目标距离源轨迹超过 ~0.1m 时，IK unwrap 失效

### 解决方案（两阶段）

#### 阶段 1: 收窄增强范围
```yaml
trans_range:
  train:
    target: [[-0.05, -0.05, 0], [0.05, 0.05, 0]]  # 缩小 66%
```
**效果**: L2 从 0.83 → 0.21 rad，但仍有 10% 异常值

#### 阶段 2: 完整重采样机制（最终方案）
**核心流程**: 生成 → 保存 → 验证 L2 → 不合格则删除并重试

**关键配置**:
```yaml
ik_l2_threshold: 0.9  # 右臂 6 关节平均 L2 阈值 (rad)
```

**关键代码位置**:
- `hdf5_io.py::validate_episode_l2()`: L2 验证函数
- `augment_two_stage.py` (lines 420-480): 嵌入生成循环的重采样逻辑

**机制特点**:
- 无需 seed 池 (用 `_reset_episode_seed()`)
- 无 max_retries (持续重试直到满足质量)
- 100% 数据质量保证

### 验证结果
- **质量**: 20/20 episodes L2 ≤ 0.9 (100% 达标)
- **性能**: 平均 L2 = 0.214±0.069 rad，重试率 ~10%
- **对比**: L2 从 0.83 → 0.21 rad (改善 74%)，高 L2 比例从 20% → 0%

---

## 4. 工具与文档（已完成）

### 关键调试工具
- `scripts/validate/check_generated_joint_action.py`: 验证 joint_action 是否随增强变化（必用）
- `scripts/visualize/plot_l2_per_episode.py`: L2 误差分布可视化
- `scripts/visualize/auto_visualize_dataset.py`: 批量生成点云/endpose/joint_action 可视化

### 一键脚本
- `scripts_sh/bbhl_demogen.sh`: 任务专用入口
- `scripts_sh/demogen.sh`: 通用流程 (extract → wait_mask → gen)

---

## 当前状态

### ✅ 已完成
- 数据结构严格对齐 RoboTwin (`/joint_action/vector` 通过 IK 合成)
- IK 质量控制 + 自动重采样 (100% 数据质量保证)
- 配置系统优化 (严格模式、共享基础配置)
- 完整工具链与文档体系

### 📊 质量指标
- L2 质量达标率: 100%
- 平均 L2: 0.214±0.069 rad
- 重采样开销: ~10% episodes 需要 1 次重试

---

## 关键经验教训（面向未来任务）

### 技术核心
1. **坐标系一致性**: IK 参数/变换矩阵必须与源数据完全对齐（`ik_end_link_name`、`ik_global_trans_matrix`、`ik_delta_matrix` 等）
2. **IK 多解问题**: 空间增强范围过大 (>0.1m 偏差) 会触发 IK 跳入替代解空间 → **收窄范围 + 质量验证**
3. **质量控制策略**: 自动验证 + 重采样比事后人工筛选高效且可靠

### 新任务迁移检查清单
**必做验证** (5-20 条小样本):
1. `scripts/validate/check_generated_joint_action.py`: 确认 joint_action 随增强变化
2. `scripts/visualize/plot_l2_per_episode.py`: 检查 L2 分布，确定合适的 `ik_l2_threshold`
3. 可视化 endpose 轨迹: 检查几何一致性

**配置调优**:
1. 根据任务尺度调整 `trans_range` (建议从 0.05x0.05 开始)
2. 设置 `ik_l2_threshold` (参考值 0.5-1.0 rad)
3. 启用 `strict_config: true` 避免隐式 fallback

**常见陷阱**:
- IK 链末端不对齐 (`camera_joint` vs `link6`)
- 增强范围过大导致 IK unwrap 失效
- 未启用质量控制导致训练数据混入高 L2 样本
