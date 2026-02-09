# DemoGen 脚本运行说明（scripts_sh）

本目录主要包含 DemoGen 的 Python 入口（`gen_demo.py`）与一套 **RoboTwin 风格**的一键脚本（`scripts_sh/`）。

你日常最推荐用：`scripts_sh/demogen.sh`。

> 备注：脚本输出已做中文化、无时间戳、并对提示信息做了分层配色（路径默认不着色）。

**更新记录**
- 2026-01-30：DemoGen 全链路改为 `end_pose` 单一语义；可视化与输出对齐；`action/state` 不再作为输出字段使用。

---

## 0. 前置要求

1. **DemoGen 依赖环境**
   - 默认使用 conda 环境名：`demogen`
   - 如需修改：设置环境变量 `DEMOGEN_CONDA_ENV`

2. **数据根目录（生成数据输出位置）**
   - 默认输出到：`/home/liaohaoran/code/DemoGen/data`
   - 如需修改：设置环境变量 `DEMOGEN_DATA_ROOT`

3. **RoboTwin 源数据定位（可选）**
   - 如果你不想手写 `--source_h5`，脚本会尝试推断 `ROBOTWIN_ROOT` 为 `../RoboTwin`
   - 推断失败时：请手动设置 `ROBOTWIN_ROOT`，或直接用 `--source_h5` 传入源 `.hdf5`

---

## 1) 单条源数据 → 生成 100 条合成数据（推荐流程）

下面以 RoboTwin 的 episode0 为例：

- demogen_task：`beat_block_hammer_loop_1`
- task_name：`beat_block_hammer_loop`
- task_config：`loop1-8-all`
- episode_idx：`0`

### Step A：extract（导出首帧 RGB + 生成 mask 目录）

```bash
cd /home/liaohaoran/code/DemoGen
bash scripts_sh/demogen.sh beat_block_hammer_loop_1 beat_block_hammer_loop loop1-8-all 0 extract
```

运行后会在 `data/sam_mask/<source_name>/<mask_idx>/` 下生成：
- `vis_all/000000.jpg`（给 SAM/人工画 mask 用）
- `MASK_TODO.txt`（告诉你 mask 该放哪、叫什么名字）

### Step B：手动放置两张 mask

打开 TODO 文件（建议直接按提示路径操作）：

```bash
cat /home/liaohaoran/code/DemoGen/data/sam_mask/<source_name>/0/MASK_TODO.txt
```

按里面的路径放置两张 JPG：
- `.../<mask_object>.jpg`
- `.../<mask_target>.jpg`

### Step C：wait_mask（检查 mask 是否就绪）

只检查不等待：

```bash
bash scripts_sh/modules/wait_mask.sh --demogen_task beat_block_hammer_loop_1 --mask_idx 0 --check_only
```

或进入等待（会阻塞直到就绪）：

```bash
bash scripts_sh/demogen.sh beat_block_hammer_loop_1 beat_block_hammer_loop loop1-8-all 0 wait_mask
```

### Step D：gen（生成 100 条）

```bash
bash scripts_sh/demogen.sh beat_block_hammer_loop_1 beat_block_hammer_loop loop1-8-all 0 gen test random 100 False
```

输出目录通常为：
- `data/datasets/generated/<...>_100_episodes/episode*.hdf5`

**或使用 BBHL 一键脚本**（假设 mask 已就绪）：
```bash
cd /home/liaohaoran/code/DemoGen
./scripts_sh/bbhl_demogen.sh 100 false  # 100 条，不渲染视频
./scripts_sh/bbhl_demogen.sh 100 true   # 100 条，渲染视频（生成 MP4/GIF/PNG）
```

---

## ✅ 严格验证：只生成 5 条，并用 IK 重建 joint_action/vector（推荐默认做法）

目标：验证生成的 `joint_action/vector` **会随增强后的 endpose 变化**（而不是沿用源数据导致监督不变）。

你给的源数据：
- `/home/liaohaoran/code/RoboTwin/data/beat_block_hammer_loop/loop1-8-all/data/episode0.hdf5`

### Step 1：确保 mask 就绪（与原流程一致）

如果 mask 已经放好了，可以直接跳到 Step 2。

### Step 2：确认 IK 后端（默认即为 IK）

`beat_block_hammer_loop_1.yaml` 已设置：

```yaml
joint_action_synth_backend: ik
```

无需额外环境变量即可使用 IK 后端。

### Step 3：生成 5 条（CPU 即可）

```bash
cd /home/liaohaoran/code/DemoGen
bash scripts_sh/demogen.sh beat_block_hammer_loop_1 /home/liaohaoran/code/RoboTwin/data/beat_block_hammer_loop/loop1-8-all/data/episode0.hdf5 0 gen test random 5 False
```

### Step 4：CPU-only 快速验收（不触发 GPU）

生成后会出现一个 `*_episodes/` 目录，里面是 `episode*.hdf5`。用下面脚本检查前 5 条：

```bash
cd /home/liaohaoran/code/DemoGen
python scripts/validate/check_generated_joint_action.py --episodes_dir \
   /home/liaohaoran/code/DemoGen/data/datasets/generated/*_5_episodes \
   --max 5
```

验收点：
- 每个 `episode*.hdf5` 里都存在 `/joint_action/vector`，且 `vec_per_dim_std_gt_1e-6` 不是 0。
- **注意**：HDF5 不再写 `demogen_*` attrs，因此脚本不会显示 backend 字段。

---

## 2) 一键跑：all（extract → wait_mask → gen）

当你确定 mask 已经准备好，或者你想让它自动等：

```bash
cd /home/liaohaoran/code/DemoGen
bash scripts_sh/demogen.sh beat_block_hammer_loop_1 beat_block_hammer_loop loop1-8-all 0 all test random 100 False
```

**或使用 BBHL 一键脚本**（仅适用于 beat_block_hammer_loop 任务，mask 需已就绪）：
```bash
cd /home/liaohaoran/code/DemoGen
./scripts_sh/bbhl_demogen.sh 100        # 默认不渲染
./scripts_sh/bbhl_demogen.sh 100 true   # 渲染可视化
```

> **注意**：`scripts_sh/bbhl_demogen.sh` 内部调用 `scripts_sh/gen_demo.sh`，假设 mask 已准备好，直接进入生成阶段。若 mask 缺失会报错。

---

## 3) 直接指定源 HDF5（不依赖 RoboTwin 路径推断）

当你手里已经有 episode 文件（例如 `/abs/episode0.hdf5`），可直接这样跑：

```bash
cd /home/liaohaoran/code/DemoGen
bash scripts_sh/demogen.sh beat_block_hammer_loop_1 /abs/episode0.hdf5 0 extract
bash scripts_sh/demogen.sh beat_block_hammer_loop_1 /abs/episode0.hdf5 0 wait_mask
bash scripts_sh/demogen.sh beat_block_hammer_loop_1 /abs/episode0.hdf5 0 gen test random 100 False
```

> 说明：这里的 `0` 是 `mask_idx`（mask 存放目录的编号），不一定要等于 episode 的 idx。

---

## 4) 批处理脚本

### 批量导出首帧（用于批量做 mask）

```bash
cd /home/liaohaoran/code/DemoGen
bash scripts_sh/modules/batch_export_frame.sh beat_block_hammer_loop_1 beat_block_hammer_loop loop1-8-all 0 9
```

### 批量生成（只跑 mask 已就绪的 episode）

跳过缺 mask 的 episode：

```bash
cd /home/liaohaoran/code/DemoGen
bash scripts_sh/modules/batch_gen.sh beat_block_hammer_loop_1 beat_block_hammer_loop loop1-8-all 0 9 --skip_missing_masks
```

---

## 5) 常用环境变量

```bash
# conda 环境名（默认 demogen）
export DEMOGEN_CONDA_ENV=demogen

# DemoGen 数据根目录（默认 ../data）
export DEMOGEN_DATA_ROOT=/home/liaohaoran/code/DemoGen/data

# RoboTwin 仓库根目录（当脚本无法自动推断时设置）
export ROBOTWIN_ROOT=/home/liaohaoran/code/RoboTwin

# 关闭彩色输出（也可用 NO_COLOR=1）
export NO_COLOR=1
```

---

## 7) action 语义（重要）

当前 DemoGen 行为：
- 全流程只使用 `end_pose` 语义（`state/action` 不再作为输出字段）
- `joint_action/vector` 仅在 `synth_joint_action_from_endpose: true` 且 `joint_action_synth_backend: ik` 时由 IK 合成
- **不再复用源 `joint_action`**

**注意（当前主要风险点）**：
- 训练语义一致性的核心风险在 **IK 合成的 `joint_action/vector` 是否与 RoboTwin 真值一致**。
- 该问题的主要成因通常是 **IK 参数/坐标系不匹配**。需要重点核对的参数包括：
   - **URDF / 链路选择**：`ik_urdf_path`、`ik_end_link_name`、`ik_base_elements`、`ik_revolute_joint_names`、`ik_arm_dof`
   - **坐标系逆变换**：`ik_global_trans_matrix_left/right`、`ik_delta_matrix_left/right`、`ik_gripper_bias_left/right`、`ik_is_endpose`、`ik_gripper_offset`
   - **求解与约束策略**：`ik_use_orientation`、`ik_unwrap`、`ik_clip_to_limits`
   - **可控侧选择**：`active_arm` 与 `_ee_xyz_start` 推断

### 训练时遇到的问题（记录）
- 训练阶段出现**右臂在接近目标块时折叠/抖动**的现象（疑似关节解不连续或落入另一组 IK 分支）。
- 初步排查：对**源 endpose** 与**合成 endpose** 做 IK 复算，未发现 joint2/joint3 的明显翻折，但**joint3 角度跨度偏大**（有高达 ~$5.8$ rad 的样本）。
- 机械臂 URDF 关节限制较宽（joint1~5: $[-10, 10]$ rad），可能导致 IK 允许非真实物理姿态。

### 下一步排查方向（待办）
1. **对齐真实关节限位**：补充/替换 URDF 限位为真实硬件范围，并开启 `ik_clip_to_limits`，观察训练是否稳定。
2. **关节连续性诊断**：对 `joint_action/vector` 计算速度/加速度峰值与关节跳变指标，定位抖动对应的帧段。
3. **IK 种子与多解一致性**：尝试使用上一帧作为 seed，或限制解空间（避免跨分支跳变）。
4. **坐标系一致性复核**：再次核对 `ik_*` 变换矩阵与 RoboTwin 坐标系，确保端点语义一致。
5. **训练对照实验**：同一配置下对比“源数据训练 vs 合成数据训练”，定位是否由合成特定统计分布引起。

---

## 9) 严格对齐输出（默认开启）

为保证与 RoboTwin 源数据格式一致，DemoGen 输出 HDF5 进行了以下调整：
- **不再写顶层 `/action`**
- **不再写 `demogen_*` attrs**
- **关键字段 dtype 对齐源数据**（`endpose`/`joint_action/*`/`pointcloud`）

对应配置项（默认开启，无需显式设置）：
```yaml
strict_output_match_source: true
```

---

## 8) 调试小样本（推荐）

在开始大规模生成前，先跑 1–5 条并验证 joint_action/vector 是否随时间变化：

```bash
cd /home/liaohaoran/code/DemoGen
python scripts/validate/check_generated_joint_action.py --episodes_dir /abs/episodes --max 5
```

---

## 6) 兼容入口（Deprecated）

`scripts_sh/pipeline*.sh`、`scripts_sh/batch_extract.sh` 仍保留用于兼容旧命令，内部会转发到新脚本。

更详细的脚本参数与示例，也可以直接看：
- `scripts_sh/README.md`
