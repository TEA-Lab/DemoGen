# RoboTwin 自用笔记（环境/流程提示）

> 论文：[RoboTwin 2.0 arXiv](https://arxiv.org/html/2506.18088v2) - A Scalable Data Generator and Benchmark with Strong Domain Randomization

## 核心理念（论文 vs 实践）

**论文定位**：可扩展的仿真双臂操作数据生成框架，带强domain randomization

**三大核心组件**（Sec 2）：
1. **MLLM-based Code Generation**（Sec 2.1）：
   - 自动任务代码合成（code agent + VLM observer）
   - Simulation-in-the-loop feedback（迭代refinement）
   - **实践**：当前用脚本策略采集，未使用MLLM生成
   
2. **Domain Randomization**（Sec 2.2，论文核心）：
   - **5轴随机化**：
     - Scene Clutter：分心物体（731 objects, 147 categories）
     - Background Textures：11,000 textures（Stable Diffusion生成）
     - Lighting Variation：颜色/类型/强度/位置
     - Tabletop Heights：工作台高度（uniform random）
     - Language Instructions：多样化指令模板
   - **实践**：当前未启用（数据收集阶段clean environment）
   
3. **Embodiment-Aware Adaptation**（Sec 2.3）：
   - 支持5种机器人平台（Franka/Piper/UR5/ARX-X5/Aloha）
   - Object affordance annotations（grasp points/axes）
   - Curobo motion planner（GPU-accelerated）
   - **实践**：仅用ARX-X5平台

**实践重点**：
- ✅ **已使用**：仿真环境、数据采集pipeline、loop_counter字段
- ⚠️ **未启用**：Domain randomization（训练时可考虑）
- ⚠️ **集成点**：IK backend for joint_action（DemoGen扩展）

## 运行环境（集群）
- **RoboTwin 代码库**：先 `conda activate RoboTwin`
- **注意**：在集群上跑命令时，尽量拆分步骤；若必须长命令，请在命令中加入中文注释与输出提示，便于沟通与追踪。

## 2026-01-30 快速同步（与 DemoGen 联动）
- DemoGen 已统一使用 `end_pose` 作为唯一轨迹语义；不再使用 state/action
- 右臂切片推断已改为基于 `end_pose`，避免切到左臂
- endpose 可视化已升级（重合点紫色、时间分层、旧点渐隐）

## 2026-02-01 计划实验流程（右臂/loop=1/语义对比）
目标：定位合成数据“语义问题 vs 分布问题”。

### A. RoboTwin 侧采集（源数据，右臂）
- 使用任务：`bbhl_demogen`
- 右臂强制：`arm_tag = ArmTag("right")`
- 目标放右侧：`xlim=[0.05, 0.15]`（已改）
- 采集 200 条源数据，`loop=1`
- 记录源数据集路径（待填）：`<REAL_OUT_DIR>`
- 备注：我对 RoboTwin 采集流程已很熟悉，此处仅留操作记录

### B. DemoGen 合成（配置与源数据完全一致）
- 每条源数据生成 1 条合成（共 200）
- 目标配置与源数据一致（不引入额外 trans_range 偏移）
- 记录合成数据集路径（待填）：`<SYN_OUT_DIR>`

### C. 训练对比（定位问题）
1) 源数据训练（200 条）
2) 合成数据训练（200 条，同配置）
3) 可选：源数据训练副本（用于排除配置改动影响）

### D. 评估判据
- 若“源数据可泛化，但合成不可泛化” → 更可能是合成语义/观测问题
- 若两者都可/都不可 → 优先回查空间增广幅度与观测 mismatch

## 操作记录（按用户提供步骤整理）
0) 环境与路径：
   - `cd /home/liaohaoran/code/RoboTwin`
   - `conda activate RoboTwin`

1) 修改 `RoboTwin/envs/bbhl_demogen.py`：
   - `arm_tag = ArmTag("right")`（强制仅右臂）
   - `block_pose` 采样范围改为 `xlim=[0.05, 0.15]`（保证目标在右侧）

2) 确认 `RoboTwin/envs/bbhl_demogen.py` 内容符合实验目的（右臂 + 目标右侧）

3) 在 RoboTwin 路径开始收数据：
   - `bash collect_data_loop.sh bbhl_demogen loop1 6`
   - 参数含义见脚本与配置（按既有流程执行）

2) 配置 `RoboTwin/task_config/loop1.yml`：
   - `episode_num: 200`
   - `loop_times: 1`
   - `data_type.endpose: true`
   - `data_type.qpos: true`
   - 其余随机化保持关闭（clean env）

3) 计划实验：
   - 采集 200 条源数据（右臂、loop=1）
   - 使用每条源数据合成 1 条配置完全一致的合成数据（共 200）
   - 对比训练：源数据 vs 合成数据（可选源数据副本）

## DemoGen mask 使用与自动化（LangSAM）

**mask 使用位置**：
- DemoGen 的合成依赖 `mask_names` 与 `mask_prompts`（见 `demo-generation/config/*.yaml`）。
- mask 目录默认在：`$DEMOGEN_DATA_ROOT/sam_mask/<source_name>/<mask_idx>/`，文件名为 `<mask_object>.jpg` 和 `<mask_target>.jpg`。

**之前的流程（手动）**：
1) `export_frame` 导出首帧到 `sam_mask/.../vis_all/000000.jpg`
2) 手动用 LangSAM 生成 mask
3) 把 mask 放回 `sam_mask/<source_name>/<mask_idx>/`
4) `wait_mask` + `gen`

**现在的自动化流程（无需搬运）**：
- 一键命令（推荐）：
   - `bash scripts_sh/demogen.sh <demogen_task> <task_name> <task_config> <episode_idx> auto`
- 等价分步：
   - `extract` → `mask` → `wait_mask` → `gen`
- 若需在 `all` 阶段启用自动 mask：
   - `DEMOGEN_AUTO_MASK=1 bash scripts_sh/demogen.sh ... all`

**提示**：LangSAM 会自动读取 config 中的 `mask_prompts` 作为 object/target 文本提示词。

**颜色通道（首帧可视化）**：
- RoboTwin 的 RGB 数据为 JPEG bytes，实际通道顺序为 **BGR**。
- 已将 `h5_export_rgb.py` 默认改为 `bgr`，可用 `DEMOGEN_RGB_ORDER=rgb` 覆盖。

**LangSAM 自动化验证结论**：
- `auto` 阶段已串起 `extract → mask → wait_mask → gen`，并成功生成样例。
- 生成样例输出：`/home/liaohaoran/code/DemoGen/data/datasets/generated/temp_episode_episodes/episode0.hdf5`

**配置可读性问题（已绕过）**：
- `_base_arx_x5.yaml` 发生 I/O error，已用 `_base_arx_x5_recover.yaml` 替代。
- `beat_block_hammer_loop_1.yaml` 已切到 `defaults: _base_arx_x5_recover`。

**当前 hammer 提示语**：
- `mask_prompts.object`：`a hand tool with a long thin handle and a small metal hammer head, lying on the table`

## 自动可视化已接入合成流程

**新增模块**：`scripts_sh/modules/visualize_dataset.sh`
- 合成完成后自动抽样可视化（最多 20 条）。
- 默认可视化最新生成的数据集（`${DEMOGEN_DATA_ROOT}/datasets/generated/<source_name>*_episodes`）。

**触发方式**：
- 单次合成自动可视化：
   - `DEMOGEN_AUTO_VIS=1 bash scripts_sh/demogen.sh <task> <task_name> <task_config> <episode_idx> auto`
- 批量合成完成后统一可视化：
   - `DEMOGEN_AUTO_VIS=1 bash scripts_sh/modules/batch_gen.sh <task> <task_name> <task_config> <start> <end>`
- 单独可视化最新数据集：
   - `bash scripts_sh/demogen.sh <task> <task_name> <task_config> 0 viz`

**可视化脚本（新版）**：
- `demo-generation/tools/auto_visualize_dataset.py`
- 环境变量覆盖：
   - `AUTO_VIS_DATASET`：指定数据集路径
   - `AUTO_VIS_MAX_SAMPLES`：抽样数量（上限 20）
   - `AUTO_VIS_SEED`：固定随机种子
   - `AUTO_VIS_CONFIG` / `AUTO_VIS_SOURCE_H5`：手动指定 config/source
   - `AUTO_VIS_SOURCE_ROOT`：按 episode 编号自动映射源数据（`episode{idx}.hdf5`）
   - `AUTO_VIS_EPISODES`：指定要可视化的 episode 列表（可与随机抽样混合）

**旧脚本已删除**：
- `scripts/visualize/auto_visualize_dataset.py`（已彻底移除）

## 2026-02-03 当前实验流程（可复用模板）

### 1) 源数据采集（RoboTwin collect）
> 使用 `<TASK_NAME>` + `<TASK_CFG>`，采集 `<N>` 条，loop=`<LOOP>`。

```bash
cd /home/liaohaoran/code/RoboTwin
conda activate RoboTwin
bash collect_data_loop.sh <TASK_NAME> <TASK_CFG> <SEED_OR_ID>
```

### 2) 补齐 instructions / scene_info / loop_times
> 仅处理目录结构，不改 `data/episode*.hdf5`。

```bash
cd /home/liaohaoran/code/RoboTwin
python data/utils/prepare_bbhl_demogen_loop_dataset.py \
   --setting <TASK_CFG> \
   --n <N> \
   --loop_value <LOOP> \
   --scene_info_src /home/liaohaoran/code/RoboTwin/data/beat_block_hammer_loop/loop1-8-all/scene_info.json \
   --scene_info_src_key episode_0 \
   --language_num 20
```

### 3) process_data → 生成 ready_to_train zarr
> 在 DP3 路径执行，生成 `data/<task>-<cfg>-<N>.zarr`。

```bash
cd /home/liaohaoran/code/RoboTwin/policy/DP3
conda activate RoboTwin
bash scripts_sh/process_data_debug.sh <TASK_NAME> <TASK_CFG> <N>
```

### 4) 训练 + 评估（train_eval）
> train_eval 会先训练，再自动 eval。

```bash
cd /home/liaohaoran/code/RoboTwin/policy/DP3
conda activate RoboTwin
bash scripts_sh/train_eval.sh <CONFIG_NAME> <TASK_NAME> <TASK_CFG> <N> <EXP_TAG> <SEED> <GPU_ID>
```

### 5) 当前实验实例（源 vs 合成并行训练）

源数据（ready_to_train）：
- `/home/liaohaoran/code/RoboTwin/policy/DP3/data/bbhl_demogen-loop1_rbt-200.zarr`

合成数据（ready_to_train）：
- `/home/liaohaoran/code/RoboTwin/policy/DP3/data/bbhl_demogen-loop1_[1:1]-200.zarr`

训练命令：
```bash
# 源数据
bash scripts_sh/train_eval.sh binary_robot_dp3_obs6_ori bbhl_demogen loop1_rbt 200 ori_dp3_source 0 0

# 合成数据
bash scripts_sh/train_eval.sh binary_robot_dp3_obs6_ori bbhl_demogen loop1_rbt 200 ori_dp3_syn_[1:1] 0 1
```

