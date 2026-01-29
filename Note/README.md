# DemoGen 脚本运行说明（scripts_sh）

本目录主要包含 DemoGen 的脚本入口与一套 **RoboTwin 风格**的一键脚本（`scripts_sh/`）。

当前核心目录结构：

```
DemoGen/
├── demo-generation/           # 核心实现（demogen.py / utils / tools / config）
├── scripts_sh/                # 统一脚本入口（demogen.sh / bbhl_demogen.sh 等）
├── scripts/                   # 可视化/验证/工具脚本
└── real_world/pcd_visualizer/ # 点云可视化工具（调试/实物）
# DemoGen 一页快速上手（scripts_sh）

下面是当前目录结构下的最短上手流程（可直接抄命令）。

## 目录速览

```
DemoGen/
├── demo-generation/           # 核心实现（demogen.py / utils / tools / config）
├── scripts_sh/                # 统一入口脚本
├── scripts/                   # 可视化/验证工具
└── real_world/pcd_visualizer/ # 点云可视化（可选）
```

## 0) 环境与变量（一次性）

```bash
export DEMOGEN_CONDA_ENV=demogen
export DEMOGEN_DATA_ROOT=/home/liaohaoran/code/DemoGen/data
export ROBOTWIN_ROOT=/home/liaohaoran/code/RoboTwin
```

## 1) 最常用：单条源数据 → 100 条合成

以 `beat_block_hammer_loop_1` 为例：

```bash
# A. 导出首帧（做 mask）
cd /home/liaohaoran/code/DemoGen
bash scripts_sh/demogen.sh beat_block_hammer_loop_1 beat_block_hammer_loop loop1-8-all 0 extract

# B. 放置两张 mask（按 MASK_TODO.txt 指引）

# C. 等待/检查 mask 就绪
bash scripts_sh/modules/wait_mask.sh --demogen_task beat_block_hammer_loop_1 --mask_idx 0 --check_only

# D. 生成 100 条
bash scripts_sh/demogen.sh beat_block_hammer_loop_1 beat_block_hammer_loop loop1-8-all 0 gen test random 100 False
```

输出目录：`data/datasets/generated/*_100_episodes/episode*.hdf5`

## 2) BBHL 一键（mask 已就绪）

```bash
cd /home/liaohaoran/code/DemoGen
./scripts_sh/bbhl_demogen.sh 100 false  # 100 条，不渲染
./scripts_sh/bbhl_demogen.sh 100 true   # 100 条，渲染可视化
```

## 3) 快速验收（生成 5 条 + 检查 joint_action）

```bash
cd /home/liaohaoran/code/DemoGen
bash scripts_sh/demogen.sh beat_block_hammer_loop_1 /home/liaohaoran/code/RoboTwin/data/beat_block_hammer_loop/loop1-8-all/data/episode0.hdf5 0 gen test random 5 False

python scripts/validate/check_generated_joint_action.py --episodes_dir \
  /home/liaohaoran/code/DemoGen/data/datasets/generated/*_5_episodes --max 5
```

## 4) 批处理（多 episode）

```bash
cd /home/liaohaoran/code/DemoGen
bash scripts_sh/modules/batch_export_frame.sh beat_block_hammer_loop_1 beat_block_hammer_loop loop1-8-all 0 9
bash scripts_sh/modules/batch_gen.sh beat_block_hammer_loop_1 beat_block_hammer_loop loop1-8-all 0 9 --skip_missing_masks
```

## 5) 常用工具

```bash
# 可视化：轨迹对比 / 点云 / L2 分布
python scripts/visualize/compare_endpose.py
python scripts/visualize/auto_visualize_dataset.py
python scripts/visualize/plot_l2_per_episode.py
```

## 更新记录（2026-01-30）
- DemoGen 端全链路统一 `end_pose`，不再使用 state/action
- endpose 可视化支持重合点紫色、时间分层、新点覆盖旧点、旧点渐隐（最小不透明度>0）
- `auto_visualize_dataset.py` 已同步上述渲染逻辑（FPS=6）

更多参数说明见：`scripts_sh/README.md`

