# DemoGen 脚本运行说明（scripts_sh）

本目录主要包含 DemoGen 的 Python 入口（`gen_demo.py`）与一套 **RoboTwin 风格**的一键脚本（`scripts_sh/`）。

你日常最推荐用：`scripts_sh/demogen.sh`。

> 备注：脚本输出已做中文化、无时间戳、并对提示信息做了分层配色（路径默认不着色）。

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
cd /home/liaohaoran/code/DemoGen/demo_generation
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
bash scripts_sh/wait_mask.sh --demogen_task beat_block_hammer_loop_1 --mask_idx 0 --check_only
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

---

## 2) 一键跑：all（extract → wait_mask → gen）

当你确定 mask 已经准备好，或者你想让它自动等：

```bash
cd /home/liaohaoran/code/DemoGen/demo_generation
bash scripts_sh/demogen.sh beat_block_hammer_loop_1 beat_block_hammer_loop loop1-8-all 0 all test random 100 False
```

---

## 3) 直接指定源 HDF5（不依赖 RoboTwin 路径推断）

当你手里已经有 episode 文件（例如 `/abs/episode0.hdf5`），可直接这样跑：

```bash
cd /home/liaohaoran/code/DemoGen/demo_generation
bash scripts_sh/demogen.sh beat_block_hammer_loop_1 /abs/episode0.hdf5 0 extract
bash scripts_sh/demogen.sh beat_block_hammer_loop_1 /abs/episode0.hdf5 0 wait_mask
bash scripts_sh/demogen.sh beat_block_hammer_loop_1 /abs/episode0.hdf5 0 gen test random 100 False
```

> 说明：这里的 `0` 是 `mask_idx`（mask 存放目录的编号），不一定要等于 episode 的 idx。

---

## 4) 批处理脚本

### 批量导出首帧（用于批量做 mask）

```bash
cd /home/liaohaoran/code/DemoGen/demo_generation
bash scripts_sh/batch_export_frame.sh beat_block_hammer_loop_1 beat_block_hammer_loop loop1-8-all 0 9
```

### 批量生成（只跑 mask 已就绪的 episode）

跳过缺 mask 的 episode：

```bash
cd /home/liaohaoran/code/DemoGen/demo_generation
bash scripts_sh/batch_gen.sh beat_block_hammer_loop_1 beat_block_hammer_loop loop1-8-all 0 9 --skip_missing_masks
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

## 6) 兼容入口（Deprecated）

`scripts_sh/pipeline*.sh`、`scripts_sh/batch_extract.sh` 仍保留用于兼容旧命令，内部会转发到新脚本。

更详细的脚本参数与示例，也可以直接看：
- `scripts_sh/README.md`
