# DemoGen scripts_sh

这组脚本参考 RoboTwin 的 `scripts_sh` 风格：

- **参数仅作为“统一路径形式”下的数据目录/配置文件搜索依据**（task_name / task_config / episode_idx），尽量把其它细节留给 hydra 配置。
- **LangSAM/mask 步骤不做无脑自动化**：集群侧只导出首帧并给出需要上传的 mask 路径；你可以按当前流程本地生成 mask 再回传。

## 依赖/环境

- 推荐在 conda 环境 `demogen` 下运行（可用 `DEMOGEN_CONDA_ENV` 覆盖）。
- 默认自动探测 sibling `../RoboTwin` 作为 `ROBOTWIN_ROOT`（可显式 export 覆盖）。

## 一键入口（推荐）

`demogen.sh` 是统一入口（RoboTwin 风格命名），按 stage 分步执行。

> 兼容性：旧入口 `pipeline.sh` 仍保留，但已标记为 **DEPRECATED**，内部会转发到 `demogen.sh`。

同时支持两种调用风格：

- **显式参数风格**：带 `--xxx`（更清晰，适合写脚本）
- **RoboTwin 风格位置参数**：尽量不写 `--`，按顺序给参数（更像 RoboTwin 的 `*.sh`）

### 1) 集群上导出首帧（extract）

```bash
bash demo_generation/scripts_sh/demogen.sh \
  --demogen_task beat_block_hammer_loop_1 \
  --task_name beat_block_hammer_loop \
  --task_config loop1-8-all \
  --episode_idx 0 \
  --stage extract
```

同等的“位置参数风格”写法：

```bash
bash demo_generation/scripts_sh/demogen.sh beat_block_hammer_loop_1 beat_block_hammer_loop loop1-8-all 0 extract
```

输出会提示你把 mask 上传到：

- `$DEMOGEN_DATA_ROOT/sam_mask/<source_name>/<mask_idx>/<mask_object>.jpg`
- `$DEMOGEN_DATA_ROOT/sam_mask/<source_name>/<mask_idx>/<mask_target>.jpg`

### 2) 等待 mask 就绪（wait_mask，可选）

```bash
bash demo_generation/scripts_sh/demogen.sh \
  --demogen_task beat_block_hammer_loop_1 \
  --task_name beat_block_hammer_loop \
  --task_config loop1-8-all \
  --episode_idx 0 \
  --stage wait_mask
```

位置参数风格：

```bash
bash demo_generation/scripts_sh/demogen.sh beat_block_hammer_loop_1 beat_block_hammer_loop loop1-8-all 0 wait_mask
```

### 3) 运行合成（gen）

```bash
bash demo_generation/scripts_sh/demogen.sh \
  --demogen_task beat_block_hammer_loop_1 \
  --task_name beat_block_hammer_loop \
  --task_config loop1-8-all \
  --episode_idx 0 \
  --stage gen
```

位置参数风格（含可选覆盖：range/mode/n_gen/render_video）：

```bash
bash demo_generation/scripts_sh/demogen.sh beat_block_hammer_loop_1 beat_block_hammer_loop loop1-8-all 0 gen test random 5 True
```

生成输出默认在：`$DEMOGEN_DATA_ROOT/datasets/generated/`。

## 分步脚本

新脚本（推荐）：

- `export_frame.sh`：从 `episode*.hdf5` 导出首帧/全帧到 `sam_mask/.../vis_all/`
- `wait_mask.sh`：等待/检查 object&target mask jpg
- `gen.sh`：运行 hydra DemoGen（会 override `source_path`、`data_root`、`mask_demo_ids`）
- `write_loop_times.sh`：从 `*_episodes/` 写出 `loop_times.txt`（支持 `--out`）

批处理：

- `batch_export_frame.sh`：批量导出首帧
- `batch_gen.sh`：批量生成（mask 缺失可选跳过）

旧脚本（DEPRECATED，仍可用，会转发到新脚本）：

- `pipeline.sh` → `demogen.sh`
- `pipeline_00_extract_frame.sh` → `export_frame.sh`
- `pipeline_10_wait_mask.sh` → `wait_mask.sh`
- `pipeline_20_gen_demo.sh` → `gen.sh`
- `pipeline_30_write_looptimes.sh` → `write_loop_times.sh`
- `batch_extract.sh` → `batch_export_frame.sh`

## 重要约定：mask_idx 与覆写

在“单条源 episode*.hdf5”模式下，DemoGen 的内部 demo_idx 通常是 0。

为了让 mask 按 RoboTwin 的 episode index 存储且避免覆盖，脚本会自动设置：

- `mask_demo_ids=[<mask_idx>]`

因此你可以把 mask 放到：

- `.../sam_mask/<source_name>/<episode_idx>/`（默认 mask_idx=episode_idx）

而 DemoGen 仍能在内部 demo_idx=0 时正确读到该目录。

## 如何切换其他源数据（HDF5）

两种方式二选一：

1) **按 RoboTwin 数据目录结构推断**（推荐，最省参数）：

```bash
bash demo_generation/scripts_sh/demogen.sh <demogen_task> <task_name> <task_config> <episode_idx> extract
```

2) **直接给一个 HDF5 路径**（不依赖 ROBOTWIN_ROOT）：

```bash
bash demo_generation/scripts_sh/demogen.sh <demogen_task> </abs/episode0.hdf5> 0 extract
```

这两种方式最终都会通过 hydra override 把 `source_path=<resolved_h5>` 传给 `demogen.py`。
