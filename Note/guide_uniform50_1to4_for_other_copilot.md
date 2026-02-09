# 给另一个 Copilot 的完整指引：uniform50 源子集 → 1:4 纯合成批量生成

日期：2026-02-04

> 场景假设（对方账号）
> - 只有 2 个代码库：`DemoGen/` 与 `RoboTwin/`
> - 只有 2 个数据文件夹：
>   1) 源数据（200个 `episode*.hdf5`）
>   2) mask 文件夹（已准备好的 hammer/block 两张 jpg）
> - 目标：按指定 50 条源 episode（uniform 覆盖 block 位置）做 **1:4 纯合成**（50×4=200条生成 episode）。

---

## 0. 这次选取 uniform50 的结论（直接复制即可）

### 0.1 50 条源 episode id（已排序）

```
0 3 4 11 12 13 28 33 35 39 44 53 55 65 66 67 68 69 74 77 81 82 84 99 102 105 107 108 110 111 115 119 125 127 130 133 138 141 142 148 152 154 167 170 173 175 181 183 185 190
```

### 0.2 block 位置代理与 xlim/ylim（解释用）
- 使用经验：**第 45 帧 endpose 近似 block 位置**
- 扫描发现：左臂 t=45 几乎不变；右臂 t=45 的 (x,y) 跨 episode 变化明显
- 因此用 **右臂 `endpose[t=45, 7:14]` 的 (x,y)** 作为 block 位置代理

基于 200 条源 episode 的代理分布，稳健范围（p1~p99）+ margin=0.01：
- `xlim = [0.0412584576, 0.1595389288]`
- `ylim = [-0.1305003104, 0.1043529267]`

> 注意：DemoGen 里 `trans_range` 是 **平移增量(delta)**，不是绝对位置。
> 这次为了“1:4 每条源生成 4 条且尽量不改变整体分布”，建议用很小的 jitter（见下文 config）。

可选（如果你想从 200 条源 episode 里重新计算/复现 uniform50）：
- 脚本在 `RoboTwin/script/select_blockpos_episodes.py`
- 用法见脚本 docstring（需要提供 `--data-root`、`--out-json`、`--out-csv`）

---

## 0.3 （重要）新账号常见缺失：RoboTwin 资产未下载（例如 URDF）

`RoboTwin/assets/` 默认被 `.gitignore` 排除，第一次使用需要下载并解压资产包（含 `embodiments.zip`，里面有 `X5A.urdf`）。

检查：

```bash
ls -la RoboTwin/assets/embodiments/ARX-X5/X5A.urdf || echo "MISSING_URDF"
```

一键下载/解压：

```bash
bash RoboTwin/script/_download_assets.sh
```

---

## 1. 目录约定（对方账号必须对齐）

下面用两个变量描述对方账号的“两个数据文件夹”：

- `SRC_DIR`：源 episode 的目录（包含 `episode0.hdf5 ... episode199.hdf5`）
- `MASK_DIR`：mask 根目录（里面有 `beat_block_hammer_loop_1/<episode_id>/hammer.jpg` 与 `block.jpg`）

在 DemoGen 的脚本体系里，mask 默认会从：

- `$DEMOGEN_DATA_ROOT/sam_mask/<source_name>/<mask_idx>/{hammer,block}.jpg`

读取。

因此要求：
- 把 `MASK_DIR` 放到（或软链接到）`DemoGen/data/sam_mask/` 下面，确保最终路径为：
  - `DemoGen/data/sam_mask/beat_block_hammer_loop_1/<episode_id>/hammer.jpg`
  - `DemoGen/data/sam_mask/beat_block_hammer_loop_1/<episode_id>/block.jpg`

---

## 2. 用哪个脚本合成？

### 2.1 单条生成入口（最核心）
- `DemoGen/scripts_sh/demogen.sh`（stage=gen）

它支持直接给 **绝对路径 hdf5**（不依赖 RoboTwin 代码库）：

```bash
bash DemoGen/scripts_sh/demogen.sh <demogen_task> </abs/episode0.hdf5> <mask_idx> gen [range] [mode] [n_gen] [render_video]
```

### 2.2 按指定 episode 列表批量生成（推荐）
本仓库已准备好一个“按列表跑”的模块：
- `DemoGen/scripts_sh/modules/batch_gen_list.sh`

它内部会对每个 episode 调用 `demogen.sh ... --stage gen`。

---

## 3. 要修改哪个配置文件？怎么改？

为了避免影响你之前的默认实验，这里不改老的 `beat_block_hammer_loop_1.yaml`，而是新增/使用一个专用配置：

- `DemoGen/demo-generation/config/beat_block_hammer_loop_1_uniform50_1to4.yaml`

关键点：
- `source_name` 仍然是 `beat_block_hammer_loop_1`（这样才能复用 mask 目录结构）
- `generation.range_name = uniform50_1to4`
- `generation.n_gen_per_source = 4`
- `trans_range.uniform50_1to4.target` 设为 **很小的 jitter**（默认 ±0.005）

如果你希望更“动一点”，可以把 jitter 改成：
- ±0.01（更强）或 ±0.02（可能更容易触发 IK 分支跳变，不推荐一上来就大）

对应修改位置：

```yaml
trans_range:
  uniform50_1to4:
    target: [[-0.005, -0.005, 0], [0.005, 0.005, 0]]

generation:
  range_name: uniform50_1to4
  n_gen_per_source: 4
```

---

## 4. 开始批量合成（按指定 50 条源数据）

### 4.1 建议先设置 DEMOGEN_DATA_ROOT
确保 DemoGen 输出、mask 读取都指向 `DemoGen/data`：

```bash
export DEMOGEN_DATA_ROOT=/home/你的用户名/你的workspace/DemoGen/data
```

（如果不设置，脚本一般也会默认用 DemoGen/data，但建议显式写，少踩坑。）

### 4.2 快速检查：mask 是否齐全（抽查 1 条）

```bash
bash DemoGen/scripts_sh/demogen.sh beat_block_hammer_loop_1_uniform50_1to4 \
  ${SRC_DIR}/episode0.hdf5 0 wait_mask
```

### 4.3 批量生成：50×4 = 200 条
把下面三行替换成你对方账号的实际路径：

```bash
export SRC_DIR=/abs/path/to/source_episode_dir
export DEMOGEN_DATA_ROOT=/abs/path/to/DemoGen/data
EP_LIST="0 3 4 11 12 13 28 33 35 39 44 53 55 65 66 67 68 69 74 77 81 82 84 99 102 105 107 108 110 111 115 119 125 127 130 133 138 141 142 148 152 154 167 170 173 175 181 183 185 190"

bash DemoGen/scripts_sh/modules/batch_gen_list.sh \
  --demogen_task beat_block_hammer_loop_1_uniform50_1to4 \
  --source_dir "${SRC_DIR}" \
  --episodes "${EP_LIST}" \
  --n_gen 4
```

### 4.4 输出在哪里？怎么验收数量？
输出 episode 会追加写到：

- `${DEMOGEN_DATA_ROOT}/datasets/generated/beat_block_hammer_loop_1_uniform50_1to4_4_episodes/episode*.hdf5`

验收：

```bash
ls -1 ${DEMOGEN_DATA_ROOT}/datasets/generated/beat_block_hammer_loop_1_uniform50_1to4_4_episodes/episode*.hdf5 | wc -l
```

期望：`200`

---

## 5. 常见坑

1) **输出目录被覆盖/混到别的实验**
- 这就是为什么我们用新的 `demogen_task` + 新的 `range_name`。目录名里会包含它们。

2) **mask 路径不对**
- 一定要是：`DemoGen/data/sam_mask/beat_block_hammer_loop_1/<eid>/{hammer,block}.jpg`
- `source_name` 必须是 `beat_block_hammer_loop_1`（不要改）

3) **只有 DemoGen + LoopBreaker 没有 RoboTwin**
- 生成时一定用“绝对 hdf5 路径”的调用方式（本指引已全部按这种方式写）。

4) **IK 抖动/失败**
- 先保持 jitter 小（±0.005）
- 若仍失败，进一步减小；若过于保守再逐步放大。

