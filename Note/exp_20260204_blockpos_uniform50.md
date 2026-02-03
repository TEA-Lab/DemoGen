# 实验记录：用第45帧 endpose 近似 block 位置，均匀选取 50 条源 episode（用于 1:4 纯合成）

日期：2026-02-04

## 目标
从 **200 条源数据**（`loop1_rbt`）中挑选 **50 条 episode**，使 **block 位置分布尽可能均匀覆盖**、并与 200 条整体分布接近；后续用于构造 **1:4 纯合成数据集**（每条源 episode 合成 4 条）。

数据路径（源 episode）：
- `/home/liaohaoran/code/RoboTwin/data/bbhl_demogen/loop1_rbt/data/episode*.hdf5` （共 200 个）

## 关键假设（来自经验提示）
- **第 45 帧（t=45）的 `endpose` 可以近似作为 block 的位置**

在该数据中：
- `endpose` shape: `(T, 14)`，其中 `[0:7]` 与 `[7:14]` 分别对应左右臂（含 xyz + 其他）
- 经过扫描 200 个 episode：
  - **左臂** `endpose[t=45, 0:7]` 的 `(x,y)` 几乎不变（跨 episode 基本常量）
  - **右臂** `endpose[t=45, 7:14]` 的 `(x,y)` 跨 episode 变化显著（可用作 block 位置代理）

因此：
- 本次用 **右臂 `endpose[t=45, 7:14]` 的 `(x,y)`** 作为 **block 位置代理点**。

备注：`object_pos` 下仅发现 `hammer`（`object_pos/hammer`），没有直接的 `block` 键。

## 选取策略：Farthest Point Sampling (FPS)
对 200 个 episode 的代理点集 $\{(x_i,y_i)\}$ 做 FPS：
- 起点：选择距离整体均值最近的点（`--start center`）
- 迭代：每次加入与当前已选集合“最近距离最大”的点，以获得更均匀的覆盖

实现脚本：
- `LoopBreaker/script/select_blockpos_episodes.py`

## 产物（已生成）
- JSON（包含 50 个 episode 编号 + 推荐 xlim/ylim）：
  - `LoopBreaker/data/utils/episode_selection/loop1_blockpos_uniform50.json`
- CSV（记录所有 episode 的 block 代理位置）：
  - `LoopBreaker/data/utils/episode_selection/loop1_blockpos_t45_right_xy.csv`

## 选出的 50 条 episode 编号（已排序）

```
[0, 3, 4, 11, 12, 13, 28, 33, 35, 39, 44, 53, 55, 65, 66, 67, 68, 69, 74, 77, 81, 82, 84, 99, 102, 105, 107, 108, 110, 111, 115, 119, 125, 127, 130, 133, 138, 141, 142, 148, 152, 154, 167, 170, 173, 175, 181, 183, 185, 190]
```

## 推荐的 target xlim/ylim（用于合成时的 target 分布范围）
基于 200 条代理点的稳健分位数范围：
- 取 **p1~p99**，再加 `margin=0.01`

结果：
- `xlim = [0.0412584576, 0.1595389288]`
- `ylim = [-0.1305003104, 0.1043529267]`

分位数边界（不含 margin）：
- p1~p99：
  - x: `[0.0512584576, 0.1495389288]`
  - y: `[-0.1205003104, 0.0943529267]`

## 复现命令

```bash
python /home/liaohaoran/code/LoopBreaker/script/select_blockpos_episodes.py \
  --data-root /home/liaohaoran/code/RoboTwin/data/bbhl_demogen/loop1_rbt/data \
  --frame-idx 45 --arm right --k 50 \
  --out-json /home/liaohaoran/code/LoopBreaker/data/utils/episode_selection/loop1_blockpos_uniform50.json \
  --out-csv  /home/liaohaoran/code/LoopBreaker/data/utils/episode_selection/loop1_blockpos_t45_right_xy.csv
```

可选：随机起点（可复现实验变化）

```bash
python /home/liaohaoran/code/LoopBreaker/script/select_blockpos_episodes.py \
  --start random --seed 42
```

## 下一步（1:4 纯合成落地建议）
- 用以上 50 条源 episode 作为“源子集”
- 合成时将 target 的平面分布限制在上述 `xlim/ylim` 内（或根据训练需求微调 margin/分位数）
- 每条源 episode 合成 4 条（得到 200 条纯合成），用于后续与 1:1、1:200 形成对照
