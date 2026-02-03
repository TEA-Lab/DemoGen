# bbhl_demogen/loop1_rbt 源 episode 选择记录（t=45 右臂 endpose proxy, FPS）

日期：2026-02-04

## 数据与方法

- 源数据目录：`/home/liaohaoran/code/RoboTwin/data/bbhl_demogen/loop1_rbt/data`（`episode*.hdf5`）
- proxy：`endpose[t=45, 7:14]` 的 `(x,y)`（右臂 slice），用于近似 block 位置
- 选择：在 2D proxy 点上做 Farthest Point Sampling（FPS），`--start center`（确定性）
- 建议可视化范围（所有 episode 的 1%~99% 分位 + margin=0.01）：
  - xlim: `[0.041258, 0.159539]`
  - ylim: `[-0.1305, 0.104353]`

选择脚本：`/home/liaohaoran/code/RoboTwin/script/select_blockpos_episodes.py`

同时输出了全量 proxy CSV：`DemoGen/Note/selected_sources/bbhl_loop1_rbt_t45_right_xy.csv`

## 1:m 且总生成数固定为 200 的选源结果

规则：总生成数固定 200，则对 1:m 取 `k = 200/m` 条源 episode，并对每条源生成 m 条。

### 1:4（k=50）

JSON：`DemoGen/Note/selected_sources/bbhl_loop1_rbt_t45_right_fps_k50.json`

episode id（升序）：

`0 3 4 11 12 13 28 33 35 39 44 53 55 65 66 67 68 69 74 77 81 82 84 99 102 105 107 108 110 111 115 119 125 127 130 133 138 141 142 148 152 154 167 170 173 175 181 183 185 190`

### 1:8（k=25）

JSON：`DemoGen/Note/selected_sources/bbhl_loop1_rbt_t45_right_fps_k25.json`

episode id（升序）：

`3 4 11 13 35 39 66 67 68 74 81 82 105 110 111 115 125 130 133 138 141 148 170 183 185`

### 1:10（k=20）

JSON：`DemoGen/Note/selected_sources/bbhl_loop1_rbt_t45_right_fps_k20.json`

episode id（升序）：

`3 4 11 13 35 39 66 68 74 81 82 110 111 115 133 138 141 148 170 185`

### 1:20（k=10）

JSON：`DemoGen/Note/selected_sources/bbhl_loop1_rbt_t45_right_fps_k10.json`

episode id（升序）：

`3 4 35 39 68 74 110 115 141 148`
