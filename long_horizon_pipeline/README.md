# long_horizon_pipeline

Orchestration around DemoGen for multi-subtask tasks (DemoGen itself only
augments one skill on one object per call). See repo-root `CLAUDE.md` for
why this exists; see `DEV-NOTE.md` for implementation history/gotchas.

## Prerequisites

- One conda env: `acedojo` (robosuite/MuJoCo + DemoGen, vendored under `AceDojo/third_party/DemoGen`, see DEV-NOTE.md).
- A task config, e.g. `tasks/wash_and_return_plates.yaml`.

Run every command from the repo root.

## Run order

```bash
conda activate acedojo
python long_horizon_pipeline/extract.py --task-config tasks/wash_and_return_plates.yaml
python long_horizon_pipeline/augment.py --task-config tasks/wash_and_return_plates.yaml
python long_horizon_pipeline/render_physics.py --task-config tasks/wash_and_return_plates.yaml
```

## Scripts

| Script | CLI | Env vars |
|---|---|---|
| `extract.py` | `--task-config` | `PHASE1_LIMIT=<int>` caps frames processed (debug) |
| `augment.py` | `--task-config`, `--n-episodes` (overrides config's `n_gen_per_source`) | -- |
| `render_physics.py` | `--task-config` | `SUBS=<digits>` renders a subtask subset (e.g. `SUBS=19`), `N_EPS=<int>` episode count |

`task_config.py` is shared, not run directly -- all three scripts import it.

## Outputs

- `extract.py`: `data/{source_prefix}/subtask_frames.json`, `active_arms.json`, `rotation_pivots.json`, `data/datasets/source/{source_prefix}.npz`, `data/sam_mask/{source_prefix}_subtask*/0/*.jpg`
- `augment.py`: `data/datasets/generated/{source_prefix}_subtask*_export.npz`, `data/datasets/stitched/{source_prefix}_full9_*.npz`
- `render_physics.py`: `data/videos/{source_prefix}_full9_sim_*.mp4` -- the physics-simulated render
