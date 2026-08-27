# DemoGen

## Environment

One conda env, `acedojo` - has robosuite/mujoco/sim AND zarr/DemoGen. This IS the DemoGen repo, vendored under `AceDojo/third_party/DemoGen` (own git history/remote pointing at TEA-Lab/DemoGen, see DEV-NOTE.md) -- the only copy, no separate project-folder original exists anymore. See DEV-NOTE.md for why the old `demogen`/`acedojo` two-env split (assumed zarr v2 + robosuite were incompatible) turned out to be unnecessary.

## Capabilities

- Translate (free rigid pick-place): `one_stage_augment` / `two_stage_augment`, xyz shift only.
- Rotate (fixed-pivot articulation - hinge/handle): `rotate_augment` + `pcd_rotate(pcd, rot_center, rot_axis, rot_degree)`, arbitrary axis (`R.from_rotvec`). Pivot/axis from ground-truth sim joint state, auto-extracted via `demo_generation.sim_utils.extract_rotation_pivot` (`jnt_pos`/`jnt_axis` transformed to world frame) - was manually authored before 2026-08-25, see DEV-NOTE.md. Swing angle sampled per demo from `angle_range`, frame-0-relative to that subtask's own start, not a constant offset - check rotate_augment's body before replaying in physics.
- Contact-only, no relocation (e.g. scrub): off-primitive. Route as passthrough.
- Constraint: `generate_demo()`'s `task_n_object` must be 1 or 2 (demogen.py:207-212), else `NotImplementedError`. "2" = one object, 2 pose-anchors (pick+place), NOT two objects. No N-object chaining. GH issue #6 (author): decompose long-horizon tasks into per-subtask segments + stitch, don't fight the monolith.
- Paper (2502.16932) reports success on articulated tasks (Drawer-Close, Faucet-Open, Handle-Press) - no config shipped in this repo. GH #7: mainline as shipped was translation-only.

## long_horizon_pipeline/ (repo root)

DemoGen augments ONE skill on ONE object per call. A multi-subtask task (e.g. wash_and_return_plates, 9 skills) needs orchestration DemoGen has no concept of: slice a full episode into per-subtask segments, call DemoGen once per subtask, stitch the augmented fragments back into one continuous demonstration, physics-verify the result. That's what this directory is - glue around DemoGen, not part of it. 3 scripts (`extract.py`, `augment.py`, `render_physics.py`), split by the on-disk handoff between pipeline stages (the old `acedojo`/`demogen` env boundary that used to also force this split is gone, see DEV-NOTE.md).

`tasks/*.yaml` (repo root, not `demo_generation/demo_generation/config/`) holds the per-subtask orchestration facts (boundaries, active arm, mask strategy) - a different schema from DemoGen's own native configs (`egg.yaml` etc., Hydra-loaded, one per single `DemoGen()` call). DemoGen never reads `tasks/*.yaml` directly; `long_horizon_pipeline/task_config.py` reads it and builds DemoGen-native configs in-memory at runtime.

## Related docs

DEV-NOTE.md - full implementation record (wash_and_return_plates, 9 subtasks): bugs fixed, validation status, files. Check before assuming "needs new code."

## Coding requirements

- **argparse only for values that genuinely vary per invocation** - not fixed constants dressed up as flags.
- **Type hints on every function**, including inner closures.
- **Docstrings**: one line for simple functions, ≤3 lines for a module. Comments explain *why*, not *what* - don't restate what's already documented.