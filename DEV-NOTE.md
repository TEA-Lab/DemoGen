## Point-cloud video render removed -- 2026-08-25

`augment.py`'s `render_pointcloud_video` (matplotlib scatter
video) deleted -- not called from `main()`, not needed. DemoGen's own
`point_cloud_to_video` (`demogen.py`, gated by `generation.render_video`)
stays untouched -- upstream capability, always `False` in this pipeline's
configs, out of scope here.

## Active-arm + rotation-pivot extraction moved into demo_generation -- 2026-08-25

Both lived in `long_horizon_pipeline/task_config.py` only because DemoGen
never had robosuite access before the env merge above. Moved into new
`demo_generation/demo_generation/sim_utils.py` (sibling to `mask_util.py`):
`get_ee` + `measure_active_arm` moved verbatim; `extract_rotation_pivot` is
**new** -- `rotation_pivots.json` had zero generator script before this,
100% manually authored. New function derives world pivot/axis from
MuJoCo's body-local `jnt_pos`/`jnt_axis` transformed through the joint's
parent body's world `xpos`/`xmat` (same pattern `get_ee` uses for sites).
Wired into `extract.py` as `extract_rotation_pivots`, called alongside
`measure_active_arms` (same env #1, no new `robosuite.make()`). Subtask-
boundary slicing and the 3 script entry-points stay in
`long_horizon_pipeline/` -- orchestration, not skill-augmentation, per
DemoGen's own GH issue #6.

## DemoGen vendored into AceDojo, two envs merged into one -- 2026-08-25

The `acedojo`/`demogen` env split (robosuite+mujoco vs zarr+DemoGen) was assumed
load-bearing -- turned out not to be. Neither `demo_generation/setup.py` nor
`diffusion_policies/setup.py` pins a Python/numpy version, and `zarr==2.18.7`
(the version DemoGen's code is written against -- `zarr.Blosc`, `compressor=`
kwarg, v2 API) installs cleanly into `acedojo` (py3.11, numpy 2.2.5), no
conflicts, no downgrade. **Gotcha for the future**: a plain `pip install
--upgrade zarr` would silently pull v3 and break every `zarr.Blosc`/
`compressor=` call in `demogen.py`'s `save_episodes` -- pin stays `==2.18.7`.

`demo_generation/` and `diffusion_policies/` are copied (not git-submoduled)
into `AceDojo/third_party/DemoGen/` as a real, independent git clone (own
`.git`, `origin` pointing at `TEA-Lab/DemoGen`, excluded from AceDojo's own
git via `.gitignore`'s `third_party/DemoGen/` entry -- same pattern as
`cuTAMP-official`/`curobo-v0.7.8-official`). It's a snapshot, not a live sync:
this session's uncommitted work (long_horizon_pipeline/, CLAUDE.md,
DEV-NOTE.md, task_config.py, the SIM_CAMERA_CALIB/rotate_augment/pcd_rotate
additions to demogen.py) was copied on top of the fresh clone by hand, plus
`data/` (gitignored upstream, `data/**/wash_plates*` specifically) copied
wholesale so the vendored copy is immediately runnable, not just importable.

**Real, non-obvious blocker found during verification**: `demo_generation/`
and `diffusion_policies/` have no `__init__.py` on several directories
(including the top-level package dirs). The original `demogen` env's pip
(older setuptools) used legacy editable installs -- a plain sys.path prepend
that tolerates missing `__init__.py`. Modern pip's PEP 660 editable install
does real package discovery via `find_packages()`, which requires it --
without it, `pip install -e .` silently installs an EMPTY package (no
import error until you actually try `import demo_generation.demogen`, which
then fails with `ModuleNotFoundError`). Fixed by adding empty `__init__.py`
to every directory under both packages that lacked one -- zero behavior
change, pure import-mechanics fix.

`tasks/wash_and_return_plates.yaml`'s `repo_root` in the vendored copy points
at itself (`AceDojo/third_party/DemoGen`), not the original `DemoGen` repo --
so pipeline runs from there don't go stale against the original's data/.
Verified: `augment.py` end-to-end in the single `acedojo` env,
~53s, 4 stitched T=5382 episodes, matches the two-env baseline exactly.

## wash_and_return_plates (9 subtasks) -- IMPLEMENTED, validated 2026-08-23/24

object_ref: 1/9=cabinet (z-hinge, both doors), 2/7=sponge, 3/8=faucet handle (y-axis knob), 4/6=plate_1, 5=plate_1 (in-hand scrub, no relocation).

### Status
All 9/9 subtasks validated end-to-end incl. full stitch. `long_horizon_pipeline/augment.py` -> 4 stitched episodes, T=5382 each (matches original recording), no NaN. Subtask 5 = passthrough by design (no augmentation axis exists for in-hand scrub).

Physics-simulated render (`long_horizon_pipeline/render_physics.py`, `acedojo` env) is a separate deliverable from the point-cloud generation above -- real robosuite/MuJoCo replay, not a scatter plot. Real action_dim is 25, not 14 (right/left arm 6 each + torso 5 + head 3 + base 3 + 2 grippers) -- use `env.robots[0].composite_controller.create_action_vector(action_dict)`, it zero-fills unspecified parts, don't hand-concatenate. `_get_observations(force_update=True)` recomputes the ENTIRE active observable set including the camera render -- don't call it just to read EE pose; read `env.robots[0].eef_site_id[side]` -> `sim.data.site_xpos`/`site_xmat` directly instead. For rotate subtasks (1,9 cabinet; 3,8 faucet), the swing is frame-0-relative to that subtask's own start (confirmed from `rotate_augment`'s source, not guessed) -- must be driven every frame via `base_rad + delta_rad(t)`, never a one-shot teleport at subtask start (a one-shot version, tried first, produced a visible instantaneous door-angle snap on the joint's second touch, e.g. subtask 9 after subtask 1 already moved it -- masked on first touch since qpos starts at 0).

**KNOWN SIMPLIFICATION, not resolved**: `render_episode`'s translate branch teleports the object once at subtask start regardless of whether it's actually grasped at that instant. Worth checking the rendered video at any boundary where the same object was just released by a previous subtask.

**VALIDATED 2026-08-24, full 1-9 continuous render**: `data/videos/wash_plates_full9_sim_0.mp4`, T=5382 (exact match), no crash. Frame-checked the 8->9 boundary specifically (the joint's second touch, the case that exposed the one-shot-teleport bug): no snap, cabinet doors stay open through frame 3742 then close smoothly over ~15 frames, ends fully closed and flush. Fast but real motion, not a teleport -- matches the original recording's own timing (subtask 9 is "close_cabinet_and_home": door-close happens early in the subtask, the rest is homing).

### Per-subtask
- 2, 7 (sponge acquire/return): `one_stage_augment`, manual skill-1 frame from `datagen_info/gripper_action`'s open->close transition (54, 218) -- DemoGen's own auto-detector never found a threshold match on this scene.
- 1, 9 (cabinet open/close, both doors): `rotate_augment`, pivot/axis from `rotation_pivots.json`, angle_range (40,75)deg. Known simplification: left+right door fragments not fused (simultaneous, not sequential); stitch uses right-door only (see `augment.py`'s `augment_and_stitch` docstring).
- 3, 8 (faucet on/off): `rotate_augment`, pivot/axis from `rotation_pivots.json`, angle_range (60,120)deg. Needed a geom-selection fix, not a camera fix (below).
- 4, 6 (plate pick/store): `one_stage_augment`, manual skill-1 frame (703, 210). Needed the right camera + right frame, not a structural workaround (below).

### Bugs found + fixed
1. **mask_util.py hardcoded to a real Franka+RealSense rig** -- `restore_and_filter_pcd` assumes a specific robot-relative extrinsic + 1920x1080 RealSense intrinsics; sim point clouds raised `IndexError`. Fix: `SIM_CAMERA_CALIB` dict (per-camera/resolution K/R_ext) + `world_frame_filter_pcd`, opt-in via `cfg.sim_camera_masking`. Gotcha: mask resolution must match the calib_key's resolution exactly -- 128x128 masks were empty for small objects (plate_1, faucet_handle) because the object itself was sub-pixel there, not a calib mismatch. Standardized on 480x480.
2. **faucet_handle misdiagnosed as camera occlusion** -- real cause: `sink_main_group_g13` is a sibling geom on the SAME body as `sink_main_group_handle_main`, not a separate blocker. Fix: match by body membership (`np.isin(geom_ids, handle_geom_ids)`), not name prefix. Works with the plain birdview camera, no closeup needed. Follow-on: subtask 8's raw mask was only 33px, too sparse for the 1024-point cloud to register after reprojection -- fixed with 4-iteration binary dilation.
3. **plate_1 misdiagnosed as camera occlusion** -- real cause: the subtask-boundary frame is still mid-transition from the PREVIOUS subtask, not the actual grasp moment. Fix: use `datagen_info/gripper_action`'s open<->close transition to find the real grasp/release frame (subtask 4: 2502, subtask 6: 3113), then `robot0_left_wrist` (existing wrist camera) gives a clean shot. Gotcha: wrist camera is not world-fixed, needs a one-off snapshot calibration per subtask.

### Lesson
~10 failed camera-repositioning attempts were all solving the wrong problem. Real bugs were a geom-naming mistake and a wrong reference frame, each fixable in a few lines once diagnosed by looking directly at the segmentation-id-at-pixel. Check geom/body identity and frame timing before adding another camera.

### Config-driven refactor (2026-08-24)
Parameterized so a future long-horizon task reuses these scripts as-is instead of copy-pasting them. Every previously-hardcoded per-subtask fact (kind, arm, object/joint, angle range, mask camera/frame strategy) now lives in one file, `tasks/wash_and_return_plates.yaml`, read via `long_horizon_pipeline/task_config.py`'s `load_task_config()`. That module also holds the reusable primitives (mask matching, gripper-transition frame finding, EE reads, angle recovery, joint drive) extracted out of the individual scripts.

Real duplication this fixed: the same 9-subtask table used to be hand-maintained in 4 different shapes across 4 scripts (`SUBTASK_ORDER` tuples, `GROUP_A_SUBTASKS`/`GROUP_BC_*` lists, `GROUP_A`/`GROUP_BC_ANGLE_RANGE` dicts, `SUBTASK_SPEC` dict) -- one source of truth now. Also folded phase1's mask capture from two passes (a naive first pass in the extraction script + a second pass fixing 2 of 9 subtasks) into one config-driven pass, since the config already encodes the correct per-subtask strategy.

Whole folder moved + renamed: `demo_generation/wash_plates_pipeline/` -> `long_horizon_pipeline/` at repo root, sibling to `demo_generation/`/`diffusion_policies/`/etc, not nested one level too deep inside one specific library's install root (it's a downstream application, not part of the DemoGen package). Deleted as fully superseded, no unique value: `phase1_fix_masks.py` (folded into config-driven mask capture), `wash_plates_rotate_template.yaml` and the 4 `demo_generation/demo_generation/config/wash_plates_subtask{2,4,6,7}_*.yaml` files (DemoGen OmegaConf configs now built in-memory from the task config), and the stale pre-refactor `demo_generation/wash_plates_boundaries.py` original.

### Merged into 3 scripts (2026-08-24)
Initial refactor split by logical step (9 files) rather than by the two constraints that actually force a split: the `acedojo`/`demogen` env boundary (robosuite vs zarr) and the disk handoff between pipeline stages. Real minimum given those two constraints is 3 scripts, not 9 -- merged down to that:
- `extract.py` (acedojo env): boundaries + point-cloud/state/action extraction + active-arm measurement (was `phase2_extract_boundaries.py` + `phase1_extract.py` + `phase1_active_arm.py`) + mask capture (was `phase1_capture_masks.py`). Two `robosuite.make()` calls inside one script/process, not one -- point-cloud extraction and mask capture need different camera resolutions (128x128 vs 480x480) and forcing them onto one resolution would've made the expensive 5382-frame extraction loop slower for no reason. Active-arm measurement now uses `get_ee` (direct site read) instead of `_get_observations(force_update=True)` -- same class of camera-render waste already fixed in the render script, just hadn't been applied here yet.
- `augment.py` (demogen env): slice-to-zarr + augment (DemoGen calls) + stitch + zarr->npz export + point-cloud video (was `phase2_slice_to_zarr.py` + `phase4_stitch.py` + `phase4a_export_all_npz.py` + `phase4b_render_pointcloud_video.py`). The point-cloud video script had never actually been refactored to be config-driven in the first pass -- still fully hardcoded paths/subtask count; fixed while merging.
- `render_physics.py` (acedojo env, was `phase5_render_full9_sim.py`): kept separate from `extract.py` despite being the same env, because it runs AFTER `augment.py`, not before -- can't merge scripts that need to run on opposite sides of the SAME pipeline stage.
- `regression_tests/` removed entirely (pre-config-driven single-subtask scripts, already broken -- referenced the deleted static YAML configs).

**Re-verified end-to-end 2026-08-25** after this merge, post-refactor. 3 bugs found+fixed along the way: (1) `augment_and_stitch` still read the removed per-subtask `n_gen_per_source` override field -- `AttributeError`, reverted to plain `n_demos`. (2) `default_mask_calib_key` derived the mask calib resolution from `cfg.point_cloud['height']` (128, the pcd-extraction resolution) instead of the actual 480 masks were captured at (`extract.py`'s hardcoded `CAM_H`/`CAM_W`) -- empty-mask crash on every birdview subtask without an explicit override. (3) `find_gripper_transition_frame` assumed a 1D array; this recording's `gripper_action` is `(N,2)` bimanual, and the columns are NOT a fixed left/right mapping -- verified empirically across subtasks 2/4/6/7 that whichever column is NOT already in the target open/close state at the window's start is the one that shows the transition (e.g. subtask 4: col1 starts open, shows the close; subtask 7: col0 starts closed, shows the open). Fixed by trying both columns. `augment.py` (no video step) now runs in 49.3s for all 9 subtasks.

**Render perf investigated 2026-08-25** (`render_physics.py`, one full episode = 34m16s). Profiled: `mjr_render`+`mjr_readPixels` 52%, physics substeps (`mj_step1`/`mj_step2`, 25/outer-step) 21%, robocasa's unused reward/success tracking (`wash_state.py`'s `_object_collision_geom_ids`/`check_contact`, discarded by this script) ~12%. Tried dropping camera resolution 480->128 expecting a big win on the 52% -- measured NO change (49.5s vs 50.7s render, 43.6s vs 33.5s readback). Root cause: `MjRenderContextOffscreen` allocates a fixed 640x480 buffer regardless of requested camera size (`binding_utils.py:57`, not exposed via `robosuite.make()`); the real per-call cost is scene-geometry submission, not fill-rate. Reverted to 480. Only remaining real lever is patching vendor `step()` to skip the unused reward calc (~12%) -- not done, user declined (vendor code risk for a modest win).

### Files
- `long_horizon_pipeline/task_config.py` -- schema + reusable primitives (see above)
- `long_horizon_pipeline/extract.py`, `augment.py`, `render_physics.py` -- the 3 pipeline scripts (see "Merged into 3 scripts" above). All take `--task-config tasks/wash_and_return_plates.yaml`; `render_physics.py` also takes `SUBS=<digits>`/`N_EPS=<int>` env vars to render a subset.
- `tasks/wash_and_return_plates.yaml` -- the task config, all 9 subtasks
- `data/wash_plates/subtask_frames.json`, `active_arms.json`, `rotation_pivots.json`
- `data/datasets/source/wash_plates.npz` -- 5382-frame extraction, 14-dim dual-arm state
- `data/datasets/source/wash_plates_subtask{N}[_{door}].zarr` -- 10 per-subtask/door slices
- `data/sam_mask/wash_plates_subtask{1,2,3,4,6,7,8,9}[_{door}]/0/*.jpg`
- `data/datasets/generated/wash_plates_subtask{N}[_{door}]_test_4.zarr` -- per-subtask outputs (4 episodes each)
- `data/datasets/stitched/wash_plates_full9_{0..3}.npz` -- stitched point-cloud output, 4 episodes, T=5382 each
- `data/videos/wash_plates_full9_{0..3}.mp4` -- point-cloud scatter video
- `data/videos/wash_plates_subtask2_sim_{0..3}.mp4` -- physics-simulated render, subtask 2 only (first pass; generator script removed as redundant, use `render_physics.py SUBS=2` to reproduce)
- `data/videos/wash_plates_full9_sim_0.mp4` -- physics-simulated render, full 1-9 continuous
