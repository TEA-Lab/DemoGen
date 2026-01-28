# Copilot Context & Mission Brief: DemoGen Pipeline "Breakthrough"

This document serves as a context anchor for the AI assistant to understand the project's current state, the critical fixes applied, and the remaining roadmap to achieve a fully functional data generation pipeline.

## 1. Ultimate Goal (Mission)
**Goal**: Establish a seamless, automated "Sim-to-Train" data pipeline.
**Flow**: `RoboTwin (Single Source HDF5)` -> `DemoGen (100x Synthetic HDF5s)` -> `Policy Training (DP3 Ready)`

**Success Criteria (The "Definition of Done")**:
1.  **Pipeline Integrity**: Successfully generate 100+ synthetic episodes from a single seed episode without crashing.
2.  **Structural Consistency**: Generated HDF5 files must have identical keys, groups, and data formats as RoboTwin source files.
    *   *Crucial*: RoboTwin stores actions in `/joint_action/vector`, not top-level `/action`.
    *   *Strict Mode*: Enabled `strict_output_match_source: true` to align dtypes and remove specific DemoGen attributes.
3.  **Semantic Consistency**:
    *   **Visual**: Objects/Targets in point clouds must match the augmented positions (Verified via SAM masks).
    *   **Endpose**: End-effector trajectories must be smooth, continuous, and physically reachable (Fixed).
    *   **Joint Action**: Joint angles (solved via IK) must drive the robot to the generated Endpose without singularities or sudden jumps.
4.  **Training Readiness**: The dataset must be directly loadable by downstream training scripts (e.g., Diffusion Policy) without modification.

## 2. Status: What has been Fixed & Investigated

We have successfully resolved critical Endpose mutations and defined the data alignment strategy.

### A. Major Bug Fixes (Endpose Stability)
*   **Issue**: Severe "teleportation" of the End-Effector during `motion-2` -> `skill-2` transitions.
*   **Root Cause 1 (Z-Axis Loss)**: `augment_two_stage.py` was hardcoded to only accumulate X/Y offsets (`trans_sofar[:2]`), discarding Z-axis motion. -> **Fixed**: Changed to `[:3]`.
*   **Root Cause 2 (Physical Nonsense)**: Code was subtracting `action` (Joint Angles) from `state` (Cartesian Pose) to subtract "previous frame" impact, leading to garbage coordinates. -> **Fixed**: Refactored to use purely state-based deltas (`state[t+1] - state[t]`).
*   **Outcome**: Endpose trajectories are now geometrically consistent with point cloud augmentations.

### B. Data Structure & Semantics (The "RoboTwin Gap")
*   **Discovery**: RoboTwin uses `/joint_action/vector` (Joint Space) as the training supervisor, while DemoGen internally operates on `endpose` (Cartesian Space).
*   **Decision**: We **cannot** simply reuse source `joint_action` because the augmentation changes the robot's physical target.
*   **Solution**: Enabled `synth_joint_action_from_endpose: true` with `backend: ik`.
*   **Validation**: 
    *   **IK Activity**: Confirmed via `check_generated_joint_action.py` that 7/14 dimensions (Right Arm) are active, implying IK is working.
    *   **Structure**: Confirmed HDF5 structure matches Source (Keys/Shapes aligned). Note: `joint_action` is `float32` (Gen) vs `float64` (Src), generally acceptable.
    *   **IK Params**: Verified `beat_block_hammer_loop_1.yaml` matches `RoboTwin/assets/embodiments/ARX-X5/config.yml` (Global Trans & Delta Matrix).

### C. Critical IK Chain Fix (End-Link Alignment)
*   **Issue**: IK chain tip defaulted to `camera_joint`, but `endpose` semantics correspond to `link6` (wrist). This caused IK to align the wrong link and produced large joint errors.
*   **Fix**: Added a forced truncation of the IK chain to `ik_end_link_name`, with robust name mapping (`link6 -> joint6`).
*   **Result**: Write-stage IK aligns to source joint_action with low error (Right Avg L2 ≈ 0.0057, Max ≈ 0.0106).

### C. Tooling Ecosystem
*   **Visualizer (`compare_endpose.py`)**: A robust OpenCV-based tool to overlay Source vs. Synth trajectories. Features: Frame counter, White background, Large point size, Legend.
*   **Scripts**: 新增一键式入口 `bbhl_demogen.sh`（面向吹锤子任务，参数更少）。
*   **Documentation**: Detailed findings in `docs/dev_log.md` and `note_demogen.md`.

## 3. Current Pipeline & Workflow

1.  **Source Data**: `/home/liaohaoran/code/RoboTwin/data/beat_block_hammer_loop/loop1-8-all/data/episode0.hdf5`
2.  **Configuration**: `demo_generation/demo_generation/config/beat_block_hammer_loop_1.yaml`（继承 `_base_arx_x5.yaml`）
3.  **Standard Execution Flow**:
    *   **Step 1: Extract**: `bash scripts_sh/demogen.sh ... extract` (Generates frame 0 for masking).
    *   **Step 2: Masking**: Manually place masks in `data/sam_mask/...`.
    *   **Step 3: Generate**: `./bbhl_demogen.sh 100` (默认不渲染视频；第二参数可显式开关渲染)。
4.  **Verification**: 
    *   `python compare_endpose.py` (Visual Check).
    *   `python tools/check_generated_joint_action.py` (Data Check).

## 4. Key Script Map

*   **Core Logic**: `/home/liaohaoran/code/DemoGen/demo_generation/demo_generation/utils/augment/augment_two_stage.py` (Augmentation implementation)
*   **Debugging**: `/home/liaohaoran/code/DemoGen/compare_endpose.py` (Visual Verification)
*   **Utils**: `/home/liaohaoran/code/DemoGen/demo_generation/demo_generation/utils/pcd/pcd_utils.py` (PCD backend)
*   **Checkers**: `/home/liaohaoran/code/DemoGen/demo_generation/tools/check_generated_joint_action.py`
*   **L2 Plots**: `/home/liaohaoran/code/DemoGen/demo_generation/tools/plot_l2_per_episode.py`
*   **One-Click Script**: `/home/liaohaoran/code/DemoGen/bbhl_demogen.sh`

## 4.1 Planned Automation Blueprint (Do NOT auto-infer)
> 当前仅做“规划约定”，不要实现推断逻辑。

### A) Per-task entry script
每个任务一个脚本入口（如 `bbhl_demogen.sh`），脚本内部固定任务名与默认配置。

### B) Script parameters (future)
计划将任务脚本统一为 4 个参数（只声明，不实现）：

1. `n_gen`（合成数量）
2. `render_video`（是否渲染视频）
3. `config_name`（配置文件名，用于选择机械臂型号与 IK 参数组合）
4. `loop_count`（循环次数，用于选择相应的配置文件）

### C) Explicit mapping only
新增任务/机械臂/循环次数时，需要**显式**维护映射关系，禁止自动推断：

- `task_script -> config_name -> loop_count -> config_path`
- `config_path -> source_path`

### D) Debug-friendly prints
建议脚本运行前打印 `config_name` / `loop_count` / `source_path`，用于对齐配置。

## 5. Remaining Tasks & Investigation Items (The "To-Do")

The "Visual", "Endpose", and "IK Basic" layers are cleared. We are entering the **Scale & Integration** phase.

1.  **Scale Testing**:
    *   Run a batch of 100 episodes (`gen test random 100 False`).
    *   Check for IK failures (success rate/singularities) on extreme augmentation ranges across the full batch.
2.  **Training Integration**:
    *   Feed the generated dataset (100 episodes) into the DP3 training pipeline.
    *   Monitor training loss convergence. If valid loss > source loss, revisit IK quality or augmentation range.
3.  **Refinement (Optional)**:
    *   Force `joint_action` output to `float64` to strictly match RoboTwin source, if DP3 DataLoader complains.

4.  **Noise Cleanup (Optional)**:
    *   Remove debug prints in `ik_synth.py` once validation is finalized.

5.  **Per-Episode L2 Visualization (Done)**:
    *   Generated per-episode L2 bar charts for right arm to visually inspect error distribution.
    *   Output directory (example): `.../generated/beat_block_hammer_loop_1_test_10_episodes/l2_plots`.

6.  **Config Hygiene (Done)**:
    *   Introduced `_base_arx_x5.yaml` and `strict_config: true` to reduce per-task clutter and eliminate implicit fallbacks.
    *   Enabled `overwrite_episodes: true` to overwrite existing `*_episodes` output dirs instead of appending.
7.  **Motion-2 Stability (Done)**:
    *   Adjusted single-arm split plane to `x=-0.2` (`arm_split_value: -0.2`) to reduce unintended arm slicing.
    *   Motion-2 linear interpolation now uses true linear translation (decoupled from source trajectory deltas) to avoid mid-segment backtracking.
    *   Scheme A: Right-arm tasks use `arm_split_value: -0.2`; left-arm tasks use `arm_split_value: 0.2` + `arm_split_left_is_less: false` (explicit config, no auto-detect).

---
**Note to Copilot**: This project involves a complex interplay between Cartesian Space (Endpose/PCD) and Joint Space (Action). Always clarify which space we are operating in when debugging. Focus on Section 5.