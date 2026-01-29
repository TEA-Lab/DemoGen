# Copilot Context & Mission Brief: DemoGen + RoboTwin Integration Pipeline

> **Purpose**: AI assistant context for DemoGen-RoboTwin data generation system  
> **Audience**: GitHub Copilot / Claude / GPT-4 (for code understanding & debugging)  
> **Last Updated**: 2026-01-30

This document provides comprehensive context about the DemoGen spatial augmentation pipeline integrated with RoboTwin simulation data collection. Use this to understand the system architecture, resolved issues, and debugging strategies.

---

## 1. System Overview & Mission

### 1.1 Core Pipeline
```
┌──────────────────────────────────────────────────────────────────┐
│ [RoboTwin Collection] → [DemoGen Augmentation] → [Policy Training] │
│         ↓                        ↓                       ↓         │
│  Script-based policy      TAMP-based synthesis      DP3/RDT/Pi0   │
│  endpose + joint_action   IK quality control        Cyclic tasks  │
│      loop_counter         L2 validation (0.9)       CycleManip    │
└──────────────────────────────────────────────────────────────────┘
```

**Goal**: From 1 source demo → 100+ spatially augmented episodes with guaranteed IK quality

### 1.2 Paper Foundations
1. **DemoGen** ([arXiv:2502.16932v1](https://arxiv.org/html/2502.16932v1))
   - Synthetic demonstration generation for spatial generalization
   - TAMP-based action generation (Motion/Skill segments)
   - Point cloud synthesis (to-do/doing/done phases)

2. **RoboTwin 2.0** ([arXiv:2506.18088v2](https://arxiv.org/html/2506.18088v2))
   - Scalable simulation data generator
   - 5-axis domain randomization (not enabled in current practice)
   - Multi-embodiment support (using ARX-X5 only)

3. **CycleManip** ([arXiv:2512.01022v1](https://arxiv.org/html/2512.01022v1))
   - Cyclic task manipulation via historical modeling
   - Cost-aware sampling (dense proprioception, sparse point cloud)
   - Multi-task learning (manipulation + cycle-stage prediction)

### 1.3 Success Criteria
✅ **Pipeline Integrity**: 100+ episodes generated without crash  
✅ **Format Consistency**: HDF5 structure matches RoboTwin (no `/action`, has `/joint_action/vector`)  
✅ **IK Quality**: 100% episodes pass L2 ≤ 0.9 rad (avg 0.214±0.069)  
✅ **Spatial Consistency**: Point cloud transformations align with endpose augmentation  
✅ **Training Ready**: Direct DP3/RDT loading without preprocessing

---

## 2. Data Flow & Key Concepts

### 2.1 RoboTwin Collection (Upstream)
**Data Structure** (episode0.hdf5 example):
```
/endpose (T, 14)                    # Left+Right arm (xyz+rpy+gripper), world frame
/joint_action/vector (T, 14)        # Left+Right arm joint targets (6+1+6+1)
  ├─ left_arm (T, 6)                # Joint drive targets (from robot.get_*_arm_jointState)
  ├─ left_gripper (T,)
  ├─ right_arm (T, 6)
  └─ right_gripper (T,)
/pointcloud (T, N, 3)                # Scene point cloud
/observation/<camera>/{rgb,depth}    # Multi-camera observations
/loop_counter (T,)                   # Current completed cycle count (CycleManip)
/loop_times                          # Target cycle count (dataset-level)
/object_pos/<obj_name> (T, 7)        # Object pose (xyz+quat)
```

**Key Characteristics**:
- **endpose**: Observation (robot state feedback from `robot.get_*_endpose()`)
- **joint_action**: Execution record (drive_target from `robot.get_*_arm_jointState()`)
- **Planning**: pose→joint in `planner.plan_path` (Mplib/Curobo motion planner)
- **Loop support**: `loop_counter` field for cyclic task training

### 2.2 DemoGen Augmentation (Core)
**TAMP-based Action Generation** (DemoGen Sec IV-C):
- **Motion Segments**: Free-space movement, regenerated via motion planning (IK + interpolation)
  - Formula: `joint = IK(endpose_target)` + linear interpolation
- **Skill Segments**: Contact manipulation, rigid body transformation
  - Formula: `A_EE_hat = A_EE * (T_O_k)^-1 * T_O_k'` (follow object transformation)
- **Hand Commands**: Spatial invariant (gripper state unchanged)

**Point Cloud Synthesis** (DemoGen Sec IV-D):
- **Segment-and-Transform Strategy**:
  - **to-do phase**: Object stationary, transform by `(T_O_k)^-1 * T_O_k'`
  - **doing phase**: Object+EE merged, transform by `(A_EE_t)^-1 * A_EE_hat_t`
  - **done phase**: Maintain final state
- **Processing Pipeline**:
  - Single-view RGBD (Intel RealSense L515/D435)
  - Grounded SAM segmentation on frame 0
  - DBSCAN denoising + FPS downsampling (512/1024 points)
  - Workspace cropping (`crop_box` parameter)

**IK Backend (RoboTwin Extension)**:
- **Purpose**: Synthesize `/joint_action/vector` from augmented `endpose`
- **Backend**: `mink` library (lightweight IK, no collision checking)
- **Quality Control**: L2 validation + resampling (see Section 3.1)
- **Key Config**:
  ```yaml
  synth_joint_action_from_endpose: true
  joint_action_synth_backend: ik
  ik_l2_threshold: 0.9  # Right arm 6-joint avg L2 (rad)
  ```

### 2.3 Output Format (Strict Alignment)
**Generated HDF5 Structure**:
- ✅ **Preserved**: `/endpose`, `/joint_action/vector`, `/pointcloud`, `/observation/*`
- ❌ **Removed**: Top-level `/action`, `demogen_*` attributes
- 🔒 **Dtype Match**: `endpose`/`joint_action`/`pointcloud` cast to source dtype (if exists)
- 📋 **Config**: `strict_output_match_source: true` (default enabled)

**Training Semantics**:
- **State**: `endpose` (14-dim, Left+Right arm pose)
- **Action**: `joint_action/vector` (14-dim, IK-synthesized joint targets)
- **Observation**: `pointcloud` (N×3) + optional camera images
- **Cyclic info**: `loop_counter` (for CycleManip framework)

---

## 3. Critical Issues & Resolutions

### 3.0 Endpose-Only Pipeline (2026-01-30)

**Change**: 全链路统一为 `end_pose` 语义，去掉 `state/action` 混用。

**Impact**:
- 输出 HDF5 仅保留 `/endpose` 与 `/joint_action/vector`（由 IK 合成）
- 不再写顶层 `/action`，避免语义歧义
- 可视化与数据校验统一基于 `end_pose`

### 3.1 Training Failure: Right Arm Folding/Jittering (RESOLVED)

**Background**: During policy training, observed right arm abnormal folding when approaching target block, indicating discontinuous IK solution branches.

**Problem Discovery Process**:
1. **Training Observation**: RL policy in sim showed right arm folding behavior
2. **Data Analysis**: Found 10-20% episodes had high L2 error (>1.0 rad)
3. **Frame-level Debug**: Located Frame 57 (end of skill-2) with joint2 jump ~4 rad
4. **Root Cause**: Excessive endpose deviation → IK solver fell into alternate solution space

**Root Cause Analysis**:
- **Space Augmentation Range Too Large**: Original `target` range `[[-0.1,-0.2],[0.1,0.15]]`
  - Caused endpose deviation up to 0.16m at Frame 57
  - Exceeded IK reliable range
- **IK Multi-Solution Problem**: 
  - Large deviation triggered solver to jump into alternate branch
  - joint2: ~0 rad (source) → ~3.6-4.0 rad (generated)
  - Total deviation: 5.4~5.8 rad (310~332°), physically impossible
- **Critical Frame**: Frame 57 (post skill-2, near end)

**Paper vs Practice Gap**:
- **DemoGen Paper**: Assumes operational space control (direct EE pose commands)
- **RoboTwin Practice**: Uses joint space control (requires IK synthesis)
- **Uncovered in Paper**: IK quality control is practice-critical but not discussed

**Solution (3-Step)**:
1. **Narrow Augmentation Range**: 
   - `target` range reduced to `[[-0.05,-0.05],[0.05,0.05]]` (66% reduction)
   - Keeps endpose within IK reliable range
   
2. **Complete Resampling Mechanism** (augment_two_stage.py lines 420-480):
   ```python
   # Flow: Generate → Save → Validate L2 → If fail: Delete + Reset seed + Retry
   while True:
       episode = _build_episode(...)  # Generate
       save_episode_to_hdf5(...)      # Save
       l2_result = validate_episode_l2(...)  # Validate
       if l2_result['pass']:
           break  # Success
       else:
           os.remove(...)  # Delete bad episode
           ctx._reset_episode_seed()  # Reset random seed
   ```
   - **Key Components**:
     - `validate_episode_l2()` in `hdf5_io.py`: Computes L2 error from saved HDF5
     - In-loop regeneration: Uses `_build_episode()` with new seed
     - No seed pool: `_reset_episode_seed()` for each retry
     - No max_retries: Continuous retry until quality threshold met
   
3. **L2 Quality Control**:
   - Threshold: `ik_l2_threshold: 0.9` (right arm 6-joint average L2, rad)
   - Validation: Per-frame L2 norm between source and generated joint angles
   - Statistics tracking: Generates `resample_stat.json` with retry counts

**Results**:
- **Average L2**: 0.83 → 0.55 → **0.21 rad** (74% improvement)
- **High-L2 ratio**: 20% → 10% → **0%** (100% quality guarantee)
- **Resampling overhead**: ~10% episodes need 1 retry on average
- **20-episode test**: 100% pass rate, avg L2=0.214±0.069, max L2=0.384

**Debug Tools**:
1. **Visualize dataset**: `python3 scripts/visualize/auto_visualize_dataset.py --dataset_dir <path>`
2. **Check L2 distribution**: Modify `hdf5_io.py` validation script
3. **Reproduce issue**: Increase `trans_range` to `[[-0.1,-0.2],[0.1,0.15]]`
4. **Monitor resampling**: Check terminal output for retry messages

### 3.2 IK Chain Alignment Fix (RESOLVED)

**Issue**: IK chain tip defaulted to `camera_joint`, but `endpose` semantics correspond to `link6` (wrist), causing systematic joint error.

**Fix**: 
- Added forced truncation of IK chain to `ik_end_link_name`
- Robust name mapping: `link6 → joint6`
- Config verification: `ik_end_link_name: link6` in all task configs

**Result**: Write-stage IK aligns to source with low error
- Right Avg L2 ≈ 0.0057 rad
- Right Max L2 ≈ 0.0106 rad

### 3.3 Endpose Mutation Bug (RESOLVED)

**Issue**: Severe "teleportation" during `motion-2 → skill-2` transitions

**Root Causes**:
1. **Z-Axis Loss**: `augment_two_stage.py` only accumulated X/Y offsets (`trans_sofar[:2]`)
   - **Fix**: Changed to `[:3]` to include Z-axis
2. **Physical Nonsense**: Subtracting action (Joint Angles) from state (Cartesian Pose)
   - **Fix**: Refactored to state-based deltas (`state[t+1] - state[t]`)

**Outcome**: Endpose trajectories now geometrically consistent with point cloud augmentation

### 3.4 Mask/Camera Mismatch (RESOLVED)

**Issue**: Empty point cloud due to mask projection mismatch

**Solution**: 
- Visual verification via `debug_masks` directory
- Correct camera intrinsics in config (`camera_param_dict`)
- Verify mask overlay on RGB frame

---

## 4. Key Configuration Parameters

### 4.1 IK Parameters (Critical)
**URDF & Chain Definition** (`_base_arx_x5.yaml`):
```yaml
ik_urdf_path: "RoboTwin/assets/embodiments/ARX-X5/urdf/arx5_with_gripper.urdf"
ik_end_link_name: "link6"  # ⚠️ NOT camera_joint
ik_base_elements: ["base_link"]
ik_revolute_joint_names: ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6"]
ik_arm_dof: 6
```

**Coordinate Transform** (Must align with RoboTwin):
```yaml
# Global transformation matrix (world → base_link)
ik_global_trans_matrix_left: [[1,0,0,0.23], [0,1,0,0], [0,0,1,0.1456], [0,0,0,1]]
ik_global_trans_matrix_right: [[1,0,0,-0.23], [0,1,0,0], [0,0,1,0.1456], [0,0,0,1]]

# Delta correction matrix (post-global transform)
ik_delta_matrix_left: [[1,0,0,0.018], [0,1,0,0], [0,0,1,0], [0,0,0,1]]
ik_delta_matrix_right: [[1,0,0,-0.018], [0,1,0,0], [0,0,1,0], [0,0,0,1]]

# Gripper offset
ik_gripper_bias_left: 0.169
ik_gripper_bias_right: 0.169
ik_gripper_offset: 0.162  # Additional link6 → gripper tip
ik_is_endpose: true  # Endpose semantics (xyz+rpy+gripper)
```

**IK Solver Options**:
```yaml
ik_use_orientation: true   # Use full 6-DOF (pose+orientation)
ik_unwrap: false           # Don't unwrap joint angles to [-π, π]
ik_clip_to_limits: false   # Don't clip to URDF joint limits
```

### 4.2 Augmentation Range (Tuned)
**Spatial Augmentation** (`beat_block_hammer_loop_1.yaml`):
```yaml
trans_range:
  target: [[-0.05, -0.05], [0.05, 0.05]]  # ±5cm (narrowed from ±10cm)
  object: [[-0.05, -0.05], [0.05, 0.05]]  # ±5cm
```

**Rationale**:
- Original ±10-20cm caused IK multi-solution problem
- Narrowed to ±5cm keeps within IK reliable range
- Matches DemoGen paper finding: effective range ≈ demo configuration union

**Motion-2 Stability** (Single-arm tasks):
```yaml
arm_split_value: -0.2  # Right-arm tasks (x < -0.2 → left active)
arm_split_left_is_less: true  # For right-arm tasks

# Left-arm tasks would use:
# arm_split_value: 0.2
# arm_split_left_is_less: false
```

### 4.3 Output Control
```yaml
strict_output_match_source: true   # Match source HDF5 structure
overwrite_episodes: true           # Overwrite existing output dir
strict_config: true                # No implicit fallbacks
```

---

## 5. Workflow & Tools

### 5.1 Standard Execution Flow
**Prerequisites**:
- Conda env: `demogen`
- Source data: `/home/liaohaoran/code/RoboTwin/data/<task>/<config>/data/episode*.hdf5`

**Step-by-Step**:
```bash
# 1. Extract frame 0 for masking
cd /home/liaohaoran/code/DemoGen
bash scripts_sh/demogen.sh beat_block_hammer_loop_1 beat_block_hammer_loop loop1-8-all 0 extract

# 2. Place masks manually (follow MASK_TODO.txt)
# - data/sam_mask/<source_name>/0/<mask_object>.jpg
# - data/sam_mask/<source_name>/0/<mask_target>.jpg

# 3. Generate episodes
# Option A: 使用通用脚本 demogen.sh
cd /home/liaohaoran/code/DemoGen
bash scripts_sh/demogen.sh beat_block_hammer_loop_1 beat_block_hammer_loop loop1-8-all 0 gen test random 100 False

# Option B: 使用 BBHL 一键脚本（假设 mask 已就绪）
cd /home/liaohaoran/code/DemoGen
./scripts_sh/bbhl_demogen.sh 100 false  # 100 条，不渲染
./scripts_sh/bbhl_demogen.sh 100 true   # 100 条，渲染可视化（MP4+GIF+PNG）

# 4. Verify quality
cd /home/liaohaoran/code/DemoGen
python scripts/validate/check_generated_joint_action.py \
  --episodes_dir data/datasets/generated/*_100_episodes \
  --max 5
```

### 5.2 Key Scripts
**Core Logic**:
- `demo-generation/utils/augment/augment_two_stage.py`: Augmentation implementation
- `demo-generation/utils/pcd/pcd_utils.py`: Point cloud backend
- `demo-generation/utils/io/hdf5_io.py`: HDF5 I/O + L2 validation

**Debugging Tools**:
- `scripts/visualize/compare_endpose.py`: Visual trajectory comparison (OpenCV-based)
- `scripts/validate/check_generated_joint_action.py`: Data structure + activity check
- `scripts/visualize/plot_l2_per_episode.py`: Per-episode L2 bar charts
- `scripts/visualize/auto_visualize_dataset.py`: Generate MP4 (pointcloud) + GIF (endpose) + PNG (joint)

**Entry Scripts**:
- `scripts_sh/demogen.sh`: Universal entry (extract/wait_mask/gen/all)
  - Full control over all parameters
  - Usage: `bash demogen.sh <task> <src_task> <src_config> <ep_idx> gen test random 100 False`
- `scripts_sh/bbhl_demogen.sh`: One-click for beat_block_hammer_loop (simplified params)
  - Hardcoded task name and config
  - Assumes masks are ready (no extract/wait_mask)
  - Usage: `./scripts_sh/bbhl_demogen.sh 100 false` (no render) or `./scripts_sh/bbhl_demogen.sh 100 true` (render)
  - Calls `scripts_sh/gen_demo.sh` internally: `bash scripts_sh/gen_demo.sh beat_block_hammer_loop_1 train random 100 False/True`

**Visualization Helpers**:
- `real_world/pcd_visualizer/`: Point cloud visualization utilities (Flask/Plotly/Open3D)

### 5.3 Verification Checklist
✅ **Structure Check**: `/joint_action/vector` exists, no top-level `/action`  
✅ **Activity Check**: `vec_per_dim_std_gt_1e-6 > 0` (IK is active)  
✅ **L2 Check**: All episodes pass `avg_L2 ≤ 0.9` rad  
✅ **Visual Check**: Point cloud movements align with endpose trajectory  
✅ **Dtype Check**: `endpose`/`joint_action` match source dtype

---

## 6. Planned Automation (Blueprint Only)

> ⚠️ **Do NOT auto-implement**: This section is design documentation only

### 6.1 Per-Task Entry Scripts
Each task has a dedicated script (e.g., `scripts_sh/bbhl_demogen.sh`), hardcoded with:
- Task name (`beat_block_hammer_loop_1`)
- Default config path
- Source data path

### 6.2 Script Parameters (Future Design)
```bash
task_script.sh <n_gen> <render_video> <config_name> <loop_count>
```
- `n_gen`: Number of episodes to generate
- `render_video`: Enable/disable MP4 rendering
- `config_name`: Robot model + IK params combo
- `loop_count`: Loop count for config selection

### 6.3 Explicit Mapping Only
**No auto-inference allowed**. Maintain explicit mappings:
```
task_script → config_name → loop_count → config_path
config_path → source_path
```

### 6.4 Debug-Friendly Prints
Scripts should print before execution:
- `config_name` / `loop_count` / `source_path`
- Alignment verification (avoid silent mismatch)

---

## 7. Known Limitations & Future Work

### 7.1 Current Limitations
❌ **Rotation Augmentation**: Only translation (±5cm), no SE(3) rotation  
❌ **Domain Randomization**: RoboTwin 5-axis DR not enabled (clean environment)  
❌ **Multi-Embodiment**: Only ARX-X5, no Franka/UR5/Aloha support  
❌ **MLLM Pipeline**: Script-based collection, no MLLM code generation

### 7.2 Future Enhancements
🔄 **Enable Domain Randomization**: Activate RoboTwin 5-axis DR for robustness  
🔄 **Rotation Augmentation**: Extend to full SE(3) spatial augmentation  
🔄 **CycleManip Integration**: Add historical perception + multi-task learning  
🔄 **Collision-Aware Planning**: Replace lightweight IK with full motion planner  
🔄 **Joint Limit Alignment**: Update URDF limits to match real hardware

---

## 8. Paper vs Practice Summary

| Aspect | DemoGen Paper | RoboTwin Practice | Gap/Risk |
|--------|---------------|-------------------|----------|
| **Action Space** | EE-space (operational) | Joint-space (control) | **IK synthesis required** |
| **IK Quality** | Not discussed | Critical (L2 validation) | **Practice-critical gap** |
| **Augmentation** | SE(3) full (translation+rotation) | Translation-only (±5cm) | Rotation not implemented |
| **Data Source** | Human teleoperation | Script-based sim | Lower diversity |
| **Domain Randomization** | Not covered | Available but disabled | Not in current use |
| **Loop Support** | Not covered | Built-in (`loop_counter`) | CycleManip extension |

**Key Insight**: The IK quality control system is the **most critical practice extension** not covered in the DemoGen paper. Without L2 validation + resampling, training would fail due to discontinuous IK solutions.

---

## 9. Quick Reference

### 9.1 File Paths
```
/home/liaohaoran/code/
├── RoboTwin/                              # Data collection (upstream)
│   └── data/<task>/<config>/data/episode*.hdf5
├── DemoGen/
│   ├── scripts_sh/bbhl_demogen.sh         # One-click entry (automation)
│   ├── scripts_sh/demogen.sh              # Universal entry
│   ├── scripts/
│   │   ├── core/gen_demo.py               # Core Python entry
│   │   ├── visualize/compare_endpose.py   # Visual debugger
│   │   ├── visualize/auto_visualize_dataset.py
│   │   ├── validate/check_generated_joint_action.py
│   │   └── tools/demogen_cfg_info.py
│   ├── demo-generation/
│   │   ├── config/
│   │   │   ├── _base_arx_x5.yaml          # Base IK config
│   │   │   └── beat_block_hammer_loop_1.yaml
│   │   └── utils/
│   │       ├── augment/augment_two_stage.py  # Core logic
│   │       ├── io/hdf5_io.py                 # L2 validation
│   │       └── pcd/pcd_utils.py              # Point cloud
│   └── real_world/pcd_visualizer/            # Point cloud visualizer
```

### 9.2 Common Commands
```bash
# Generate 100 episodes - Option A: demogen.sh (通用脚本)
cd /home/liaohaoran/code/DemoGen
bash scripts_sh/demogen.sh beat_block_hammer_loop_1 beat_block_hammer_loop loop1-8-all 0 gen test random 100 False

# Generate 100 episodes - Option B: scripts_sh/bbhl_demogen.sh (BBHL 一键脚本)
cd /home/liaohaoran/code/DemoGen
./scripts_sh/bbhl_demogen.sh 100 false  # 不渲染
./scripts_sh/bbhl_demogen.sh 100 true   # 渲染可视化（MP4+GIF+PNG）

# Verify first 5 episodes
cd /home/liaohaoran/code/DemoGen
python scripts/validate/check_generated_joint_action.py \
  --episodes_dir data/datasets/generated/*_100_episodes --max 5

# Visualize 10 random episodes
python scripts/visualize/auto_visualize_dataset.py \
  --dataset_dir data/datasets/generated/*_100_episodes \
  --num_episodes 10 --mode random

# Check L2 distribution (20 episodes)
cd /home/liaohaoran/code/DemoGen && python << 'EOF'
import h5py, numpy as np
base_dir = "../data/datasets/generated/beat_block_hammer_loop_1_train_20_episodes"
source_h5 = "/home/liaohaoran/code/RoboTwin/data/beat_block_hammer_loop/loop1-8-all/data/episode0.hdf5"
with h5py.File(source_h5, 'r') as f:
    src_joint = f['joint_action/vector'][:]
all_l2 = []
for i in range(20):
    with h5py.File(f"{base_dir}/episode{i}.hdf5", 'r') as f:
        gen_joint = f['joint_action/vector'][:]
    l2 = np.linalg.norm(src_joint[:, 7:13] - gen_joint[:, 7:13], axis=1).mean()
    all_l2.append(l2)
    print(f"Episode {i:2d}: avg_L2={l2:.4f}")
print(f"\nOverall: {np.mean(all_l2):.4f} ± {np.std(all_l2):.4f}")
EOF
```

### 9.3 Config Quick Reference
**Must-check IK params**:
- `ik_urdf_path`, `ik_end_link_name` (link6)
- `ik_global_trans_matrix_*`, `ik_delta_matrix_*`
- `ik_gripper_bias_*`, `ik_gripper_offset`
- `ik_l2_threshold` (0.9 rad)

**Must-check augmentation**:
- `trans_range.target` (±5cm for stable IK)
- `arm_split_value` (-0.2 for right-arm tasks)

**Must-check output**:
- `strict_output_match_source: true`
- `synth_joint_action_from_endpose: true`
- `joint_action_synth_backend: ik`

---

## 10. Debugging Strategy

### 10.1 Issue: High L2 Error (>1.0 rad)
**Symptoms**: Training shows unstable joint movements, folding behavior

**Debug Steps**:
1. Check augmentation range: `trans_range` in task config
2. Verify IK params: Compare with RoboTwin `config.yml`
3. Visualize trajectory: `scripts/visualize/compare_endpose.py` or `scripts/visualize/auto_visualize_dataset.py`
4. Check L2 distribution: Run batch L2 check script (see 9.2)
5. Test with narrower range: Reduce `trans_range` by 50%

**Expected Fix**: Narrow augmentation range, verify IK chain alignment

### 10.2 Issue: Empty Point Cloud
**Symptoms**: Generated `pointcloud` has all zeros or very few points

**Debug Steps**:
1. Check mask files: `data/sam_mask/<source_name>/<mask_idx>/*.jpg`
2. Verify camera params: `camera_param_dict` in config
3. Check debug output: `debug_masks/` directory for overlay visualization
4. Test mask projection: Load mask + depth, manually project to 3D

**Expected Fix**: Correct camera intrinsics, regenerate masks

### 10.3 Issue: Joint Action Not Changing
**Symptoms**: `vec_per_dim_std_gt_1e-6 == 0` in check script

**Debug Steps**:
1. Verify IK backend: `joint_action_synth_backend: ik` in config
2. Check IK activation: Look for IK solver logs in terminal
3. Test IK directly: Run `ik_synth.py` with sample endpose
4. Verify endpose variation: Check if `endpose` is actually augmented

**Expected Fix**: Enable IK backend, verify config loading

### 10.4 Issue: Training Loss Not Converging
**Symptoms**: Validation loss higher than source-data-only training

**Debug Steps**:
1. Verify data loading: Check DP3 dataloader reads correct keys
2. Compare distributions: Source vs generated `joint_action` statistics
3. Check temporal consistency: Plot joint trajectories over time
4. Test with source data: Confirm training works with original RoboTwin data

**Expected Fix**: Adjust augmentation range, improve IK quality threshold

---

**Note to AI Assistant**: This system involves complex interaction between Cartesian space (endpose/pointcloud) and joint space (action). The IK multi-solution problem has been resolved via augmentation range control and complete resampling. Always validate L2 metrics when debugging joint action quality. The training failure analysis (Section 3.1) is the most critical reference for understanding the system's pain points.
