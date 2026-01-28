# Development Log & Troubleshooting Notes

## 2026-01-28: Endpose Mutation Fix & Visualization Tools

### 1. Issue: Endpose "Teleportation" in Synthetic Data
**Symptom**: 
When generating data using `augment_two_stage` (specifically for the `motion-2` to `skill-2` transition), the synthetic endpose (EE state) would show severe discontinuities (sudden jumps) in the Z-axis, and sometimes miss XY planar movements entirely.

**Root Causes**:
1.  **Z-axis Accumulation Neglect**: 
    In `augment_two_stage.py`, the cumulative translation `trans_sofar` was updated using slice `[:2]`, explicitly discarding Z-axis offsets.
    ```python
    # Old Code
    trans_sofar[:2] += trans_this_frame[:2] 
    ```
    This caused the `state` to track the *source* Z-profile while the physical point cloud might have moved, or simply caused a snap when the full translation vector was applied in the next stage.

2.  **Coordinate Space Mismatch (Joint vs Cartesian)**:
    The configuration `action_source: joint` means `source_demo["action"]` contains joint angles. The original code attempted to calculate Cartesian deltas by mixing these spaces:
    *   *Start Position Error*: `start_pos = state - action` (Subtracting Joint Angles from Cartesian Pos).
    *   *Delta Error*: `trans_this_frame = step_action - source_action` (Subtracting Joint Angles from Cartesian Delta).

**Fixes Applied**:
*   **Enable 3D Accumulation**: Updated to `trans_sofar[:3] += trans_this_frame[:3]`.
*   **Pure Cartesian delta**: Changed delta calculation to derive purely from state differences (`state[t+1] - state[t]`) when available, ignoring the joint-space action for position calculation.
*   **Start Position**: Removed the `state - action` logic for start position determination.

### 2. Tooling: `compare_endpose.py`
A robust debugging script was consolidated to visualize and verify trajectory smoothness.

*   **Rendering**: Switched from `imageio`/`matplotlib` complex backends to `cv2` (OpenCV) for reliable video generation.
*   **Features**:
    *   **White Background**: Easier to see dark points.
    *   **Large Points**: `point_size` parameter to visualize sparse point clouds clearly.
    *   **Overlay Information**: Frame counter and Legend (Source=Blue, Synth=Red).
    *   **Compatibility**: Auto-switch to MJPG/AVI if MP4 codecs are missing.

### 3. Configuration Notes
For smooth interpolation in short transition phases (like `motion-2` in `beat_block_hammer_loop`), it is recommended to:
*   Use `use_linear_interpolation: true` to avoid Z-axis priority logic eating up all available frames.
*   Ensure `parsing_frames` provides enough duration for the physical distance required.
