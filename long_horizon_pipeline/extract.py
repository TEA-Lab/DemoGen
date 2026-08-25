"""Phase 1: boundaries, point cloud/state/action, active-arm, rotation-pivot, and mask capture.
"""
import argparse
import json
import os
import sys
from typing import Optional

import h5py
import imageio
import numpy as np
from numba import njit
from scipy.spatial.transform import Rotation as R
from scipy.spatial import cKDTree

import robocasa.environments.kitchen.composite.bimanual.wash_and_return_plates  # noqa: F401
from robosuite.environments.base import MujocoEnv
from robosuite.utils.camera_utils import (
    get_camera_extrinsic_matrix,
    get_camera_intrinsic_matrix,
    get_camera_transform_matrix,
    get_real_depth_map,
    project_points_from_world_to_camera,
)

sys.path.insert(0, os.path.dirname(__file__))
from task_config import (  # noqa: E402
    Subtask, TaskConfig, build_robosuite_env, dilate,
    find_gripper_transition_frame, load_task_config, mask_by_body,
    mask_by_prefix, subtask_base_name,
)
from demo_generation.sim_utils import extract_rotation_pivot, measure_active_arm  # noqa: E402


# --------------------------------------------------------------------------
# Step 1: boundaries
# --------------------------------------------------------------------------

def extract_boundaries(cfg: TaskConfig, demo_group: h5py.Group) -> dict:
    """Split the episode into per-subtask frame ranges via subtask_term_signals, write subtask_frames.json."""
    T = demo_group["actions"].shape[0]
    signals = demo_group["datagen_info/subtask_term_signals"]

    boundaries = {}
    start = 0
    for sub in cfg.subtasks:
        name = sub.term_signal
        if name is None:
            end = T
        else:
            arr = np.array(signals[name])
            assert arr.any(), f"signal {name} never fires"
            end = int(np.argmax(arr))
        boundaries[sub.id] = {"signal": name, "start": start, "end": end}
        start = end

    ends = [boundary["end"] for boundary in boundaries.values()]
    assert ends == sorted(ends), "boundaries not monotonic"
    last_id = cfg.subtasks[-1].id
    assert boundaries[last_id]["end"] == T, "last boundary must equal episode length"
    for i in range(1, len(cfg.subtasks)):
        cur, prev = cfg.subtasks[i].id, cfg.subtasks[i - 1].id
        assert boundaries[cur]["start"] == boundaries[prev]["end"], f"gap/overlap at subtask {cur}"

    out_path = os.path.join(cfg.repo_root, "data", cfg.source_prefix, "subtask_frames.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as fp:
        json.dump({"source": cfg.demo_path, "T": T, "subtasks": boundaries}, fp, indent=2)

    print(f"[boundaries] T={T}")
    for sid, boundary in boundaries.items():
        print(f"  subtask {sid:>3}  [{boundary['start']:5d}, {boundary['end']:5d})  "
              f"len={boundary['end']-boundary['start']:5d}  signal={boundary['signal']}")
    print(f"[boundaries] wrote {out_path}")
    return boundaries


# --------------------------------------------------------------------------
# Step 2: point cloud + state/action, and step 3: active-arm (shares env #1)
# --------------------------------------------------------------------------

def axis_angle(quat_xyzw: np.ndarray) -> np.ndarray:
    """xyzw quaternion -> axis-angle rotation vector."""
    return R.from_quat(quat_xyzw).as_rotvec()


def get_state_vec(env: MujocoEnv) -> tuple[np.ndarray, dict]:
    """Current 14-dim dual-arm state (pos+axis-angle+gripper per arm) from the env's observations."""
    obs = env._get_observations(force_update=True)
    right_pos = np.array(obs["robot0_right_eef_pos"])
    right_aa = axis_angle(np.array(obs["robot0_right_eef_quat"]))
    right_grip = np.array([np.mean(obs["robot0_right_gripper_qpos"])])
    left_pos = np.array(obs["robot0_left_eef_pos"])
    left_aa = axis_angle(np.array(obs["robot0_left_eef_quat"]))
    left_grip = np.array([np.mean(obs["robot0_left_gripper_qpos"])])
    return np.concatenate([right_pos, right_aa, right_grip, left_pos, left_aa, left_grip]), obs


@njit(cache=True)
def _fps_indices(xyz: np.ndarray, n: int) -> np.ndarray:
    """Farthest-point-sampling core, JIT-compiled -- squared distances (sqrt is monotonic, same argmax/min)."""
    M = xyz.shape[0]
    idx = np.zeros(n, dtype=np.int64)
    dist_sq = np.full(M, np.inf)
    idx[0] = 0
    for i in range(1, n):
        base = xyz[idx[i - 1]]
        best_d, best_j = -1.0, 0
        for j in range(M):
            dx, dy, dz = xyz[j, 0] - base[0], xyz[j, 1] - base[1], xyz[j, 2] - base[2]
            d = dx * dx + dy * dy + dz * dz
            if d < dist_sq[j]:
                dist_sq[j] = d
            if dist_sq[j] > best_d:
                best_d, best_j = dist_sq[j], j
        idx[i] = best_j
    return idx


def fps_downsample(points: np.ndarray, n: int) -> np.ndarray:
    """Farthest point sampling -- see _fps_indices for the compiled core."""
    if points.shape[0] <= n:
        pad = np.zeros((n - points.shape[0], points.shape[1]), dtype=points.dtype)
        return np.concatenate([points, pad], axis=0) if points.shape[0] > 0 else pad
    idx = _fps_indices(np.ascontiguousarray(points[:, :3], dtype=np.float64), n)
    return points[idx]


def density_filter(points: np.ndarray, radius: float = 0.02, min_neighbors: int = 3) -> np.ndarray:
    """DBSCAN-style outlier removal, scipy cKDTree (no sklearn dep)."""
    if points.shape[0] == 0:
        return points
    tree = cKDTree(points[:, :3])
    counts = tree.query_ball_point(points[:, :3], r=radius, return_length=True)
    return points[counts >= min_neighbors]


def measure_active_arms(cfg: TaskConfig, env: MujocoEnv, states: np.ndarray, boundaries: dict):
    """Determine each subtask's active arm (config override or measured), write active_arms.json."""
    active_arms = {}
    for sub in cfg.subtasks:
        if sub.active_arm != "auto":
            active_arms[sub.id] = {"active_arm": sub.active_arm, "source": "config"}
            print(f"[active_arm] subtask {sub.id:>3}  active={sub.active_arm}  (from config, not measured)")
            continue
        boundary = boundaries[sub.id]
        active = measure_active_arm(env, states, boundary["start"], boundary["end"])
        active_arms[sub.id] = {"active_arm": active, "source": "measured"}
        print(f"[active_arm] subtask {sub.id:>3}  -> active={active}  (measured)")
    arms_out = os.path.join(cfg.repo_root, "data", cfg.source_prefix, "active_arms.json")
    os.makedirs(os.path.dirname(arms_out), exist_ok=True)
    json.dump(active_arms, open(arms_out, "w"), indent=2)
    print(f"[active_arm] wrote {arms_out}")


def extract_rotation_pivots(cfg: TaskConfig, env: MujocoEnv, states: np.ndarray, boundaries: dict):
    """World pivot/axis for every joint used by a rotate_single/rotate_dual subtask, write rotation_pivots.json."""
    pivots = {}
    for sub in cfg.subtasks:
        if sub.kind not in ("rotate_single", "rotate_dual"):
            continue
        boundary = boundaries[sub.id]
        env.sim.set_state_from_flattened(states[boundary["start"]])
        env.sim.forward()
        for part in sub.parts:
            if part.joint in pivots:
                continue
            pivots[part.joint] = extract_rotation_pivot(env, part.joint)
            print(f"[rotation_pivot] {part.joint}: pivot={pivots[part.joint]['world_pivot']}, axis={pivots[part.joint]['world_axis']}")
    out_path = os.path.join(cfg.repo_root, "data", cfg.source_prefix, "rotation_pivots.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as fp:
        json.dump(pivots, fp, indent=2)
    print(f"[rotation_pivot] wrote {out_path}")


def extract_pointcloud(cfg: TaskConfig, env: MujocoEnv, states: np.ndarray):
    """Replay every frame, back-project birdview depth to a world-frame point cloud, write the source npz."""
    camera_name = cfg.cameras["birdview"]
    pc_cfg = cfg.point_cloud
    CAM_H, CAM_W, N_POINTS = pc_cfg["height"], pc_cfg["width"], pc_cfg["n_points"]
    CROP_MIN = np.array(cfg.workspace_crop["min"])
    CROP_MAX = np.array(cfg.workspace_crop["max"])
    out_npz = os.path.join(cfg.repo_root, "data", "datasets", "source", f"{cfg.source_prefix}.npz")

    T = states.shape[0]
    limit = int(os.environ.get("PHASE1_LIMIT", "0"))
    if limit:
        T = limit

    env.sim.set_state_from_flattened(states[0])
    env.sim.forward()
    # Manual back-projection, inverse of project_points_from_world_to_camera's
    # forward math: homog=[fx*Xc+cx*Zc, fy*Yc+cy*Zc, Zc,1], pixel=homog[:2]/Zc.
    # Inverse given pixel(row,col), depth d=Zc: Xc=d*(col-cx)/fx,
    # Yc=d*(row-cy)/fy, Zc=d, world = R_extrinsic @ [Xc,Yc,Zc,1].
    K = get_camera_intrinsic_matrix(env.sim, camera_name, CAM_H, CAM_W)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    R_ext = get_camera_extrinsic_matrix(env.sim, camera_name)

    rows, cols = np.meshgrid(np.arange(CAM_H), np.arange(CAM_W), indexing="ij")
    rows = rows.astype(np.float64)
    cols = cols.astype(np.float64)

    def pixels_depth_to_world(depth_hw: np.ndarray) -> np.ndarray:
        """Back-project a depth image (H,W,1) to world-frame xyz (H,W,3) via the fixed camera intrinsics/extrinsics above."""
        d = depth_hw[..., 0]
        Xc = d * (cols - cx) / fx
        Yc = d * (rows - cy) / fy
        Zc = d
        cam_pts = np.stack([Xc, Yc, Zc, np.ones_like(d)], axis=-1)
        world_pts = cam_pts @ R_ext.T
        return world_pts[..., :3]

    # self-check: round-trip the workspace midpoint (projection -> depth
    # lookup -> back-projection) before trusting this for the whole episode.
    world_to_pixel = get_camera_transform_matrix(env.sim, camera_name, CAM_H, CAM_W)
    probe_world = (CROP_MIN + CROP_MAX) / 2
    check_pixel = project_points_from_world_to_camera(probe_world, world_to_pixel, CAM_H, CAM_W)
    check_row, check_col = int(check_pixel[0]), int(check_pixel[1])
    check_obs = env._get_observations(force_update=True)
    check_depth = get_real_depth_map(env.sim, check_obs[f"{camera_name}_depth"])
    if 0 <= check_row < CAM_H and 0 <= check_col < CAM_W:
        check_world = pixels_depth_to_world(check_depth)[check_row, check_col]
        print(f"[extract] self-check: workspace midpoint {probe_world}, pixel=({check_row},{check_col}), "
              f"back-projected={check_world}")
    else:
        print(f"[extract] self-check: workspace midpoint projects outside frame ({check_row},{check_col}) -- "
              f"camera/crop mismatch, verify before trusting extraction")

    states_out = np.zeros((T, 14), dtype=np.float32)
    actions_out = np.zeros((T, 14), dtype=np.float32)
    pc_out = np.zeros((T, N_POINTS, 6), dtype=np.float32)

    for t in range(T):
        env.sim.set_state_from_flattened(states[t])
        env.sim.forward()
        state_vec, obs = get_state_vec(env)
        states_out[t] = state_vec

        depth_raw = obs[f"{camera_name}_depth"]
        depth = get_real_depth_map(env.sim, depth_raw)
        image = obs[f"{camera_name}_image"]

        world_pts = pixels_depth_to_world(depth)
        pts_flat = world_pts.reshape(-1, 3)
        rgb_flat = image.reshape(-1, 3).astype(np.float32)
        pc = np.concatenate([pts_flat, rgb_flat], axis=1)

        in_crop = np.all((pc[:, :3] >= CROP_MIN) & (pc[:, :3] <= CROP_MAX), axis=1)
        pc = pc[in_crop]
        pc = density_filter(pc)
        pc = fps_downsample(pc, N_POINTS)
        pc_out[t] = pc

        if t % 500 == 0:
            print(f"[extract] frame {t}/{T}  pc_nonzero={int((pc[:, :3] != 0).any(axis=1).sum())}")

    for t in range(T):
        next_state = states_out[min(t + 1, T - 1)]
        delta = next_state - states_out[t]
        delta[6] = states_out[t][6]   # gripper dims absolute, not delta
        delta[13] = states_out[t][13]
        actions_out[t] = delta

    assert not np.isnan(pc_out).any(), "NaN in point cloud"
    assert not np.isnan(states_out).any(), "NaN in state"

    os.makedirs(os.path.dirname(out_npz), exist_ok=True)
    np.savez(out_npz, state=states_out, action=actions_out, point_cloud=pc_out, T=T)
    print(f"[extract] wrote {out_npz}  T={T}")


# --------------------------------------------------------------------------
# Step 4: mask capture (own env, different resolution + cameras)
# --------------------------------------------------------------------------

def resolve_mask_frame(sub: Subtask, boundaries: dict, gripper_action: Optional[np.ndarray]) -> int:
    """Which frame to capture a subtask's mask at, per its mask_frame_strategy."""
    boundary = boundaries[sub.id]
    strategy = sub.mask_frame_strategy
    if strategy["kind"] == "fixed":
        return boundary["start"] if strategy["at"] == "start" else boundary["end"] - 1
    if strategy["kind"] == "gripper_transition":
        return find_gripper_transition_frame(
            gripper_action, boundary["start"], boundary["end"],
            edge=strategy["edge"], offset=strategy.get("offset", 0),
        )
    raise ValueError(f"unknown mask_frame_strategy kind: {strategy['kind']}")


def capture_masks(cfg: TaskConfig, states: np.ndarray, boundaries: dict):
    """Segmentation-mask capture, own higher-res dual-camera env (can't share main()'s)."""
    CAM_H = CAM_W = 480  # must match the calib_key resolution used downstream

    demo_group = h5py.File(cfg.demo_path, "r")["data/demo_0"]
    gripper_action = demo_group["datagen_info/gripper_action"][()] if "datagen_info/gripper_action" in demo_group else None

    camera_names = list(dict.fromkeys(cfg.cameras.values()))  # birdview + wrist, dedup, order-stable
    env = build_robosuite_env(cfg, camera_names, CAM_H, CAM_W)

    for sub in cfg.subtasks:
        if sub.kind == "passthrough":
            print(f"[masks] subtask {sub.id:>3}: passthrough, no mask needed")
            continue

        frame = resolve_mask_frame(sub, boundaries, gripper_action)
        env.sim.set_state_from_flattened(states[frame])
        env.sim.forward()
        camera = cfg.cameras[sub.mask_camera]
        segmentation = env.sim.render(camera_name=camera, height=CAM_H, width=CAM_W, segmentation=True)[::-1]

        for part in sub.parts:
            if part.mask_match == "body":
                mask = mask_by_body(env, segmentation, part.mask_body_name)
            else:
                mask = mask_by_prefix(env, segmentation, part.mask_geom_prefix)
            if sub.mask_dilate_px:
                mask = dilate(mask, iterations=sub.mask_dilate_px)
            assert mask.sum() > 0, f"subtask {sub.id} part {part.role}: empty mask at frame {frame}"

            src_name = f"{cfg.source_prefix}_{subtask_base_name(sub, part)}"
            out_dir = os.path.join(cfg.repo_root, "data", "sam_mask", src_name, "0")
            os.makedirs(out_dir, exist_ok=True)
            imageio.imwrite(os.path.join(out_dir, f"{part.role}.jpg"), (mask[::-1] * 255).astype(np.uint8))
            print(f"[masks] subtask {sub.id:>3} part {part.role}: written (frame {frame}, camera={sub.mask_camera}, "
                  f"{int(mask.sum())}px) -> {src_name}")


def main():
    """Boundaries -> point cloud + active-arm -> masks."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-config", required=True)
    args = ap.parse_args()
    cfg = load_task_config(args.task_config)

    demo_file = h5py.File(cfg.demo_path, "r")
    demo_group = demo_file["data/demo_0"]
    states = demo_group["states"][()]

    boundaries = extract_boundaries(cfg, demo_group)
    pc_cfg = cfg.point_cloud
    env = build_robosuite_env(cfg, cfg.cameras["birdview"], pc_cfg["height"], pc_cfg["width"], depths=True)
    measure_active_arms(cfg, env, states, boundaries)
    extract_rotation_pivots(cfg, env, states, boundaries)
    extract_pointcloud(cfg, env, states)
    capture_masks(cfg, states, boundaries)


if __name__ == "__main__":
    main()
