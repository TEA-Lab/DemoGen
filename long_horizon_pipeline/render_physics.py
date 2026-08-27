"""Full continuous physics replay + render (4-cam DEFAULT_BENCHMARK_CAMERAS
strip), one unreset simulation per episode, config-driven -- translate
teleports once, rotate re-derives the joint angle every frame.
"""
import argparse
import json
import os
import sys
from typing import Optional

import numpy as np
import h5py
import imageio
from scipy.spatial.transform import Rotation as R
import robocasa.environments.kitchen.composite.bimanual.wash_and_return_plates  # noqa: F401
from robocasa.studio.catalog import DEFAULT_BENCHMARK_CAMERAS
from robosuite.environments.base import MujocoEnv

sys.path.insert(0, os.path.dirname(__file__))
from task_config import (  # noqa: E402
    Subtask, SubtaskPart, TaskConfig, build_robosuite_env, get_joint_angle,
    load_task_config, recover_angle_deg, set_body_offset,
    set_joint_angle_from_base, subtask_base_name,
)
from demo_generation.sim_utils import get_ee  # noqa: E402

OUTPUT_MAX = np.array([0.05, 0.05, 0.05, 0.5, 0.5, 0.5])


def load_episode_state(cfg: TaskConfig, sub: Subtask, gen_name: str, ep_idx: int, part: Optional[SubtaskPart] = None) -> np.ndarray:
    """One episode's state trajectory, sliced out of a subtask's exported npz (augment.py's export_all_npz) by episode_ends."""
    name = f"{cfg.source_prefix}_{subtask_base_name(sub, part)}_{gen_name}"
    loaded_export = np.load(f"{cfg.repo_root}/data/datasets/generated/{name}_export.npz")
    ends = loaded_export["episode_ends"]
    starts = np.concatenate([[0], ends[:-1]])
    ep_start, ep_end = starts[ep_idx], ends[ep_idx]
    return loaded_export["state"][ep_start:ep_end]


def setup(render: bool = True) -> tuple:
    """Load config + boundaries/active-arms/pivots, build the env at DEFAULT_BENCHMARK_CAMERAS. render=False skips offscreen rendering (evaluate.py doesn't need frames)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-config", required=True)
    ap.add_argument("--n-episodes", type=int, default=None, help="overrides task config's n_gen_per_source (matches augment.py's --n-episodes)")
    args = ap.parse_args()
    cfg = load_task_config(args.task_config)
    gen_name = f"test_{args.n_episodes or cfg.n_gen_per_source}"

    boundaries = json.load(open(f"{cfg.repo_root}/data/{cfg.source_prefix}/subtask_frames.json"))["subtasks"]
    active_arms = json.load(open(f"{cfg.repo_root}/data/{cfg.source_prefix}/active_arms.json"))
    pivots = json.load(open(f"{cfg.repo_root}/data/{cfg.source_prefix}/rotation_pivots.json"))

    states_full = h5py.File(cfg.demo_path, "r")["data/demo_0/states"][()]
    env = build_robosuite_env(cfg, list(DEFAULT_BENCHMARK_CAMERAS), 480, 480, render=render)

    return cfg, gen_name, boundaries, active_arms, pivots, states_full, env


def precompute(cfg: TaskConfig, boundaries: dict, active_arms: dict, states_full: np.ndarray, env: MujocoEnv) -> tuple:
    """Everything needing env.sim.set_state_from_flattened (mutates the WHOLE scene) happens here, before the live run -- mid-replay would snap augmentation offsets back to the recording."""
    passthrough_subs = [sub for sub in cfg.subtasks if sub.kind == "passthrough"]
    rotate_subs = [sub for sub in cfg.subtasks if sub.kind in ("rotate_single", "rotate_dual")]

    passthrough_targets = {}
    for sub in passthrough_subs:
        boundary = boundaries[sub.id]
        arm = active_arms[sub.id]["active_arm"]
        seg = states_full[boundary["start"]:boundary["end"]]
        targets = np.zeros((seg.shape[0], 7))
        for t in range(seg.shape[0]):
            env.sim.set_state_from_flattened(seg[t])
            env.sim.forward()
            pos, quat = get_ee(env, arm)
            targets[t, :3] = pos
            targets[t, 3:6] = R.from_quat(quat).as_rotvec()
            targets[t, 6] = 1.0
        passthrough_targets[sub.id] = (arm, targets)

    orig_final_ee = {}
    for sub in cfg.subtasks:
        boundary = boundaries[sub.id]
        env.sim.set_state_from_flattened(states_full[boundary["end"] - 1])
        env.sim.forward()
        right_pos, _ = get_ee(env, "right")
        left_pos, _ = get_ee(env, "left")
        orig_final_ee[sub.id] = {"right": right_pos, "left": left_pos}

    # per-frame original EE trajectory, rotate subtasks only -- swing schedule needs every frame, not just the final one.
    orig_traj_ee = {}
    for sub in rotate_subs:
        boundary = boundaries[sub.id]
        seg = states_full[boundary["start"]:boundary["end"]]
        T = seg.shape[0]
        traj = {"left": np.zeros((T, 3)), "right": np.zeros((T, 3))}
        for t in range(T):
            env.sim.set_state_from_flattened(seg[t])
            env.sim.forward()
            traj["right"][t], _ = get_ee(env, "right")
            traj["left"][t], _ = get_ee(env, "left")
        orig_traj_ee[sub.id] = traj

    env.sim.set_state_from_flattened(states_full[0])
    env.sim.forward()
    return passthrough_targets, orig_final_ee, orig_traj_ee


def track_and_step(env: MujocoEnv, camera_names: list, active_parts: list) -> np.ndarray:
    """Steps once, tracking active_parts (list of ('right'|'left', (7,)[pos,axisangle,grip])); returns camera_names' frames concatenated side by side."""
    action_dict = {}
    for side, ep_state_row in active_parts:
        cur_pos, cur_quat = get_ee(env, side)
        target_pos = ep_state_row[:3]
        target_quat = R.from_rotvec(ep_state_row[3:6]).as_quat()
        pos_delta = target_pos - cur_pos
        ori_delta = (R.from_quat(target_quat) * R.from_quat(cur_quat).inv()).as_rotvec()
        action6 = np.clip(np.concatenate([pos_delta, ori_delta]) / OUTPUT_MAX, -1, 1)
        gripper_cmd = np.array([1.0 if ep_state_row[6] > 0 else -1.0])
        action_dict[side] = action6
        action_dict[f"{side}_gripper"] = gripper_cmd
    full_action = env.robots[0].composite_controller.create_action_vector(action_dict)
    obs, _, _, _ = env.step(full_action)
    return np.concatenate([obs[f"{cam}_image"] for cam in camera_names], axis=1)[::-1]


def render_episode(cfg: TaskConfig, gen_name: str, env: MujocoEnv, camera_names: list, active_arms: dict, pivots: dict,
                    passthrough_targets: dict, orig_final_ee: dict, orig_traj_ee: dict, ep_idx: int, out_path: str, subs_to_run: set):
    """Replay one episode continuously across subs_to_run, per-subtask-kind, write the video."""
    frames = []
    for sub in cfg.subtasks:
        if sub.id not in subs_to_run:
            continue

        if sub.kind == "translate":
            part = sub.parts[0]
            arm = active_arms[sub.id]["active_arm"]
            ep_state = load_episode_state(cfg, sub, gen_name, ep_idx)
            orig_final_pos = orig_final_ee[sub.id][arm]
            trans_vec = ep_state[-1, :3] - orig_final_pos
            set_body_offset(env, part.translate_body, trans_vec)
            for t in range(ep_state.shape[0]):
                frames.append(track_and_step(env, camera_names, [(arm, ep_state[t])]))
            print(f"  subtask {sub.id} (translate, {arm}): T={ep_state.shape[0]}, trans_vec={trans_vec}")

        elif sub.kind in ("rotate_single", "rotate_dual"):
            # rotate_single is rotate_dual with 1 part -- unified. Only rotate_dual's
            # parts have an explicit config `arm`; rotate_single falls back to active_arms.json.
            part_states, part_pivots, part_axes, part_orig_trajs, part_bases, joints = {}, {}, {}, {}, {}, {}
            for part in sub.parts:
                arm = part.arm or active_arms[sub.id]["active_arm"]
                part_states[arm] = load_episode_state(cfg, sub, gen_name, ep_idx, part)
                part_pivots[arm] = np.array(pivots[part.joint]["world_pivot"])
                part_axes[arm] = np.array(pivots[part.joint]["world_axis"])
                part_orig_trajs[arm] = orig_traj_ee[sub.id][arm]
                part_bases[arm] = get_joint_angle(env, part.joint)
                joints[arm] = part.joint
            arms = list(part_states.keys())
            T = min(part_states[arm].shape[0] for arm in arms)
            finals = {}
            for t in range(T):
                step_parts = []
                for arm in arms:
                    delta = recover_angle_deg(part_orig_trajs[arm][t], part_states[arm][t, :3], part_pivots[arm], part_axes[arm])
                    set_joint_angle_from_base(env, joints[arm], part_bases[arm], np.deg2rad(delta))
                    step_parts.append((arm, part_states[arm][t]))
                frames.append(track_and_step(env, camera_names, step_parts))
            for arm in arms:
                finals[arm] = recover_angle_deg(part_orig_trajs[arm][-1], part_states[arm][-1, :3], part_pivots[arm], part_axes[arm])
            print(f"  subtask {sub.id} ({sub.kind}, {'/'.join(arms)}): T={T}, " + ", ".join(f"final_swing_{arm}={finals[arm]:.1f}" for arm in arms))

        elif sub.kind == "passthrough":
            arm, targets = passthrough_targets[sub.id]
            for t in range(targets.shape[0]):
                frames.append(track_and_step(env, camera_names, [(arm, targets[t])]))
            print(f"  subtask {sub.id} (passthrough, {arm}): T={targets.shape[0]}")

    imageio.mimwrite(out_path, frames, fps=30)
    print(f"episode {ep_idx}: wrote {out_path}, total T={len(frames)}")


def main():
    """Render N_EPS episodes over SUBS subtasks (env vars)."""
    cfg, gen_name, boundaries, active_arms, pivots, states_full, env = setup()
    camera_names = list(DEFAULT_BENCHMARK_CAMERAS)
    passthrough_targets, orig_final_ee, orig_traj_ee = precompute(cfg, boundaries, active_arms, states_full, env)

    subs_to_run = set(os.environ.get("SUBS", "".join(sub.id for sub in cfg.subtasks)))
    n_eps = int(os.environ.get("N_EPS", "1"))
    for ep in range(n_eps):
        out = f"{cfg.repo_root}/data/videos/{cfg.source_prefix}_full9_sim_{ep}.mp4"
        render_episode(cfg, gen_name, env, camera_names, active_arms, pivots,
                        passthrough_targets, orig_final_ee, orig_traj_ee, ep, out, subs_to_run)


if __name__ == "__main__":
    main()
