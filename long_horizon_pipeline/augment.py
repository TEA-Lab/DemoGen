"""Phase 2-4: slice source zarrs, augment via DemoGen, stitch,
export npz for the physics render (render_physics.py is the real render).
"""
import argparse
import json
import os
import sys
from typing import Optional

import h5py
import numpy as np
import zarr
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, os.path.dirname(__file__))
from task_config import (  # noqa: E402
    Subtask, SubtaskPart, TaskConfig, find_gripper_transition_frame,
    load_task_config, subtask_base_name,
)
from demo_generation.demogen import DemoGen  # noqa: E402 -- pip install -e'd (AceDojo/third_party), no sys.path hack needed

ARM_SLICE = {"right": slice(0, 7), "left": slice(7, 14)}


# --------------------------------------------------------------------------
# Step 1: slice
# --------------------------------------------------------------------------

def slice_and_write(state_full: np.ndarray, action_full: np.ndarray, pc_full: np.ndarray, start: int, end: int, arm: str, out_zarr: str, label: str):
    """Slice one subtask's frame range + arm out of the full episode, write as a source zarr."""
    arm_slice = ARM_SLICE[arm]
    state_sub = state_full[start:end, arm_slice].astype(np.float32)
    action_sub = action_full[start:end, arm_slice].astype(np.float32)
    pc_sub = pc_full[start:end].astype(np.float32)
    T_sub = state_sub.shape[0]

    assert not np.isnan(state_sub).any() and not np.isnan(pc_sub).any(), f"NaN in {label}"
    assert T_sub == end - start, (T_sub, end, start)

    root = zarr.open(out_zarr, mode="w")
    data_grp = root.create_group("data")
    data_grp.create_dataset("state", data=state_sub, chunks=(200, 7))
    data_grp.create_dataset("action", data=action_sub, chunks=(200, 7))
    data_grp.create_dataset("point_cloud", data=pc_sub, chunks=(50, pc_sub.shape[1], 6))
    meta_grp = root.create_group("meta")
    meta_grp.create_dataset("episode_ends", data=np.array([T_sub]))
    print(f"[slice] {label}: frames [{start},{end}) T={T_sub} arm={arm} -> {out_zarr}")


def slice_to_zarr(cfg: TaskConfig, boundaries: dict, active_arms: dict):
    """Slice the full-episode source npz into one zarr per subtask (per door for rotate_dual)."""
    npz_path = os.path.join(cfg.repo_root, "data", "datasets", "source", f"{cfg.source_prefix}.npz")
    data = np.load(npz_path)
    state_full, action_full, pc_full = data["state"], data["action"], data["point_cloud"]

    for sub in cfg.subtasks:
        if sub.kind == "passthrough":
            print(f"[slice] subtask {sub.id:>3}: passthrough, no zarr slice needed")
            continue
        boundary = boundaries[sub.id]
        if sub.kind == "rotate_dual":
            for part in sub.parts:
                out_zarr = f"{cfg.repo_root}/data/datasets/source/{cfg.source_prefix}_{subtask_base_name(sub, part)}.zarr"
                slice_and_write(
                    state_full, action_full, pc_full, boundary["start"], boundary["end"], part.arm, out_zarr,
                    f"subtask {sub.id} ({part.arm} door)",
                )
        else:
            arm = active_arms[sub.id]["active_arm"]
            out_zarr = f"{cfg.repo_root}/data/datasets/source/{cfg.source_prefix}_{subtask_base_name(sub)}.zarr"
            slice_and_write(state_full, action_full, pc_full, boundary["start"], boundary["end"], arm, out_zarr, f"subtask {sub.id}")


# --------------------------------------------------------------------------
# Step 2+3: augment + stitch
# --------------------------------------------------------------------------

def source_name_for(cfg: TaskConfig, sub: Subtask, part: Optional[SubtaskPart] = None) -> str:
    """Source zarr name for a subtask (per-door for rotate_dual)."""
    return f"{cfg.source_prefix}_{subtask_base_name(sub, part)}"


def default_mask_calib_key(cfg: TaskConfig, sub: Subtask) -> str:
    """Resolve the demogen.py SIM_CAMERA_CALIB key for a subtask's mask camera."""
    if sub.mask_calib_key:
        return sub.mask_calib_key
    if sub.mask_camera == "wrist":
        raise ValueError(f"subtask {sub.id}: wrist camera needs an explicit mask_calib_key (per-frame snapshot)")
    # masks always captured at 480 (extract.py's CAM_H/CAM_W), independent of
    # cfg.point_cloud -- that's a separate, unrelated pcd-extraction resolution.
    return f"{cfg.source_prefix}_birdview_480"


def base_demogen_config(cfg: TaskConfig, sub: Subtask, part: SubtaskPart, n_demos: int, source_name: str, parsing_frames: Optional[dict], trans_range_test: list) -> DictConfig:
    """Shared DemoGen OmegaConf shape -- translate/rotate differ only in source_name, parsing_frames, and translate-range bounds."""
    return OmegaConf.create({
        "_target_": "demo_generation.demogen.DemoGen",
        "data_root": "data",
        "source_name": source_name,
        "task_n_object": 1,
        "use_linear_interpolation": False,
        "interpolate_step_size": 0.01,
        "use_manual_parsing_frames": parsing_frames is not None,
        "parsing_frames": parsing_frames or {"motion-1": None, "skill-1": None, "motion-2": None, "skill-2": None},
        "mask_names": {"object": part.role},
        "trans_range": {
            "src": {"object": [[0, 0, 0], [0, 0, 0]], "target": None},
            "test": {"object": trans_range_test, "target": None},
        },
        "generation": {"range_name": "test", "n_gen_per_source": n_demos, "render_video": False, "mode": "random"},
        "sim_camera_masking": True,
        "mask_calib_key": default_mask_calib_key(cfg, sub),
    })


def build_translate_config(cfg: TaskConfig, sub: Subtask, part: SubtaskPart, gripper_action: np.ndarray, boundaries: dict, n_demos: int) -> DictConfig:
    """DemoGen config for a translate subtask, skill-1 frame from the gripper-transition strategy if set."""
    boundary = boundaries[sub.id]
    skill1_local = 0
    if sub.skill1_frame_strategy and sub.skill1_frame_strategy["kind"] == "gripper_transition":
        strategy = sub.skill1_frame_strategy
        global_frame = find_gripper_transition_frame(
            gripper_action, boundary["start"], boundary["end"],
            edge=strategy["edge"], offset=strategy.get("offset", 0),
        )
        skill1_local = global_frame - boundary["start"]
    parsing_frames = {"motion-1": None, "skill-1": skill1_local, "motion-2": None, "skill-2": None}
    return base_demogen_config(cfg, sub, part, n_demos, source_name_for(cfg, sub), parsing_frames, cfg.translate_range)


def build_rotate_config(cfg: TaskConfig, sub: Subtask, part: SubtaskPart, n_demos: int) -> DictConfig:
    """DemoGen config for a rotate part -- no skill-1 split, no translate range."""
    return base_demogen_config(cfg, sub, part, n_demos, source_name_for(cfg, sub, part), None, [[0, 0, 0], [0, 0, 0]])


def load_generated(data_root: str, source_name: str, gen_name: str, n_demos: int) -> list:
    """Load the generated zarr DemoGen just wrote, split by episode_ends."""
    path = f"{data_root}/datasets/generated/{source_name}_{gen_name}_{n_demos}.zarr"
    root = zarr.open(path, mode="r")
    state = np.array(root["data/agent_pos"])
    action = np.array(root["data/action"])
    pc = np.array(root["data/point_cloud"])
    ends = np.array(root["meta/episode_ends"])
    starts = np.concatenate([[0], ends[:-1]])
    episodes = []
    for start, end in zip(starts, ends):
        episodes.append({"state": state[start:end], "action": action[start:end], "point_cloud": pc[start:end]})
    return episodes


def passthrough_episode(cfg: TaskConfig, sub: Subtask, boundaries: dict, active_arms: dict, n_demos: int) -> list:
    """No augmentation axis exists -- replicate the recorded segment n_demos times."""
    data = np.load(f"{cfg.repo_root}/data/datasets/source/{cfg.source_prefix}.npz")
    boundary = boundaries[sub.id]
    arm = active_arms[sub.id]["active_arm"]
    arm_slice = ARM_SLICE[arm]
    start, end = boundary["start"], boundary["end"]
    episode = {
        "state": data["state"][start:end, arm_slice].astype(np.float32),
        "action": data["action"][start:end, arm_slice].astype(np.float32),
        "point_cloud": data["point_cloud"][start:end].astype(np.float32),
    }
    return [dict(episode) for _ in range(n_demos)]  # identical copies -- known simplification


def stitch(fragments_per_subtask: dict, subtask_order: list, episode_idx: int) -> dict:
    """Rigid re-basing (translation only) -- shifts each fragment's start to match the previous fragment's end; a kinematic continuity fix, not object-identity consistency."""
    all_state, all_action, all_pc = [], [], []
    prev_end_pos = None
    for sid in subtask_order:
        frag = fragments_per_subtask[sid][episode_idx]
        state = frag["state"].copy()
        pc = frag["point_cloud"].copy()
        if prev_end_pos is not None:
            offset = prev_end_pos - state[0, :3]
            state[:, :3] += offset
            pc[:, :, :3] += offset[None, None, :]
        all_state.append(state)
        all_action.append(frag["action"])
        all_pc.append(pc)
        prev_end_pos = state[-1, :3].copy()
    return {
        "state": np.concatenate(all_state, axis=0),
        "action": np.concatenate(all_action, axis=0),
        "point_cloud": np.concatenate(all_pc, axis=0),
    }


def run_rotate_augment(cfg: TaskConfig, sub: Subtask, part: SubtaskPart, n_demos: int, pivots: dict) -> list:
    """Shared by rotate_single (1 part) and rotate_dual (per-part loop)."""
    pivot = pivots[part.joint]["world_pivot"]
    axis = pivots[part.joint]["world_axis"]
    demogen_cfg = build_rotate_config(cfg, sub, part, n_demos)
    augmenter = DemoGen(demogen_cfg)
    augmenter.rotate_augment(n_demos, pivot, axis, sub.angle_range, gen_mode="random")
    return load_generated(f"{cfg.repo_root}/data", augmenter.source_name, augmenter.gen_name, n_demos)


def augment_and_stitch(cfg: TaskConfig, n_demos: int, boundaries: dict, active_arms: dict, pivots: dict, gripper_action: np.ndarray) -> list:
    """Augment every subtask via DemoGen, then stitch fragments into n_demos full episodes."""
    fragments = {}
    for sub in cfg.subtasks:
        if sub.kind == "translate":
            part = sub.parts[0]
            demogen_cfg = build_translate_config(cfg, sub, part, gripper_action, boundaries, n_demos)
            augmenter = DemoGen(demogen_cfg)
            augmenter.generate_demo()
            fragments[sub.id] = load_generated(f"{cfg.repo_root}/data", augmenter.source_name, augmenter.gen_name, n_demos)
            print(f"[augment] Group A subtask {sub.id}: {len(fragments[sub.id])} fragments")

        elif sub.kind == "rotate_single":
            part = sub.parts[0]
            fragments[sub.id] = run_rotate_augment(cfg, sub, part, n_demos, pivots)
            print(f"[augment] Group C subtask {sub.id}: {len(fragments[sub.id])} fragments")

        elif sub.kind == "rotate_dual":
            # both parts happen simultaneously -- full fusion not implemented,
            # use the LAST part processed as the subtask fragment (known simplification).
            for part in sub.parts:
                fragments[sub.id] = run_rotate_augment(cfg, sub, part, n_demos, pivots)
                print(f"[augment] Group B subtask {sub.id} ({part.role}): {len(fragments[sub.id])} fragments")

        elif sub.kind == "passthrough":
            fragments[sub.id] = passthrough_episode(cfg, sub, boundaries, active_arms, n_demos)
            print(f"[augment] Group D subtask {sub.id}: {len(fragments[sub.id])} fragments (passthrough)")

    subtask_order = [sub.id for sub in cfg.subtasks]
    stitched = [stitch(fragments, subtask_order, i) for i in range(n_demos)]
    for i, episode in enumerate(stitched):
        print(f"[stitch] episode {i}: T={episode['state'].shape[0]}, "
              f"state_range=[{episode['state'].min():.3f},{episode['state'].max():.3f}]")
        assert not np.isnan(episode["state"]).any()
        assert not np.isnan(episode["point_cloud"]).any()

    out_dir = f"{cfg.repo_root}/data/datasets/stitched"
    os.makedirs(out_dir, exist_ok=True)
    for i, episode in enumerate(stitched):
        np.savez(f"{out_dir}/{cfg.source_prefix}_full9_{i}.npz", **episode)
    print(f"[stitch] wrote {n_demos} stitched episodes to {out_dir}")
    return stitched


# --------------------------------------------------------------------------
# Step 4: export zarr -> npz (bridge for the acedojo-side physics render)
# --------------------------------------------------------------------------

def gen_names_for(cfg: TaskConfig, sub: Subtask, gen_name: str) -> list:
    """Generated-zarr names for a subtask (one per door for rotate_dual, none for passthrough)."""
    if sub.kind == "rotate_dual":
        return [f"{source_name_for(cfg, sub, part)}_{gen_name}" for part in sub.parts]
    if sub.kind == "passthrough":
        return []
    return [f"{source_name_for(cfg, sub)}_{gen_name}"]


def export_all_npz(cfg: TaskConfig, gen_name: str):
    """Export every generated zarr's state to npz -- the acedojo-side physics render's input."""
    names = [n for sub in cfg.subtasks for n in gen_names_for(cfg, sub, gen_name)]
    for name in names:
        path = f"{cfg.repo_root}/data/datasets/generated/{name}.zarr"
        if not os.path.exists(path):
            print("[export] MISSING", path)
            continue
        root = zarr.open(path, mode="r")
        state = np.array(root["data/agent_pos"])
        ends = np.array(root["meta/episode_ends"])
        out = f"{cfg.repo_root}/data/datasets/generated/{name}_export.npz"
        np.savez(out, state=state, episode_ends=ends)
        print(f"[export] {name} {state.shape} {ends}")


def main():
    """Slice -> augment+stitch -> export."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-config", required=True)
    ap.add_argument("--n-episodes", type=int, default=None, help="overrides task config's n_gen_per_source")
    args = ap.parse_args()
    cfg = load_task_config(args.task_config)
    n_demos = args.n_episodes or cfg.n_gen_per_source
    gen_name = f"test_{n_demos}"

    demo_file = h5py.File(cfg.demo_path, "r")
    gripper_action = demo_file["data/demo_0/datagen_info/gripper_action"][()]  # (N, 2) -- see find_gripper_transition_frame

    boundaries = json.load(open(f"{cfg.repo_root}/data/{cfg.source_prefix}/subtask_frames.json"))["subtasks"]
    active_arms = json.load(open(f"{cfg.repo_root}/data/{cfg.source_prefix}/active_arms.json"))
    pivots = json.load(open(f"{cfg.repo_root}/data/{cfg.source_prefix}/rotation_pivots.json"))

    slice_to_zarr(cfg, boundaries, active_arms)
    augment_and_stitch(cfg, n_demos, boundaries, active_arms, pivots, gripper_action)
    export_all_npz(cfg, gen_name)


if __name__ == "__main__":
    main()
