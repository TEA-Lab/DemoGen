"""Physics replay of DemoGen-augmented episodes, scored per-subtask + full-task
against WashAndReturnPlates._check_success()'s own gates -- no video output.
"""
import glob
import json
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation as R
from robocasa.environments.kitchen.composite.bimanual.wash_and_return_plates import (
    CABINET_OPEN_THRESHOLD, DIRT_SPOT_CONTACT_STEPS_REQUIRED, DIRTY_PLATE_NAMES,
    SPONGE_HOME_DIST_THRESHOLD, SPONGE_NAME,
)
from robocasa.environments.kitchen.composite.bimanual._arm_grasp import find_obj_grasping_arm
from robocasa.utils.object_utils import obj_inside_of
from robosuite.environments.base import MujocoEnv

sys.path.insert(0, os.path.dirname(__file__))
from task_config import (  # noqa: E402
    TaskConfig, get_joint_angle, load_task_config, recover_angle_deg, set_body_offset,
    set_joint_angle_from_base,
)
from demo_generation.sim_utils import get_ee  # noqa: E402
from render_physics import OUTPUT_MAX, load_episode_state, precompute, setup  # noqa: E402


def _sponge_returned(env: MujocoEnv) -> bool:
    """Same distance check as _check_success(), sponge only."""
    if find_obj_grasping_arm(env, SPONGE_NAME) is not None:
        return False
    sponge_pos = np.array(env.sim.data.body_xpos[env.obj_body_id[SPONGE_NAME]])
    return np.linalg.norm(sponge_pos - np.array(env._sponge_home_position)) <= SPONGE_HOME_DIST_THRESHOLD


SUBTASK_CHECK = {
    "1": lambda env: env.cabinet.is_open(env=env, th=CABINET_OPEN_THRESHOLD),
    "2": lambda env: find_obj_grasping_arm(env, SPONGE_NAME) is not None,
    "3": lambda env: bool(env.sink.get_handle_state(env=env).get("water_on")),
    "4": lambda env: find_obj_grasping_arm(env, DIRTY_PLATE_NAMES[0]) is not None,
    "5": lambda env: all(s >= DIRT_SPOT_CONTACT_STEPS_REQUIRED for s in env._dirt_spot_contact_steps[0]),
    "6": lambda env: find_obj_grasping_arm(env, DIRTY_PLATE_NAMES[0]) is None
        and obj_inside_of(env, DIRTY_PLATE_NAMES[0], env.cabinet),
    "7": _sponge_returned,
    "8": lambda env: not env.sink.get_handle_state(env=env).get("water_on"),
    "9": lambda env: env.cabinet.is_closed(env=env),
}


def track_and_step(env: MujocoEnv, active_parts: list) -> None:
    """Same delta-pose tracking control as render_physics.py's version, minus the frame return -- eval doesn't render."""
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
    env.step(full_action)


def evaluate_episode(cfg: TaskConfig, gen_name: str, env: MujocoEnv, active_arms: dict, pivots: dict,
                      passthrough_targets: dict, orig_final_ee: dict, orig_traj_ee: dict, ep_idx: int) -> dict:
    """Replay one episode, subtask-check right after each subtask's segment, full-task check at the end."""
    result = {}
    for sub in cfg.subtasks:
        if sub.kind == "translate":
            part = sub.parts[0]
            arm = active_arms[sub.id]["active_arm"]
            ep_state = load_episode_state(cfg, sub, gen_name, ep_idx)
            trans_vec = ep_state[-1, :3] - orig_final_ee[sub.id][arm]
            set_body_offset(env, part.translate_body, trans_vec)
            for t in range(ep_state.shape[0]):
                track_and_step(env, [(arm, ep_state[t])])

        elif sub.kind in ("rotate_single", "rotate_dual"):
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
            for t in range(T):
                step_parts = []
                for arm in arms:
                    delta = recover_angle_deg(part_orig_trajs[arm][t], part_states[arm][t, :3], part_pivots[arm], part_axes[arm])
                    set_joint_angle_from_base(env, joints[arm], part_bases[arm], np.deg2rad(delta))
                    step_parts.append((arm, part_states[arm][t]))
                track_and_step(env, step_parts)

        elif sub.kind == "passthrough":
            arm, targets = passthrough_targets[sub.id]
            for t in range(targets.shape[0]):
                track_and_step(env, [(arm, targets[t])])

        check = SUBTASK_CHECK.get(sub.id)
        result[sub.id] = bool(check(env)) if check else None
        print(f"  episode {ep_idx} subtask {sub.id}: {'PASS' if result[sub.id] else 'FAIL' if result[sub.id] is not None else 'n/a'}")

    result["full_task"] = bool(env._check_success())
    print(f"episode {ep_idx}: full_task={'PASS' if result['full_task'] else 'FAIL'}")
    return result


def report(cfg: TaskConfig, results: list) -> None:
    """Print per-subtask + full-task success rates over a list of per-episode result dicts."""
    print(f"\n=== success rates over {len(results)} episodes ===")
    for sub in cfg.subtasks:
        checked = [r[sub.id] for r in results if r[sub.id] is not None]
        if checked:
            print(f"  subtask {sub.id}: {sum(checked)}/{len(checked)} ({100 * sum(checked) / len(checked):.0f}%)")
    full = [r["full_task"] for r in results]
    print(f"  full_task: {sum(full)}/{len(full)} ({100 * sum(full) / len(full):.0f}%)")


def main():
    """Evaluate episodes (env vars -- setup()'s own --task-config parser rejects extra flags).

    N_EPS: total episode count (selects the gen_name to load).
    EP_IDX: run only this one episode index, dump its result to a json file
        under data/eval_results/ instead of printing a summary -- lets
        multiple episodes run as separate parallel processes.
    AGGREGATE: skip the sim entirely, just glob + report existing per-episode
        jsons for this gen_name.
    """
    n_eps = int(os.environ.get("N_EPS", "1"))
    gen_name = f"test_{n_eps}"
    out_dir = os.path.join(os.path.dirname(__file__), "..", "data", "eval_results")
    os.makedirs(out_dir, exist_ok=True)

    if os.environ.get("AGGREGATE"):
        cfg = load_task_config(sys.argv[sys.argv.index("--task-config") + 1])
        results = [json.load(open(p)) for p in sorted(glob.glob(f"{out_dir}/{gen_name}_ep*.json"))]
        report(cfg, results)
        return

    cfg, gen_name, boundaries, active_arms, pivots, states_full, env = setup(render=False)
    gen_name = f"test_{n_eps}"
    passthrough_targets, orig_final_ee, orig_traj_ee = precompute(cfg, boundaries, active_arms, states_full, env)

    ep_idx = os.environ.get("EP_IDX")
    episodes = [int(ep_idx)] if ep_idx is not None else list(range(n_eps))

    results = []
    for ep in episodes:
        # re-zero _check_success()'s latched flags (set once by env's own
        # _setup_scene(), never cleared by set_state_from_flattened) --
        # without this, episode 2+ inherits episode 1's progress for free.
        env._cabinet_ever_open = False
        env._faucet_ever_on = False
        env._dirt_spot_contact_steps = [[0] * len(spots) for spots in env._dirt_spot_contact_steps]
        env.sim.set_state_from_flattened(states_full[0])
        env.sim.forward()
        result = evaluate_episode(cfg, gen_name, env, active_arms, pivots, passthrough_targets, orig_final_ee, orig_traj_ee, ep)
        results.append(result)
        json.dump(result, open(f"{out_dir}/{gen_name}_ep{ep}.json", "w"))

    if ep_idx is None:
        report(cfg, results)


if __name__ == "__main__":
    main()
