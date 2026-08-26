"""Robosuite/MuJoCo sim helpers for DemoGen preprocessing (active-arm detection, rotation-pivot extraction)."""
from typing import Literal

import numpy as np
import robosuite.utils.transform_utils as RT
from robosuite.environments.base import MujocoEnv

Side = Literal["left", "right"]


def get_ee(env: MujocoEnv, side: Side) -> tuple[np.ndarray, np.ndarray]:
    """Direct site read (site_xpos/site_xmat) -- avoids _get_observations(force_update=True)'s full-observable-set cost."""
    site_id = env.robots[0].eef_site_id[side]
    pos = np.array(env.sim.data.site_xpos[site_id])
    rmat = np.array(env.sim.data.site_xmat[site_id]).reshape(3, 3)
    quat = RT.mat2quat(rmat)
    return pos, quat


def measure_active_arm(env: MujocoEnv, states: np.ndarray, start: int, end: int) -> Side:
    """Ground-truth active-arm detection via measured EE displacement, not guessed from raw action encoding."""
    def eef_pos(state_idx: int) -> tuple[np.ndarray, np.ndarray]:
        """Both arms' EE positions at a given state index."""
        env.sim.set_state_from_flattened(states[state_idx])
        env.sim.forward()
        left, _ = get_ee(env, "left")
        right, _ = get_ee(env, "right")
        return left, right

    left0, right0 = eef_pos(start)
    left1, right1 = eef_pos(end - 1)
    left_disp = np.linalg.norm(left1 - left0)
    right_disp = np.linalg.norm(right1 - right0)
    return "right" if right_disp > left_disp else "left"


def extract_rotation_pivot(env: MujocoEnv, joint_name: str) -> dict[str, list[float]]:
    """World-frame pivot/axis for a hinge joint: body-local jnt_pos/jnt_axis transformed through the parent body's world pose (same pattern as get_ee)."""
    jid = env.sim.model.joint_name2id(joint_name)
    body_id = env.sim.model.jnt_bodyid[jid]
    body_xpos = env.sim.data.xpos[body_id]
    body_xmat = env.sim.data.xmat[body_id].reshape(3, 3)
    world_pivot = body_xpos + body_xmat @ env.sim.model.jnt_pos[jid]
    world_axis = body_xmat @ env.sim.model.jnt_axis[jid]
    world_axis = world_axis / np.linalg.norm(world_axis)
    return {"world_pivot": world_pivot.tolist(), "world_axis": world_axis.tolist()}
