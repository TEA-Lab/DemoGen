"""Shared task-config schema + primitives for the long-horizon DemoGen
pipeline. See tasks/wash_and_return_plates.yaml for a config instance.
"""
import dataclasses
import json
from typing import Optional

import h5py
import numpy as np
import robosuite
import yaml
from robosuite.environments.base import MujocoEnv


@dataclasses.dataclass
class SubtaskPart:
    role: str
    mask_match: str = "prefix"          # "prefix" | "body"
    mask_geom_prefix: Optional[str] = None
    mask_body_name: Optional[str] = None
    arm: Optional[str] = None            # only meaningful for rotate_dual parts
    joint: Optional[str] = None          # rotate kinds
    translate_body: Optional[str] = None # translate kind's body name (distinct from DemoGen's own, unrelated trans_range.*.target key)


@dataclasses.dataclass
class Subtask:
    id: str
    kind: str                            # translate | rotate_single | rotate_dual | passthrough
    parts: list                          # list[SubtaskPart]
    active_arm: str = "auto"             # "auto" | "left" | "right"
    angle_range: Optional[tuple] = None
    mask_camera: str = "birdview"
    mask_frame_strategy: Optional[dict] = None  # {"kind": "fixed", "at": "start"} | {"kind": "gripper_transition", "edge": "close"/"open", "offset": int}
    skill1_frame_strategy: Optional[dict] = None
    mask_dilate_px: int = 0
    term_signal: Optional[str] = None
    mask_calib_key: Optional[str] = None  # explicit demogen.py SIM_CAMERA_CALIB key override (None = derive birdview default)


@dataclasses.dataclass
class TaskConfig:
    task_name: str
    demo_path: str
    repo_root: str
    cameras: dict                        # {"birdview": "...", "wrist": "..."}
    subtasks: list                       # list[Subtask], in order
    workspace_crop: Optional[dict] = None    # {"min": [x,y,z], "max": [x,y,z]}, world-frame
    point_cloud: Optional[dict] = None       # {"height": 128, "width": 128, "n_points": 1024}
    source_prefix: Optional[str] = None      # short zarr/mask dir prefix, e.g. "wash_plates" (defaults to task_name)
    translate_range: Optional[list] = None   # DemoGen trans_range test bounds, e.g. [[-0.05,-0.05,0],[0.05,0.05,0]]
    n_gen_per_source: int = 4                # default augmented-episode count per subtask, overridable per-subtask


def load_task_config(path: str) -> TaskConfig:
    """Load a task-config YAML into a TaskConfig (see tasks/wash_and_return_plates.yaml)."""
    with open(path) as f:
        raw = yaml.safe_load(f)
    subtasks = []
    for s in raw["subtasks"]:
        parts = [SubtaskPart(**p) for p in s.get("parts", [])]
        subtasks.append(Subtask(
            id=str(s["id"]), kind=s["kind"], parts=parts,
            active_arm=s.get("active_arm", "auto"),
            angle_range=tuple(s["angle_range"]) if s.get("angle_range") else None,
            mask_camera=s.get("mask_camera", "birdview"),
            mask_frame_strategy=s.get("mask_frame_strategy") or {"kind": "fixed", "at": "start"},
            skill1_frame_strategy=s.get("skill1_frame_strategy"),
            mask_dilate_px=s.get("mask_dilate_px", 0),
            term_signal=s.get("term_signal"),
            mask_calib_key=s.get("mask_calib_key"),
        ))
    return TaskConfig(
        task_name=raw["task_name"], demo_path=raw["demo_path"],
        repo_root=raw["repo_root"], cameras=raw["cameras"], subtasks=subtasks,
        workspace_crop=raw.get("workspace_crop"),
        point_cloud=raw.get("point_cloud") or {"height": 128, "width": 128, "n_points": 1024},
        source_prefix=raw.get("source_prefix") or raw["task_name"],
        translate_range=raw.get("translate_range"),
        n_gen_per_source=raw.get("n_gen_per_source", 4),
    )


def build_robosuite_env(cfg: TaskConfig, camera_names: list, height: int, width: int, depths: bool = False, render: bool = True) -> MujocoEnv:
    """Create + reset a robosuite env from the recorded demo's model_xml/env_args, at the given camera config. render=False skips offscreen rendering entirely -- for state-only replay (evaluate.py), that's the dominant per-step cost."""
    demo_file = h5py.File(cfg.demo_path, "r")
    demo_group = demo_file["data/demo_0"]
    model_xml = demo_group.attrs["model_file"]
    env_args = json.loads(demo_file["data"].attrs["env_args"])
    env_kwargs = dict(env_args["env_kwargs"])
    env_kwargs.pop("use_camera_obs", None)

    env = robosuite.make(
        env_name=env_args["env_name"], has_renderer=False, has_offscreen_renderer=render,
        use_camera_obs=render, camera_names=camera_names, camera_heights=height,
        camera_widths=width, camera_depths=depths, **env_kwargs,
    )
    env.reset()
    xml = env.edit_model_xml(model_xml)
    env.reset_from_xml_string(xml)
    env.sim.reset()
    return env


# ---------------------------------------------------------------------------
# Reusable primitives -- task-agnostic, take env/data explicitly (no module-level globals)
# ---------------------------------------------------------------------------

def door_suffix(role: str) -> str:
    """"cabinet_left_door" -> "left"; non-door roles pass through unchanged."""
    return role.split("_")[-2] if "door" in role else role


def subtask_base_name(sub: Subtask, part: Optional[SubtaskPart] = None) -> str:
    """"subtask{N}" or "subtask{N}_{leftdoor|rightdoor}" -- the one naming impl shared by extract/augment/render_physics's name lookups."""
    if sub.kind == "rotate_dual" and part is not None:
        suffix = f"{door_suffix(part.role)}door" if "door" in part.role else part.role
        return f"subtask{sub.id}_{suffix}"
    return f"subtask{sub.id}"

def find_gripper_transition_frame(gripper_action: np.ndarray, start: int, end: int, edge: str = "close", offset: int = 0) -> int:
    """Frame in [start,end) where gripper_action transitions open<->close (edge="close"=grasp, "open"=release); (T,2) input tries both columns."""
    cols = [gripper_action] if gripper_action.ndim == 1 else [gripper_action[:, i] for i in range(gripper_action.shape[1])]
    for col in cols:
        seg = col[start:end]
        for i in range(1, len(seg)):
            prev_closed = seg[i - 1] > 0
            cur_closed = seg[i] > 0
            if edge == "close" and (not prev_closed) and cur_closed:
                return start + i + offset
            if edge == "open" and prev_closed and (not cur_closed):
                return start + i + offset
    raise ValueError(f"no {edge} transition found in [{start},{end}) across {len(cols)} gripper column(s)")


def mask_by_prefix(env: MujocoEnv, segmentation: np.ndarray, prefix: str) -> np.ndarray:
    """Binary mask of segmentation pixels whose geom name starts with prefix."""
    geom_ids = segmentation[:, :, 1]
    mask = np.zeros(geom_ids.shape, dtype=np.uint8)
    for gid in np.unique(geom_ids):
        if gid < 0:
            continue
        name = env.sim.model.geom_id2name(int(gid))
        if name and name.startswith(prefix):
            mask |= (geom_ids == gid)
    return mask


def mask_by_body(env: MujocoEnv, segmentation: np.ndarray, body_name: str) -> np.ndarray:
    """Match by body membership, not geom-name prefix -- catches sibling geoms under one body."""
    body_id = env.sim.model.body_name2id(body_name)
    body_geom_ids = [i for i in range(env.sim.model.ngeom) if env.sim.model.geom_bodyid[i] == body_id]
    geom_ids = segmentation[:, :, 1]
    return np.isin(geom_ids, body_geom_ids).astype(np.uint8)


def dilate(mask: np.ndarray, iterations: int = 4) -> np.ndarray:
    """Binary dilation via shifted-OR, no scipy.ndimage dependency."""
    m = mask.copy()
    for _ in range(iterations):
        m = (
            m | np.roll(m, 1, axis=0) | np.roll(m, -1, axis=0)
            | np.roll(m, 1, axis=1) | np.roll(m, -1, axis=1)
        )
    return m


def recover_angle_deg(orig_ee_pos: np.ndarray, aug_ee_pos: np.ndarray, pivot: np.ndarray, axis: np.ndarray) -> float:
    """Recover rotate_augment's rotation delta from orig-vs-augmented EE position projected onto the rotation plane; relative to the subtask's own start, not absolute."""
    axis_unit = axis / np.linalg.norm(axis)
    v0 = orig_ee_pos - pivot
    v0 = v0 - np.dot(v0, axis_unit) * axis_unit
    v1 = aug_ee_pos - pivot
    v1 = v1 - np.dot(v1, axis_unit) * axis_unit
    denom = np.linalg.norm(v0) * np.linalg.norm(v1) + 1e-8
    cos_a = np.clip(np.dot(v0, v1) / denom, -1.0, 1.0)
    cross = np.cross(v0, v1)
    sign = np.sign(np.dot(cross, axis_unit)) or 1.0
    return sign * np.degrees(np.arccos(cos_a))


def _qpos_addr(env: MujocoEnv, joint_name: str) -> int:
    """qpos array index for a joint's own angle/offset."""
    jid = env.sim.model.joint_name2id(joint_name)
    return env.sim.model.jnt_qposadr[jid]


def get_joint_angle(env: MujocoEnv, joint_name: str) -> float:
    """Current qpos angle (rad) of a hinge joint."""
    return env.sim.data.qpos[_qpos_addr(env, joint_name)]


def set_joint_angle_from_base(env: MujocoEnv, joint_name: str, base_rad: float, delta_rad: float):
    """Additive to a captured base, re-set EVERY frame (not once) -- the swing delta grows relative to the subtask's own start."""
    env.sim.data.qpos[_qpos_addr(env, joint_name)] = base_rad + delta_rad
    env.sim.forward()


def set_body_offset(env: MujocoEnv, body_name: str, offset: np.ndarray):
    """Additive xyz offset, applied once at subtask start -- translate's shift is uniform across the trajectory (unlike rotate's per-frame schedule)."""
    body_id = env.sim.model.body_name2id(body_name)
    jnt_id = env.sim.model.body_jntadr[body_id]
    qpos_addr = env.sim.model.jnt_qposadr[jnt_id]
    env.sim.data.qpos[qpos_addr:qpos_addr + 3] += offset
    env.sim.forward()
