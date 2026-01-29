#!/usr/bin/env python3
"""Check IK on source endpose and detect joint2/joint3 fold flips.

Usage:
    python tools/check_source_endpose_ik_fold.py --config demo-generation/config/beat_block_hammer_loop_1.yaml

Optional:
  --source_h5 /abs/episode0.hdf5
  --arm right|left
  --jump_thresh 1.5
  --sign_thresh 0.5
  --use_source_seed
"""
from __future__ import annotations

import argparse
import os
import sys
from types import SimpleNamespace
from typing import Any, Dict

import h5py
import numpy as np
import yaml

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir))
_SRC_ROOT = os.path.join(_REPO_ROOT, "demo-generation")
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

from utils.ik import ik_synth


def _deep_merge(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _load_yaml_with_defaults(cfg_path: str) -> Dict[str, Any]:
    cfg_path = os.path.abspath(os.path.expanduser(cfg_path))
    cfg_dir = os.path.dirname(cfg_path)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    defaults = cfg.pop("defaults", []) if isinstance(cfg, dict) else []
    merged: Dict[str, Any] = {}
    for item in defaults:
        if isinstance(item, str):
            base_path = os.path.join(cfg_dir, f"{item}.yaml")
            if not os.path.exists(base_path):
                raise FileNotFoundError(f"defaults 指向的 base 配置不存在: {base_path}")
            with open(base_path, "r", encoding="utf-8") as f:
                base_cfg = yaml.safe_load(f) or {}
            merged = _deep_merge(merged, base_cfg)
    if isinstance(cfg, dict):
        merged = _deep_merge(merged, cfg)
    return merged


def _get_cfg_attr(cfg: Dict[str, Any], key: str, default: Any = None) -> Any:
    return cfg.get(key, default)


def _make_ctx(cfg: Dict[str, Any], arm: str) -> SimpleNamespace:
    ctx = SimpleNamespace()
    ctx.data_root = _get_cfg_attr(cfg, "data_root", "/home/liaohaoran/code/DemoGen/data")
    ctx.ik_urdf_path = _get_cfg_attr(cfg, "ik_urdf_path", "")
    ctx.ik_end_link_name = _get_cfg_attr(cfg, "ik_end_link_name", None)
    ctx.ik_base_elements = _get_cfg_attr(cfg, "ik_base_elements", None)
    ctx.ik_revolute_joint_names = _get_cfg_attr(cfg, "ik_revolute_joint_names", None)
    ctx.ik_arm_dof = int(_get_cfg_attr(cfg, "ik_arm_dof", 6) or 6)
    ctx.ik_unwrap = bool(_get_cfg_attr(cfg, "ik_unwrap", True))
    ctx.ik_clip_to_limits = bool(_get_cfg_attr(cfg, "ik_clip_to_limits", True))
    ctx.ik_is_endpose = bool(_get_cfg_attr(cfg, "ik_is_endpose", True))
    ctx.ik_gripper_offset = float(_get_cfg_attr(cfg, "ik_gripper_offset", 0.12))

    ctx.ik_global_trans_matrix_left = np.asarray(
        _get_cfg_attr(cfg, "ik_global_trans_matrix_left", np.eye(3)), dtype=np.float64
    )
    ctx.ik_global_trans_matrix_right = np.asarray(
        _get_cfg_attr(cfg, "ik_global_trans_matrix_right", np.eye(3)), dtype=np.float64
    )
    ctx.ik_delta_matrix_left = np.asarray(
        _get_cfg_attr(cfg, "ik_delta_matrix_left", np.eye(3)), dtype=np.float64
    )
    ctx.ik_delta_matrix_right = np.asarray(
        _get_cfg_attr(cfg, "ik_delta_matrix_right", np.eye(3)), dtype=np.float64
    )
    ctx.ik_gripper_bias_left = float(_get_cfg_attr(cfg, "ik_gripper_bias_left", 0.0))
    ctx.ik_gripper_bias_right = float(_get_cfg_attr(cfg, "ik_gripper_bias_right", 0.0))
    ctx.ik_robot_pose_left = _get_cfg_attr(cfg, "ik_robot_pose_left", None)
    ctx.ik_robot_pose_right = _get_cfg_attr(cfg, "ik_robot_pose_right", None)

    ctx.active_arm = arm
    ctx._ee_xyz_start = 7 if arm == "right" else 0

    ctx.ik_debug = False
    ctx._ik_chain = None
    ctx._ik_rev_idxs = None
    ctx._ik_rev_bounds = None
    return ctx


def _extract_endpose(h5_path: str) -> np.ndarray:
    with h5py.File(h5_path, "r") as f:
        if "endpose" not in f:
            raise KeyError(f"endpose 不存在于 {h5_path}")
        return np.asarray(f["endpose"][...])


def _extract_joint_action(h5_path: str) -> np.ndarray | None:
    with h5py.File(h5_path, "r") as f:
        if "joint_action" in f and "vector" in f["joint_action"]:
            return np.asarray(f["joint_action"]["vector"][...])
    return None


def _detect_flips(q: np.ndarray, jump_thresh: float, sign_thresh: float) -> Dict[str, Any]:
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    if q.size < 2:
        return {"jump_idx": [], "sign_flip_idx": [], "max_jump": 0.0}
    dq = np.diff(q)
    jump_idx = np.where(np.abs(dq) > jump_thresh)[0].tolist()
    sign_flip = (q[:-1] * q[1:] < 0) & (np.abs(q[:-1]) > sign_thresh) & (np.abs(q[1:]) > sign_thresh)
    sign_flip_idx = np.where(sign_flip)[0].tolist()
    return {
        "jump_idx": jump_idx,
        "sign_flip_idx": sign_flip_idx,
        "max_jump": float(np.max(np.abs(dq))) if dq.size else 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True, help="DemoGen 配置文件路径")
    ap.add_argument("--source_h5", type=str, default=None, help="覆盖 config 的 source_path")
    ap.add_argument("--arm", type=str, default="right", choices=["right", "left"])
    ap.add_argument("--jump_thresh", type=float, default=1.5, help="大跳变阈值 (rad)")
    ap.add_argument("--sign_thresh", type=float, default=0.5, help="判定反向折叠的幅值阈值 (rad)")
    ap.add_argument("--use_source_seed", action="store_true", help="使用源 joint_action[0] 作为 IK 种子")
    args = ap.parse_args()

    cfg = _load_yaml_with_defaults(args.config)
    source_path = args.source_h5 or cfg.get("source_path", None)
    if not source_path:
        raise ValueError("未提供 source_h5，且配置中无 source_path")
    source_path = os.path.expanduser(source_path)
    if not os.path.isabs(source_path):
        data_root = cfg.get("data_root", "/home/liaohaoran/code/DemoGen/data")
        source_path = os.path.join(data_root, source_path)

    endpose = _extract_endpose(source_path)
    if endpose.ndim != 2 or endpose.shape[1] < 7:
        raise ValueError(f"endpose 形状异常: {endpose.shape}")

    ctx = _make_ctx(cfg, args.arm)

    init_qpos = None
    if args.use_source_seed:
        vec = _extract_joint_action(source_path)
        if vec is not None and vec.ndim == 2 and vec.shape[1] >= 14:
            init_qpos = vec[0]

    vec_ik, parts = ik_synth.synth_joint_action_vector_from_endpose(ctx, endpose, init_qpos=init_qpos)
    right_arm = parts.get("right_arm")
    left_arm = parts.get("left_arm")

    arm = right_arm if args.arm == "right" else left_arm
    if arm is None or arm.shape[1] < 3:
        raise ValueError(f"IK 输出关节维度不足: {None if arm is None else arm.shape}")

    q2 = arm[:, 1]
    q3 = arm[:, 2]

    r2 = _detect_flips(q2, args.jump_thresh, args.sign_thresh)
    r3 = _detect_flips(q3, args.jump_thresh, args.sign_thresh)

    def _fmt_idx(xs):
        return ",".join(str(i) for i in xs[:10]) + ("..." if len(xs) > 10 else "")

    print("=== IK on Source Endpose ===")
    print(f"source_h5: {source_path}")
    print(f"arm: {args.arm}")
    print(f"T: {arm.shape[0]}")
    print(f"joint2 range: [{float(np.min(q2)):.3f}, {float(np.max(q2)):.3f}] rad")
    print(f"joint3 range: [{float(np.min(q3)):.3f}, {float(np.max(q3)):.3f}] rad")
    print(f"joint2 max_jump: {r2['max_jump']:.3f} rad | jump_idx: {_fmt_idx(r2['jump_idx'])}")
    print(f"joint3 max_jump: {r3['max_jump']:.3f} rad | jump_idx: {_fmt_idx(r3['jump_idx'])}")
    print(f"joint2 sign_flip_idx: {_fmt_idx(r2['sign_flip_idx'])}")
    print(f"joint3 sign_flip_idx: {_fmt_idx(r3['sign_flip_idx'])}")

    if r2["jump_idx"] or r3["jump_idx"] or r2["sign_flip_idx"] or r3["sign_flip_idx"]:
        print("[WARN] 检测到可能的反向折叠/大跳变。建议检查 IK 配置与关节轴/限位。")
        return 1

    print("[OK] 未检测到明显反向折叠/大跳变（按当前阈值）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
