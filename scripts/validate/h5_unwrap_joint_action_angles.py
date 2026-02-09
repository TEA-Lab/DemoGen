#!/usr/bin/env python3
"""In-place unwrap for RoboTwin joint_action/vector angular dims.

Why:
  Some synthesized datasets show large per-step jumps near 2π (e.g. ~6.283), which is a
  classic sign of angle wrapping discontinuities (+π -> -π). This can cause deployment
  instability ("抽风").

What it does:
  - Reads /joint_action/vector (T,14)
  - Unwraps angular joint dims to make consecutive deltas lie in [-π, π]
    * left_arm:  dims [0:6]
    * right_arm: dims [7:13]
    * (grippers at dim 6 and 13 are NOT modified)
  - Optionally also updates /joint_action/left_arm and /joint_action/right_arm if present.

Usage:
    python DemoGen/demo-generation/tools/h5_unwrap_joint_action_angles.py --h5 /abs/episode0.hdf5
    python DemoGen/demo-generation/tools/h5_unwrap_joint_action_angles.py --dir /abs/data_dir --pattern 'episode*.hdf5'

Notes:
  - This does not require endpose nor IK.
  - It keeps the first frame unchanged and adjusts subsequent frames by adding/subtracting 2π.
"""

from __future__ import annotations

import argparse
import glob
import os
from typing import Iterable, List

import numpy as np

try:
    import h5py
except Exception as e:
    raise RuntimeError("h5py is required") from e


def unwrap_sequence(q: np.ndarray) -> np.ndarray:
    """Unwrap along time so per-step delta is in [-pi, pi].

    q: (T,) float
    """
    q = np.asarray(q, dtype=np.float64).reshape(-1)
    if q.size <= 1:
        return q
    out = q.copy()
    two_pi = 2.0 * np.pi
    for t in range(1, out.shape[0]):
        # minimal delta in [-pi, pi]
        delta = out[t] - out[t - 1]
        delta_wrapped = (delta + np.pi) % two_pi - np.pi
        out[t] = out[t - 1] + delta_wrapped
    return out


def unwrap_vector(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float64)
    if vec.ndim != 2 or vec.shape[1] != 14:
        raise ValueError(f"expected (T,14) vector, got {vec.shape}")
    out = vec.copy()
    # left_arm angles
    for d in range(0, 6):
        out[:, d] = unwrap_sequence(out[:, d])
    # right_arm angles
    for d in range(7, 13):
        out[:, d] = unwrap_sequence(out[:, d])
    return out


def write_dataset(group, name: str, data: np.ndarray):
    if name in group:
        del group[name]
    group.create_dataset(name, data=data.astype(np.float32), compression="gzip")


def process_one(path: str, dry_run: bool = False) -> dict:
    with h5py.File(path, "r+") as f:
        if "joint_action" not in f or "vector" not in f["joint_action"]:
            raise KeyError(f"missing /joint_action/vector in {path}")
        ja = f["joint_action"]
        vec = np.asarray(ja["vector"], dtype=np.float64)
        new_vec = unwrap_vector(vec)

        # quick metrics
        T = new_vec.shape[0]
        dv_old = np.abs(vec[1:] - vec[:-1]) if T > 1 else np.zeros((0, vec.shape[1]))
        dv_new = np.abs(new_vec[1:] - new_vec[:-1]) if T > 1 else np.zeros((0, vec.shape[1]))
        old_max = float(np.max(dv_old[:, 7:13])) if dv_old.size else 0.0
        new_max = float(np.max(dv_new[:, 7:13])) if dv_new.size else 0.0

        if dry_run:
            return {"path": path, "old_right_jump_max": old_max, "new_right_jump_max": new_max}

        write_dataset(ja, "vector", new_vec)

        # also update split datasets if present
        if "left_arm" in ja:
            la = new_vec[:, 0:6]
            write_dataset(ja, "left_arm", la)
        if "right_arm" in ja:
            ra = new_vec[:, 7:13]
            write_dataset(ja, "right_arm", ra)

        return {"path": path, "old_right_jump_max": old_max, "new_right_jump_max": new_max}


def iter_paths(h5: str | None, dir_: str | None, pattern: str) -> List[str]:
    if h5:
        return [os.path.expanduser(h5)]
    if dir_:
        d = os.path.expanduser(dir_)
        return sorted(glob.glob(os.path.join(d, pattern)))
    raise ValueError("must provide --h5 or --dir")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", default=None)
    ap.add_argument("--dir", default=None)
    ap.add_argument("--pattern", default="episode*.hdf5")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    paths = iter_paths(args.h5, args.dir, args.pattern)
    if not paths:
        raise FileNotFoundError("no files matched")
    if args.limit and args.limit > 0:
        paths = paths[: args.limit]

    old = []
    new = []
    for p in paths:
        r = process_one(p, dry_run=bool(args.dry_run))
        old.append(r["old_right_jump_max"])
        new.append(r["new_right_jump_max"])

    old = np.asarray(old, dtype=np.float64)
    new = np.asarray(new, dtype=np.float64)
    print(f"episodes: {len(paths)}")
    print(f"dry_run: {bool(args.dry_run)}")
    print(f"right_arm jump_max before: min={old.min():.4g} p50={np.median(old):.4g} max={old.max():.4g}")
    print(f"right_arm jump_max after:  min={new.min():.4g} p50={np.median(new):.4g} max={new.max():.4g}")


if __name__ == "__main__":
    main()
