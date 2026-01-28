#!/usr/bin/env python3
"""Check generated RoboTwin-style episodes for joint_action/vector sanity.

CPU-only: does NOT import torch.

Usage:
  python tools/check_generated_joint_action.py --episodes_dir /path/to/*_episodes --max 5

It reports:
- demogen_joint_action_synth_backend attr (if present)
- basic stats of joint_action/vector and endpose
- whether vector varies over time (std > 0)
"""

from __future__ import annotations

import argparse
import glob
import os
import re
from typing import Dict, Tuple

import h5py
import numpy as np


def _stats(x: np.ndarray) -> Dict[str, float]:
    x = np.asarray(x)
    if x.size == 0:
        return {"min": float("nan"), "max": float("nan"), "mean": float("nan"), "std": float("nan")}
    x = x.astype(np.float64)
    return {
        "min": float(np.nanmin(x)),
        "max": float(np.nanmax(x)),
        "mean": float(np.nanmean(x)),
        "std": float(np.nanstd(x)),
    }


def _per_dim_std(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x)
    if x.ndim != 2:
        return np.asarray([], dtype=np.float64)
    return np.std(x.astype(np.float64), axis=0)


def _read_attr_str(attrs, key: str) -> str:
    if key not in attrs:
        return ""
    v = attrs[key]
    try:
        if isinstance(v, (bytes, np.bytes_)):
            return v.decode("utf-8", errors="ignore")
        if hasattr(v, "tobytes"):
            # numpy scalar bytes
            vb = v.tobytes()
            if isinstance(vb, (bytes, bytearray)):
                return bytes(vb).decode("utf-8", errors="ignore")
    except Exception:
        pass
    try:
        return str(v)
    except Exception:
        return ""


def check_one(path: str) -> Tuple[bool, str]:
    ok = True
    msg = ""
    with h5py.File(path, "r") as f:
        backend = _read_attr_str(f.attrs, "demogen_joint_action_synth_backend")
        meta = _read_attr_str(f.attrs, "demogen_joint_action_synth_meta")

        if "endpose" not in f or "joint_action" not in f or "vector" not in f["joint_action"]:
            return False, "missing endpose or joint_action/vector"

        endpose = np.asarray(f["endpose"][...])
        vec = np.asarray(f["joint_action"]["vector"][...])

        if endpose.ndim != 2 or endpose.shape[1] < 14:
            ok = False
            msg += f"bad endpose shape={endpose.shape}; "
        if vec.ndim != 2 or vec.shape[1] < 14:
            ok = False
            msg += f"bad vector shape={vec.shape}; "

        # sanity: vector should vary over time for moving arm
        per_dim = _per_dim_std(vec)
        moving_dims = int(np.sum(per_dim > 1e-6)) if per_dim.size else 0

        out = []
        out.append(f"backend={backend or 'N/A'}")
        if meta:
            out.append(f"meta={meta[:200]}{'...' if len(meta) > 200 else ''}")
        out.append(f"T={vec.shape[0]} vec_stats={_stats(vec)}")
        out.append(f"vec_per_dim_std_gt_1e-6={moving_dims}/{vec.shape[1]}")
        out.append(f"endpose_stats={_stats(endpose)}")
        if moving_dims == 0:
            ok = False
            msg += "vector appears constant over time; "

        return ok, " | ".join(out) + (f" | WARN: {msg}" if msg else "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes_dir", type=str, required=True, help="directory containing episode*.hdf5")
    ap.add_argument("--max", type=int, default=5, help="max episodes to check")
    ap.add_argument(
        "--latest",
        action="store_true",
        help="check latest episodes by numeric index (e.g. episode55.hdf5), instead of lexical first N",
    )
    args = ap.parse_args()

    ep_dir = os.path.expanduser(args.episodes_dir)
    paths = sorted(glob.glob(os.path.join(ep_dir, "episode*.hdf5")))
    if not paths:
        print(f"No episode*.hdf5 found under: {ep_dir}")
        return 2

    def _ep_index(p: str) -> int:
        m = re.search(r"episode(?:_)?(\d+)\.hdf5$", os.path.basename(p))
        return int(m.group(1)) if m else -1

    if bool(args.latest):
        paths = sorted(paths, key=_ep_index, reverse=True)

    n = min(int(args.max), len(paths))
    bad = 0
    for p in paths[:n]:
        ok, s = check_one(p)
        print(os.path.basename(p), "OK" if ok else "BAD", "-", s)
        if not ok:
            bad += 1

    if bad:
        print(f"Summary: {bad}/{n} episodes look BAD")
        return 1
    print(f"Summary: all {n} episodes look OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
