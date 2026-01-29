#!/usr/bin/env python3
"""Check which action source would be used for a RoboTwin-style HDF5.

This does NOT modify files; it only inspects keys and prints a decision
based on DemoGen's current preference rules.

Usage:
  python tools/check_action_source.py --h5 /path/episode0.hdf5
  python tools/check_action_source.py --h5 /path/episode0.hdf5 --prefer_joint_action 0
"""

from __future__ import annotations

import argparse
import os
from typing import Optional

import h5py
import numpy as np


def _read_first(f: h5py.File, keys: list[str]) -> Optional[np.ndarray]:
    for k in keys:
        if k in f:
            try:
                return f[k][...]
            except Exception:
                return None
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True, help="Path to episode*.hdf5")
    ap.add_argument(
        "--prefer_joint_action",
        default="auto",
        help="auto|1|0 (override DEMOGEN_PREFER_JOINT_ACTION)",
    )
    args = ap.parse_args()

    env_pref = os.environ.get("DEMOGEN_PREFER_JOINT_ACTION", "").strip().lower()
    prefer = True
    if env_pref in ("0", "false", "no", "off"):
        prefer = False
    elif env_pref in ("1", "true", "yes", "on"):
        prefer = True

    cli_pref = str(args.prefer_joint_action).strip().lower()
    if cli_pref not in ("auto", ""):
        if cli_pref in ("1", "true", "yes", "on"):
            prefer = True
        elif cli_pref in ("0", "false", "no", "off"):
            prefer = False

    with h5py.File(args.h5, "r") as f:
        has_action = "action" in f
        has_ja = ("joint_action" in f and isinstance(f["joint_action"], h5py.Group)
                  and "vector" in f["joint_action"])
        state = _read_first(f, ["agent_pos", "state", "endpose"])

        print("== HDF5 action source check ==")
        print("h5:", args.h5)
        print("has /action:", has_action)
        print("has /joint_action/vector:", has_ja)
        print("prefer_joint_action:", prefer, "(env=DEMOGEN_PREFER_JOINT_ACTION)")
        if state is None:
            print("state dataset: MISSING (agent_pos/state/endpose)")
        else:
            print("state dataset shape:", getattr(state, "shape", None))

        # Decision logic mirrors demogen.py
        source = None
        if has_action:
            source = "/action"
        elif has_ja and prefer:
            source = "/joint_action/vector"
        elif state is not None:
            source = "state-diff"
        elif has_ja:
            source = "/joint_action/vector (fallback)"
        else:
            source = "NONE"

        print("chosen_action_source:", source)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
