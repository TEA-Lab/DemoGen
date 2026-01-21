#!/usr/bin/env python3
"""Write loop_times.txt from a generated *_episodes directory.

This is a compatibility helper for legacy pipelines that expect a flat text file.

Usage:
  python3 write_loop_times.py --episodes_dir /path/to/*_episodes --out /path/to/loop_times.txt
"""

from __future__ import annotations

import argparse
import os

import h5py
import numpy as np


def read_loop_times(ep_path: str) -> int:
    try:
        with h5py.File(ep_path, "r") as f:
            if "loop_times" in f:
                lt = f["loop_times"][()]
                if isinstance(lt, np.ndarray):
                    if lt.shape == ():
                        return int(lt)
                    return int(lt.reshape(-1)[0])
                return int(lt)
            if "loop_times" in f.attrs:
                return int(f.attrs["loop_times"])
    except Exception:
        pass
    return 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes_dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    eps = sorted(
        [
            os.path.join(args.episodes_dir, p)
            for p in os.listdir(args.episodes_dir)
            if p.startswith("episode") and p.endswith(".hdf5")
        ]
    )
    if not eps:
        raise FileNotFoundError(f"No episode*.hdf5 found under: {args.episodes_dir}")

    loop_times = [read_loop_times(p) for p in eps]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for lt in loop_times:
            fh.write(f"{int(lt)} ")

    print(args.out)


if __name__ == "__main__":
    main()
