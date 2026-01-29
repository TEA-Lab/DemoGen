#!/usr/bin/env python3
"""Export pointcloud frames as images from a RoboTwin-style episode HDF5.

This replaces old ad-hoc scripts (e.g. `hdf52pcd.py`) with a reusable CLI.

Example:
  python3 tools/h5_export_pcd_frames.py --h5 /abs/episode0.hdf5 --out_dir /tmp/pcd_vis
"""

from __future__ import annotations

import argparse
import os

import h5py
import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export pointcloud frames as JPG images")
    p.add_argument("--h5", required=True, help="Path to episode*.hdf5")
    p.add_argument("--key", default="pointcloud", help="Dataset key for pointcloud (default: pointcloud)")
    p.add_argument("--out_dir", required=True, help="Output directory")
    p.add_argument("--start", type=int, default=0, help="Start frame index")
    p.add_argument("--end", type=int, default=-1, help="End frame index (inclusive), -1 means last")
    p.add_argument("--stride", type=int, default=1, help="Frame stride")
    p.add_argument("--point_size", type=float, default=1.0, help="Matplotlib scatter size")
    p.add_argument("--dpi", type=int, default=200, help="Output image DPI")
    p.add_argument(
        "--global_bounds",
        action="store_true",
        help="Use global XYZ bounds across all exported frames (more stable visualization)",
    )
    return p.parse_args()


def _compute_global_bounds(pcd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    all_xyz = pcd[:, :, :3].reshape(-1, 3)
    all_xyz = all_xyz[np.isfinite(all_xyz).all(axis=1)]
    if all_xyz.size == 0:
        return np.array([-1.0, -1.0, -1.0]), np.array([1.0, 1.0, 1.0])
    return all_xyz.min(axis=0), all_xyz.max(axis=0)


def main() -> None:
    args = parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # Lazy import: keep CLI usable even if matplotlib isn't installed unless used.
    import matplotlib.pyplot as plt

    with h5py.File(args.h5, "r") as f:
        if args.key not in f:
            raise KeyError(f"Key not found in HDF5: {args.key}")
        pcd = f[args.key][:]

    if pcd.ndim != 3 or pcd.shape[2] < 3:
        raise ValueError(f"Expected pointcloud shape (T, N, C>=3), got {pcd.shape}")

    T = pcd.shape[0]
    start = max(0, args.start)
    end = (T - 1) if args.end < 0 else min(T - 1, args.end)
    if start > end:
        raise ValueError(f"Invalid range: start={start} > end={end}")

    global_min, global_max = (None, None)
    if args.global_bounds:
        global_min, global_max = _compute_global_bounds(pcd[start : end + 1])

    for t in range(start, end + 1, max(1, args.stride)):
        frame = pcd[t]
        frame = frame[np.isfinite(frame).all(axis=1)]
        if frame.size == 0:
            continue

        x, y, z = frame[:, 0], frame[:, 1], frame[:, 2]

        colors = None
        if frame.shape[1] >= 6:
            colors = frame[:, 3:6]
            # normalize if it looks like 0..255
            if np.nanmax(colors) > 1.5:
                colors = np.clip(colors / 255.0, 0.0, 1.0)

        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
        if colors is not None:
            ax.scatter(x, y, z, c=colors, s=args.point_size)
        else:
            ax.scatter(x, y, z, c="b", s=args.point_size)

        if global_min is not None and global_max is not None:
            ax.set_xlim(global_min[0], global_max[0])
            ax.set_ylim(global_min[1], global_max[1])
            ax.set_zlim(global_min[2], global_max[2])

        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
        ax.set_title(f"Point Cloud Frame {t}")

        out_path = os.path.join(args.out_dir, f"frame_{t:06d}.jpg")
        plt.savefig(out_path, dpi=args.dpi)
        plt.close(fig)

        print(out_path)


if __name__ == "__main__":
    main()
