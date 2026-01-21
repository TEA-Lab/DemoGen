#!/usr/bin/env python3
"""Export RGB frame(s) from a RoboTwin-style episode*.hdf5.

- Supports common layouts: observation/<camera>/rgb.
- RGB may be stored as uint8 HxWxC arrays or encoded JPEG bytes.

Examples:
  python3 h5_export_rgb.py --h5 /abs/episode0.hdf5 --out_dir /tmp/vis_all --camera head_camera --frame 0
  python3 h5_export_rgb.py --h5 /abs/episode0.hdf5 --out_dir /tmp/vis_all --camera head_camera --all

Outputs are named as 6-digit zero-padded jpg: 000000.jpg, 000001.jpg, ...
"""

from __future__ import annotations

import argparse
import io
import os
from typing import Optional

import h5py
import numpy as np
from PIL import Image


def _decode_rgb_item(v: np.ndarray | bytes | bytearray) -> Image.Image:
    # Case 1: bytes-like
    if isinstance(v, (bytes, bytearray, np.bytes_)):
        b = bytes(v)
        try:
            img = Image.open(io.BytesIO(b)).convert("RGB")
            return img
        except Exception:
            # Fall back to raw bytes -> uint8 array (best effort)
            arr = np.frombuffer(b, dtype=np.uint8)
            return Image.fromarray(arr)

    arr = np.asarray(v)

    # Case 2: fixed-length bytes dtype
    if arr.dtype.kind == "S":
        b = arr.tobytes()
        try:
            return Image.open(io.BytesIO(b)).convert("RGB")
        except Exception:
            arr2 = np.frombuffer(b, dtype=np.uint8)
            return Image.fromarray(arr2)

    # Case 3: raw HxWxC
    if arr.ndim == 3:
        if arr.dtype != np.uint8:
            arr = arr.astype(np.uint8)
        return Image.fromarray(arr).convert("RGB")

    raise RuntimeError(f"Unsupported rgb frame format: shape={arr.shape}, dtype={arr.dtype}")


def _find_rgb_dataset(f: h5py.File, camera: str) -> h5py.Dataset:
    if "observation" in f:
        obs = f["observation"]
        if camera in obs and isinstance(obs[camera], h5py.Group) and "rgb" in obs[camera]:
            return obs[camera]["rgb"]
        # fallback: any group with rgb
        for _, item in obs.items():
            if isinstance(item, h5py.Group) and "rgb" in item:
                return item["rgb"]

    # last resort: top-level candidates
    for cand in ("rgb", "images", "frames"):
        if cand in f:
            return f[cand]

    raise KeyError("RGB dataset not found (expected observation/<camera>/rgb)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--camera", default="head_camera")
    ap.add_argument("--frame", type=int, default=0, help="frame index when not using --all")
    ap.add_argument("--all", action="store_true", help="export all frames")
    ap.add_argument("--quality", type=int, default=95)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    with h5py.File(args.h5, "r") as f:
        rgb = _find_rgb_dataset(f, args.camera)
        n = int(rgb.shape[0])

        if args.all:
            indices = range(n)
        else:
            if args.frame < 0 or args.frame >= n:
                raise IndexError(f"frame out of range: {args.frame} (n={n})")
            indices = [args.frame]

        for i in indices:
            img = _decode_rgb_item(rgb[i])
            out_path = os.path.join(args.out_dir, f"{i:06d}.jpg")
            img.save(out_path, quality=int(args.quality))

    print(args.out_dir)


if __name__ == "__main__":
    main()
