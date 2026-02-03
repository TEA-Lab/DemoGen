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


def _apply_color_order(arr: np.ndarray, order: str) -> np.ndarray:
    order = order.lower()
    if order == "rgb":
        return arr
    if order == "bgr":
        if arr.shape[-1] >= 3:
            arr = arr.copy()
            arr[..., :3] = arr[..., :3][..., ::-1]
        return arr
    if order == "auto":
        # Heuristic: if channel0 average is notably higher than channel2,
        # the data is likely stored as BGR (common in OpenCV pipelines).
        if arr.shape[-1] >= 3:
            c0 = float(np.mean(arr[..., 0]))
            c2 = float(np.mean(arr[..., 2]))
            if c0 - c2 > 5.0:
                arr = arr.copy()
                arr[..., :3] = arr[..., :3][..., ::-1]
        return arr
    raise ValueError(f"Unknown color order: {order}")


def _decode_rgb_item(v: np.ndarray | bytes | bytearray, color_order: str) -> Image.Image:
    # Case 1: bytes-like
    if isinstance(v, (bytes, bytearray, np.bytes_)):
        b = bytes(v)
        try:
            img = Image.open(io.BytesIO(b)).convert("RGB")
            arr = _apply_color_order(np.asarray(img), color_order)
            return Image.fromarray(arr).convert("RGB")
        except Exception:
            # Fall back to raw bytes -> uint8 array (best effort)
            arr = np.frombuffer(b, dtype=np.uint8)
            img = Image.fromarray(arr).convert("RGB")
            arr2 = _apply_color_order(np.asarray(img), color_order)
            return Image.fromarray(arr2).convert("RGB")

    arr = np.asarray(v)

    # Case 2: fixed-length bytes dtype
    if arr.dtype.kind == "S":
        b = arr.tobytes()
        try:
            img = Image.open(io.BytesIO(b)).convert("RGB")
            arr2 = _apply_color_order(np.asarray(img), color_order)
            return Image.fromarray(arr2).convert("RGB")
        except Exception:
            arr2 = np.frombuffer(b, dtype=np.uint8)
            img = Image.fromarray(arr2).convert("RGB")
            arr3 = _apply_color_order(np.asarray(img), color_order)
            return Image.fromarray(arr3).convert("RGB")

    # Case 3: raw HxWxC
    if arr.ndim == 3:
        if arr.dtype != np.uint8:
            arr = arr.astype(np.uint8)
        arr = _apply_color_order(arr, color_order)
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
    ap.add_argument(
        "--color_order",
        default=os.getenv("DEMOGEN_RGB_ORDER", "bgr"),
        choices=["rgb", "bgr", "auto"],
        help="Channel order for raw HxWxC arrays or encoded JPEG bytes",
    )
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument(
        "--format",
        default=os.getenv("DEMOGEN_EXPORT_FORMAT", "jpg"),
        choices=["jpg", "png"],
        help="Output image format",
    )
    ap.add_argument(
        "--prewarm",
        action="store_true",
        help="Lightweight prewarm: touch first rgb item to warm HDF5 cache",
    )
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    with h5py.File(args.h5, "r") as f:
        rgb = _find_rgb_dataset(f, args.camera)
        if args.prewarm:
            try:
                _ = rgb[0]
            except Exception:
                pass
        n = int(rgb.shape[0])

        if args.all:
            indices = range(n)
        else:
            if args.frame < 0 or args.frame >= n:
                raise IndexError(f"frame out of range: {args.frame} (n={n})")
            indices = [args.frame]

        for i in indices:
            img = _decode_rgb_item(rgb[i], args.color_order)
            ext = "png" if args.format == "png" else "jpg"
            out_path = os.path.join(args.out_dir, f"{i:06d}.{ext}")
            if args.format == "png":
                img.save(out_path)
            else:
                img.save(out_path, quality=int(args.quality))

    print(args.out_dir)


if __name__ == "__main__":
    main()
