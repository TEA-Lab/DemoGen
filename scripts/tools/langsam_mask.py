#!/usr/bin/env python3
"""Generate object/target masks using LangSAM from a single RGB image."""

from __future__ import annotations

import argparse
import os
from typing import Tuple

import numpy as np
from PIL import Image
from lang_sam import LangSAM


def _to_numpy(mask: object) -> np.ndarray:
    if hasattr(mask, "detach"):
        mask = mask.detach().cpu().numpy()
    if isinstance(mask, list):
        mask = np.array(mask)
    return np.asarray(mask)


def _pick_mask(masks: np.ndarray, pick: str) -> np.ndarray:
    if masks.ndim == 2:
        return masks
    if masks.ndim != 3 or masks.shape[0] == 0:
        raise ValueError(f"Unexpected mask shape: {masks.shape}")

    pick = (pick or "largest").lower()
    if pick == "largest":
        areas = masks.reshape(masks.shape[0], -1).sum(axis=1)
        idx = int(np.argmax(areas))
        return masks[idx]

    # centroid-based picks (rightmost/leftmost)
    h, w = masks.shape[1], masks.shape[2]
    xs = np.arange(w, dtype=np.float32)
    centroids = []
    for i in range(masks.shape[0]):
        m = masks[i].astype(np.float32)
        if m.sum() <= 0:
            centroids.append(-1.0)
            continue
        col_sum = (m.sum(axis=0) * xs).sum()
        centroids.append(col_sum / max(m.sum(), 1.0))
    centroids = np.array(centroids, dtype=np.float32)

    if pick == "rightmost":
        idx = int(np.argmax(centroids))
        return masks[idx]
    if pick == "leftmost":
        idx = int(np.argmin(centroids))
        return masks[idx]

    # fallback to largest
    areas = masks.reshape(masks.shape[0], -1).sum(axis=1)
    idx = int(np.argmax(areas))
    return masks[idx]


def _ensure_size(mask: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    if mask.shape[0] == size[1] and mask.shape[1] == size[0]:
        return mask
    mask_img = Image.fromarray((mask > 0).astype(np.uint8) * 255)
    mask_img = mask_img.resize(size, Image.NEAREST)
    return np.array(mask_img) > 0


def _save_mask(mask: np.ndarray, out_path: str, size: Tuple[int, int]) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    mask = _ensure_size(mask, size)
    mask_uint8 = (mask.astype(np.uint8) * 255)
    Image.fromarray(mask_uint8, mode="L").save(out_path)


def _predict_mask(model: LangSAM, image: Image.Image, prompt: str, pick: str) -> np.ndarray:
    results = model.predict([image], [prompt])
    masks = results[0].get("masks")
    if masks is None:
        raise RuntimeError("LangSAM returned no masks")
    masks = _to_numpy(masks)
    return _pick_mask(masks, pick)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True, help="Input RGB image path")
    ap.add_argument("--object_prompt", default="", help="Text prompt for object mask")
    ap.add_argument("--target_prompt", default="", help="Text prompt for target mask")
    ap.add_argument("--out_object", default="", help="Output path for object mask JPG")
    ap.add_argument("--out_target", default="", help="Output path for target mask JPG")
    ap.add_argument("--device", default=os.getenv("LANGSAM_DEVICE", "cpu"))
    ap.add_argument("--sam_type", default=os.getenv("LANGSAM_SAM_TYPE"))
    ap.add_argument("--pick", default=os.getenv("LANGSAM_PICK", "largest"), choices=["largest", "rightmost", "leftmost"])
    ap.add_argument("--only", default="both", choices=["both", "object", "target"], help="Predict only object/target/both")
    args = ap.parse_args()

    image = Image.open(args.image).convert("RGB")

    model_kwargs = {}
    if args.sam_type:
        model_kwargs["sam_type"] = args.sam_type
    if args.device:
        model_kwargs["device"] = args.device

    model = LangSAM(**model_kwargs)

    if args.only in ("both", "object"):
        if not args.object_prompt or not args.out_object:
            raise ValueError("object_prompt/out_object required when only=object/both")
        obj_mask = _predict_mask(model, image, args.object_prompt, args.pick)
        _save_mask(obj_mask, args.out_object, image.size)

    if args.only in ("both", "target"):
        if not args.target_prompt or not args.out_target:
            raise ValueError("target_prompt/out_target required when only=target/both")
        tar_mask = _predict_mask(model, image, args.target_prompt, args.pick)
        _save_mask(tar_mask, args.out_target, image.size)


if __name__ == "__main__":
    main()
