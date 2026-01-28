"""Point cloud pipeline helpers extracted from demogen.py."""
from __future__ import annotations

from typing import Callable, Iterable, Optional, Sequence, Tuple

import numpy as np

from . import pcd_utils


def clip_pcd_by_visibility(
    pcd: np.ndarray,
    frame_idx: int,
    get_visibility_cameras: Callable[[], Sequence[str]],
    get_camera_params: Callable[[str, int], Optional[Tuple[np.ndarray, np.ndarray, int, int]]],
    *,
    mode: str,
) -> np.ndarray:
    if pcd is None:
        return pcd
    if pcd.size == 0:
        return pcd
    cams = get_visibility_cameras()
    masks = None
    for cam_name in cams:
        params = get_camera_params(cam_name, frame_idx)
        if params is None:
            continue
        K, E, w, h = params
        m = pcd_utils.visibility_mask_world_pcd(pcd[:, :3], K, E, w, h, mode=mode)
        masks = m if masks is None else (masks | m)
    if masks is None:
        return pcd
    return pcd[masks]


def resample_pcd_random(pcd: np.ndarray, target_n: int) -> np.ndarray:
    if target_n <= 0:
        return pcd
    if pcd is None:
        return pcd
    if pcd.size == 0 or pcd.shape[0] == 0:
        return np.zeros((target_n, 6), dtype=np.float32)
    n = int(pcd.shape[0])
    if n == target_n:
        return pcd
    replace = n < target_n
    idx = np.random.choice(n, size=target_n, replace=replace)
    return pcd[idx]


def fps_indices_torch(xyz: np.ndarray, k: int, use_cuda: bool = True, random_start: bool = True) -> np.ndarray:
    if k <= 0:
        return np.zeros((0,), dtype=np.int64)
    if xyz is None or xyz.size == 0:
        return np.zeros((k,), dtype=np.int64)
    n = int(xyz.shape[0])
    if n <= 0:
        return np.zeros((k,), dtype=np.int64)

    try:
        import torch
    except Exception:
        if n >= k:
            return np.random.choice(n, size=k, replace=False).astype(np.int64)
        return np.random.choice(n, size=k, replace=True).astype(np.int64)

    prefer_cuda = bool(use_cuda and torch.cuda.is_available())

    def _run(device: 'torch.device'):
        pts = torch.as_tensor(xyz[:, :3], dtype=torch.float32, device=device)
        if n < k:
            pad = torch.randint(0, n, (k - n,), device=device)
            idx = torch.cat([torch.arange(n, device=device), pad], dim=0)
            return idx
        idx = torch.empty((k,), dtype=torch.long, device=device)
        dist = torch.full((n,), 1e10, dtype=torch.float32, device=device)
        farthest = int(torch.randint(0, n, (1,), device=device).item()) if random_start else 0
        for i in range(k):
            idx[i] = farthest
            centroid = pts[farthest].view(1, 3)
            d = torch.sum((pts - centroid) ** 2, dim=1)
            dist = torch.minimum(dist, d)
            farthest = int(torch.argmax(dist).item())
        return idx

    try:
        device = torch.device('cuda') if prefer_cuda else torch.device('cpu')
        idx = _run(device)
    except Exception:
        try:
            idx = _run(torch.device('cpu'))
        except Exception:
            if n >= k:
                return np.random.choice(n, size=k, replace=False).astype(np.int64)
            return np.random.choice(n, size=k, replace=True).astype(np.int64)

    return idx.detach().to('cpu').numpy().astype(np.int64)


def resample_pcd(
    pcd: np.ndarray,
    target_n: int,
    *,
    mode: str = 'fps',
    fps_use_cuda: bool = True,
    fps_random_start: bool = True,
) -> np.ndarray:
    if target_n <= 0:
        return pcd
    if pcd is None:
        return pcd
    if pcd.size == 0 or pcd.shape[0] == 0:
        return np.zeros((target_n, 6), dtype=np.float32)
    n = int(pcd.shape[0])
    if n == target_n:
        return pcd

    if str(mode).lower() == 'random':
        return resample_pcd_random(pcd, target_n)

    idx = fps_indices_torch(pcd[:, :3], target_n, use_cuda=fps_use_cuda, random_start=fps_random_start)
    try:
        return pcd[idx]
    except Exception:
        return resample_pcd_random(pcd, target_n)


def post_clip_and_resample(
    pcd: np.ndarray,
    frame_idx: int,
    *,
    clip_func: Callable[[np.ndarray, int], np.ndarray],
    pcd_crop: bool,
    pcd_crop_bbox: Optional[np.ndarray],
    target_n: int,
    sampling_mode: str,
    fps_use_cuda: bool,
    fps_random_start: bool,
) -> np.ndarray:
    clipped = clip_func(pcd, frame_idx)

    if pcd_crop and clipped is not None and clipped.size != 0:
        try:
            bb = np.asarray(pcd_crop_bbox, dtype=np.float32)
            if bb is not None and bb.shape == (2, 3):
                mn = bb[0].astype(np.float32)
                mx = bb[1].astype(np.float32)
                xyz = clipped[:, :3].astype(np.float32)
                inside = np.all((xyz >= mn) & (xyz <= mx), axis=1)
                clipped = clipped[inside]
        except Exception:
            pass

    return resample_pcd(
        clipped,
        target_n,
        mode=sampling_mode,
        fps_use_cuda=fps_use_cuda,
        fps_random_start=fps_random_start,
    )
