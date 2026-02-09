"""Point cloud utilities extracted from demogen.py for readability."""
from __future__ import annotations

import logging
import math
import os
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import imageio
from scipy.spatial import cKDTree
from scipy.ndimage import binary_dilation
from matplotlib.ticker import FixedLocator, FormatStrFormatter
import matplotlib
import matplotlib.pyplot as plt

# Force non-interactive backend to avoid TkAgg errors in headless envs.
matplotlib.use("Agg")


def point_cloud_to_video(point_clouds: Sequence[np.ndarray], output_file: str, fps: int = 15, *args, **kwargs) -> None:
    """
    Render a sequence of point clouds into a video.

    If `camera_params` is provided (per-frame intrinsics/extrinsics), render by
    projecting into the camera frame (simple z-buffer). Otherwise fall back to
    a matplotlib 3D view.

    Args:
        point_clouds: list of (N, 6) point clouds.
        output_file: output video path.
        fps: frames per second.

    Kwargs:
        camera_params: list/tuple of per-frame (K, E, width, height)
            - K: (3,3) intrinsic
            - E: (3,4) extrinsic (world->cam, CV convention)
            - width/height: image size
        background_color: RGB tuple for background color, default (0,0,0) black
        point_size: int, radius of points in pixels for camera view, or size scale for 3D plot. Default 1.
    """
    camera_params = kwargs.get("camera_params", None)
    background_color = kwargs.get("background_color", (0, 0, 0))
    point_size = kwargs.get("point_size", 1)

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    # Force ffmpeg for mp4 when available; avoid TIFF fallback that doesn't accept fps
    fmt = None
    try:
        if str(output_file).lower().endswith(('.mp4', '.mkv', '.mov', '.avi')):
            fmt = 'ffmpeg'
    except Exception:
        fmt = None
    if fmt:
        writer = imageio.get_writer(output_file, fps=fps, format=fmt)
    else:
        writer = imageio.get_writer(output_file, fps=fps)
    logging.getLogger("imageio_ffmpeg").setLevel(logging.ERROR)

    def _as_uint8_rgb(c: np.ndarray) -> np.ndarray:
        cc = np.asarray(c)
        if cc.size == 0:
            return cc.astype(np.uint8)
        cc = cc.astype(np.float32)
        if np.nanmax(cc) <= 1.5:
            cc = cc * 255.0
        cc = np.clip(cc, 0.0, 255.0)
        return cc.astype(np.uint8)

    def _render_camera(points: np.ndarray, K: np.ndarray, E: np.ndarray, width: int, height: int, frame_id: int, 
                      background_color: Tuple[int, int, int] = (0, 0, 0), point_size: int = 1) -> np.ndarray:
        background_color = np.array(background_color, dtype=np.uint8)
        if points is None or points.size == 0:
            return np.full((height, width, 3), background_color, dtype=np.uint8)

        xyz = np.asarray(points[:, :3], dtype=np.float64)
        ones = np.ones((xyz.shape[0], 1), dtype=np.float64)
        Xh = np.hstack([xyz, ones])
        Xc = (E @ Xh.T).T
        z = Xc[:, 2]
        valid = z > 1e-6
        if not np.any(valid):
            return np.full((height, width, 3), background_color, dtype=np.uint8)

        Xc = Xc[valid]
        z = z[valid]
        col = _as_uint8_rgb(points[valid, 3:6])

        x = Xc[:, 0] / z
        y = Xc[:, 1] / z
        u = K[0, 0] * x + K[0, 2]
        v = K[1, 1] * y + K[1, 2]

        ui = np.floor(u).astype(np.int32)
        vi = np.floor(v).astype(np.int32)
        inside = (ui >= 0) & (ui < int(width)) & (vi >= 0) & (vi < int(height))
        if not np.any(inside):
            return np.full((height, width, 3), background_color, dtype=np.uint8)

        ui = ui[inside]
        vi = vi[inside]
        z_in = z[inside]
        col = col[inside]

        # Use efficient large point rendering if requested and cv2 available
        if point_size > 1:
            try:
                import cv2
                img = np.full((int(height), int(width), 3), background_color, dtype=np.uint8)
                # Sort by depth descending (far to near) for painter's algorithm
                order = np.argsort(z_in)[::-1]
                ui_s = ui[order]
                vi_s = vi[order]
                col_s = col[order]
                radius = int(point_size)
                
                # Loop through points (might be slow for dense clouds, but fine for sparse)
                for u_p, v_p, c_p in zip(ui_s, vi_s, col_s):
                    cv2.circle(img, (int(u_p), int(v_p)), radius, (int(c_p[0]), int(c_p[1]), int(c_p[2])), -1)
                
                # Determine text color based on background brightness
                bg_mean = np.mean(background_color)
                text_color = (0, 0, 0) if bg_mean > 128 else (255, 255, 255)

                cv2.putText(img, f"Frame: {frame_id}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2)
                return img
            except ImportError:
                pass

        # Optimized 1-pixel rendering
        pix = vi.astype(np.int64) * int(width) + ui.astype(np.int64)
        order = np.argsort(z_in, kind="mergesort")
        pix_s = pix[order]
        col_s = col[order]
        _, first = np.unique(pix_s, return_index=True)
        keep = first
        pix_k = pix_s[keep]
        col_k = col_s[keep]

        img = np.full((int(height) * int(width), 3), background_color, dtype=np.uint8)
        img[pix_k] = col_k
        img = img.reshape((int(height), int(width), 3))

        try:
            import cv2  # type: ignore

            # Determine text color based on background brightness
            bg_mean = np.mean(background_color)
            text_color = (0, 0, 0) if bg_mean > 128 else (255, 255, 255)
            
            cv2.putText(img, f"Frame: {frame_id}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2)
        except Exception:
            pass
        return img

    use_camera = False
    if camera_params is not None and len(camera_params) == len(point_clouds):
        try:
            use_camera = all((cp is not None and len(cp) == 4) for cp in camera_params)
        except Exception:
            use_camera = False

    if use_camera:
        for frame, (points, cp) in enumerate(zip(point_clouds, camera_params)):
            K, E, width, height = cp
            img = _render_camera(points, np.asarray(K, dtype=np.float64), np.asarray(E, dtype=np.float64), 
                               int(width), int(height), frame, background_color, point_size)
            writer.append_data(img)
        writer.close()
        return

    fig = plt.figure(figsize=(8, 6), dpi=300)
    ax = fig.add_subplot(111, projection="3d")

    all_points = np.concatenate(point_clouds, axis=0)

    for frame, points in enumerate(point_clouds):
        ax.clear()
        color = points[:, 3:]
        # Scale for matplotlib: 1 -> 10, 5 -> 50? Or use s directly. 
        # Matplotlib default s=20.
        s_val = 20 if point_size <= 1 else point_size * 5
        ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=color, marker='o', s=s_val)

        ax.set_box_aspect([1.6, 2.2, 1])

        ax.set_xlim(np.min(all_points[:, 0]), np.max(all_points[:, 0]))
        ax.set_ylim(np.min(all_points[:, 1]), np.max(all_points[:, 1]))
        ax.set_zlim(np.min(all_points[:, 2]), np.max(all_points[:, 2]))

        ax.tick_params(axis='both', which='major', labelsize=8)
        formatter = FormatStrFormatter('%.2f')
        ax.xaxis.set_major_formatter(formatter)
        ax.yaxis.set_major_formatter(formatter)
        ax.zaxis.set_major_formatter(formatter)

        ax.text2D(
            0.05,
            0.95,
            f'Frame: {frame}',
            transform=ax.transAxes,
            fontsize=14,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.7),
        )

        fig.canvas.draw()
        img = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
        img = img.reshape(fig.canvas.get_width_height()[::-1] + (4,))
        img = img[..., :3]
        writer.append_data(img)

    writer.close()
    plt.close(fig)


def pcd_divide(pcd: np.ndarray, bbox_list: Sequence[np.ndarray]) -> List[np.ndarray]:
    masks = []
    selected_pcds = []
    for bbox in bbox_list:
        assert np.array(bbox).shape == (2, 3)
        masks.append(np.all(pcd[:, :3] > bbox[0], axis=1) & np.all(pcd[:, :3] < bbox[1], axis=1))
    masks.append(np.logical_not(np.any(masks, axis=0)))
    for mask in masks:
        selected_pcds.append(pcd[mask])
    total_selected = np.sum([len(p) for p in selected_pcds])
    if total_selected != pcd.shape[0]:
        masks = []
        assigned = np.zeros(pcd.shape[0], dtype=bool)
        for bbox in bbox_list:
            mask = np.all(pcd[:, :3] > bbox[0], axis=1) & np.all(pcd[:, :3] < bbox[1], axis=1)
            mask = mask & (~assigned)
            masks.append(mask)
            assigned |= mask
        remainder = ~assigned
        masks.append(remainder)
        selected_pcds = [pcd[mask] for mask in masks]
    return selected_pcds


def pcd_translate(pcd: np.ndarray, trans_vec: np.ndarray) -> np.ndarray:
    pcd_ = pcd.copy()
    pcd_[:, :3] += trans_vec
    return pcd_


def translate_all_frames(
    source_demo: dict,
    trans_vec: np.ndarray,
    start_frame: int = 0,
    *,
    state_xyz_start: int = 0,
    arm_split_enabled: bool = False,
    arm_split_axis: str = 'x',
    arm_split_value: float = -0.05,
    arm_split_left_is_less: bool = True,
) -> dict:
    source_states = source_demo["end_pose"]
    source_pcds = source_demo["point_cloud"]
    states = source_states[start_frame:].copy()
    s0 = int(state_xyz_start or 0)
    if states.ndim >= 2 and states.shape[1] >= s0 + 3:
        states[:, s0:s0+3] += trans_vec
    else:
        states[:, :3] += trans_vec
    pcds = source_pcds[start_frame:].copy()
    if not arm_split_enabled:
        pcds[:, :, :3] += trans_vec
    else:
        axis = str(arm_split_axis).lower()
        axis_to_i = {'x': 0, 'y': 1, 'z': 2}
        ai = axis_to_i.get(axis, 0)
        split_v = float(arm_split_value)
        left_is_less = bool(arm_split_left_is_less)
        out = []
        for fi in range(pcds.shape[0]):
            frame = pcds[fi]
            if frame.size == 0 or frame.shape[0] == 0:
                out.append(frame)
                continue
            coord = frame[:, ai]
            left_mask = coord < split_v if left_is_less else coord > split_v
            left_static = frame[left_mask]
            movable = frame[~left_mask]
            if movable.size != 0:
                movable = movable.copy()
                movable[:, :3] += trans_vec
            out.append(np.concatenate([left_static, movable], axis=0))
        pcds = np.stack(out, axis=0)
    assert states.shape[0] == pcds.shape[0] == source_states.shape[0] - start_frame
    return {
        "end_pose": states,
        "point_cloud": pcds,
    }


def chamfer_distance(pcd1: np.ndarray, pcd2: np.ndarray) -> float:
    tree1 = cKDTree(pcd1[:, :3])
    tree2 = cKDTree(pcd2[:, :3])
    distances1 = [tree2.query(point[:3], k=1)[0] for point in pcd1]
    distances2 = [tree1.query(point[:3], k=1)[0] for point in pcd2]
    return (np.mean(distances1) + np.mean(distances2)) / 2


def average_distance_to_point_cloud(target_point: np.ndarray, point_cloud: np.ndarray) -> float:
    target_point = np.array(target_point)
    point_cloud = np.array(point_cloud)
    if point_cloud.shape[1] != target_point.shape[0]:
        point_cloud_coords = point_cloud[:, :3]
    else:
        point_cloud_coords = point_cloud
    distances = np.linalg.norm(point_cloud_coords - target_point, axis=1)
    return float(np.mean(distances))


def pcd_bbox(pcd: np.ndarray, relax: bool = False) -> np.ndarray:
    min_vals = np.min(pcd[:, :3], axis=0)
    max_vals = np.max(pcd[:, :3], axis=0)
    if relax:
        min_vals -= 0.01
        max_vals += 0.01
        min_vals[2] = 0.0
    return np.array([min_vals, max_vals])


def filter_world_pcd_by_2d_mask(
    pcd: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray,
    E: np.ndarray,
    width: int,
    height: int,
    z_min: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    if pcd is None:
        return pcd, None
    if pcd.size == 0:
        return pcd, np.zeros((0,), dtype=bool)

    m = mask
    if m is None:
        return pcd, np.ones((pcd.shape[0],), dtype=bool)
    m = np.asarray(m)
    if m.ndim == 3:
        m = m[..., 0]
    if m.dtype != np.bool_:
        m = m > 0
    mh, mw = int(m.shape[0]), int(m.shape[1])
    if mh <= 0 or mw <= 0:
        return np.zeros((0, pcd.shape[1]), dtype=pcd.dtype), np.zeros((pcd.shape[0],), dtype=bool)

    ones = np.ones((pcd.shape[0], 1), dtype=np.float64)
    Xh = np.hstack([pcd[:, :3].astype(np.float64), ones])
    Xc = (E @ Xh.T).T
    z = Xc[:, 2]
    in_front = z > z_min
    keep = np.zeros((pcd.shape[0],), dtype=bool)
    if not np.any(in_front):
        return np.zeros((0, pcd.shape[1]), dtype=pcd.dtype), keep

    idx = np.where(in_front)[0]
    Xc_v = Xc[in_front]
    zv = z[in_front]
    x = Xc_v[:, 0] / zv
    y = Xc_v[:, 1] / zv
    u = K[0, 0] * x + K[0, 2]
    v = K[1, 1] * y + K[1, 2]

    sx = float(mw) / float(max(int(width), 1))
    sy = float(mh) / float(max(int(height), 1))
    um = u * sx
    vm = v * sy

    ui = np.floor(um).astype(np.int64)
    vi = np.floor(vm).astype(np.int64)
    inside = (ui >= 0) & (ui < mw) & (vi >= 0) & (vi < mh)
    if np.any(inside):
        idx_in = idx[inside]
        keep[idx_in] = m[vi[inside], ui[inside]]

    return pcd[keep], keep


def dilate_bool_mask(mask: Optional[np.ndarray], dilate_px: int) -> Optional[np.ndarray]:
    if mask is None:
        return None
    try:
        k = int(dilate_px)
    except Exception:
        k = 0
    if k <= 0:
        return mask
    m = np.asarray(mask).astype(bool)
    try:
        return binary_dilation(m, iterations=k)
    except Exception:
        out = m
        for _ in range(k):
            p = np.pad(out, ((1, 1), (1, 1)), mode='constant', constant_values=False)
            out = (
                p[0:-2, 0:-2] | p[0:-2, 1:-1] | p[0:-2, 2:] |
                p[1:-1, 0:-2] | p[1:-1, 1:-1] | p[1:-1, 2:] |
                p[2:, 0:-2] | p[2:, 1:-1] | p[2:, 2:]
            )
        return out


def visibility_mask_world_pcd(
    pcd_xyz: np.ndarray,
    K: np.ndarray,
    E: np.ndarray,
    width: int,
    height: int,
    *,
    mode: str = 'frustum',
    z_min: float = 1e-6,
) -> np.ndarray:
    if pcd_xyz.size == 0:
        return np.zeros((0,), dtype=bool)
    ones = np.ones((pcd_xyz.shape[0], 1), dtype=np.float64)
    Xh = np.hstack([pcd_xyz.astype(np.float64), ones])
    Xc = (E @ Xh.T).T
    z = Xc[:, 2]
    in_front = z > z_min
    if mode == 'behind':
        return in_front
    valid = in_front
    if not np.any(valid):
        return valid
    x = Xc[valid, 0] / z[valid]
    y = Xc[valid, 1] / z[valid]
    u = K[0, 0] * x + K[0, 2]
    v = K[1, 1] * y + K[1, 2]
    inside = (u >= 0) & (u < float(width)) & (v >= 0) & (v < float(height))
    out = np.zeros_like(valid)
    out[valid] = inside
    return out
