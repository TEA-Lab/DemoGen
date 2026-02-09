#!/usr/bin/env python3
"""一键可视化生成数据集（点云 / endpose / joint_action）。

使用方法：
    1) 修改下方 DATASET_DIR 为合成数据集的绝对路径，或用环境变量覆盖。
    2) 运行：python tools/auto_visualize_dataset.py

本脚本会：
    - 随机抽取至多 20 条 episode（默认 10，可通过环境变量覆盖）
    - 生成点云视频
    - 生成 endpose 轨迹对比 GIF（源 vs 合成）
    - 生成 joint_action 误差直方图（按帧）

输出路径：
    <DATASET_DIR>/visualizations/
        ├── pointcloud/
        ├── endpose/
        └── joint_action/
"""

from __future__ import annotations

import glob
import os
import shutil
import random
import re
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import yaml

# ======= USER CONFIG =======
# Only edit this path for your dataset (or override via env)
DATASET_DIR = os.getenv(
    "AUTO_VIS_DATASET",
    "/home/liaohaoran/code/DemoGen/data/datasets/generated/beat_block_hammer_loop_1_train_1_episodes",
)

# Optional overrides (leave as None to auto-detect from config)
DEMOGEN_CONFIG: Optional[str] = os.getenv("AUTO_VIS_CONFIG") or None
SOURCE_H5: Optional[str] = os.getenv("AUTO_VIS_SOURCE_H5") or None
SOURCE_ROOT: Optional[str] = os.getenv("AUTO_VIS_SOURCE_ROOT") or None

# Sampling + metrics config
NUM_SAMPLES = int(os.getenv("AUTO_VIS_MAX_SAMPLES", "10"))
NUM_SAMPLES = max(1, min(NUM_SAMPLES, 20))
EPISODE_LIST_RAW = os.getenv("AUTO_VIS_EPISODES", "").strip()
RANDOM_SEED: Optional[int] = (
    int(os.getenv("AUTO_VIS_SEED")) if os.getenv("AUTO_VIS_SEED") else None
)
DIMS = "right7"
SEGMENTS = ["skill1"]
THR = 0.15
CAMERA_NAME = "head_camera"
FPS = 6
POINT_SIZE = 5
# endpose overlay settings
OVERLAP_L2_THRESH = 0.001
FADE_WINDOW = 25
MIN_ALPHA = 0.35
# ===========================

THIS_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, os.pardir, os.pardir))
SRC_ROOT = os.path.join(REPO_ROOT, "demo-generation")
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

from utils.pcd import pcd_utils
from tools import compare_vector_to_source as cmp


def _ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def _list_episode_paths(ep_dir: str) -> List[str]:
    paths = sorted(glob.glob(os.path.join(ep_dir, "episode*.hdf5")))
    if not paths:
        raise FileNotFoundError(f"No episode*.hdf5 found under {ep_dir}")
    return paths


def _pick_random(paths: Sequence[str], k: int, seed: Optional[int]) -> List[str]:
    if not paths:
        return []
    k = min(int(k), len(paths))
    rng = random.Random(seed if seed is not None else time.time())
    return rng.sample(list(paths), k)


def _parse_episode_list(raw: str, all_paths: Sequence[str]) -> List[str]:
    if not raw:
        return []
    tokens = [t.strip() for t in raw.replace(";", ",").split(",") if t.strip()]
    if not tokens:
        return []
    out = []
    by_name = {os.path.basename(p): p for p in all_paths}
    for t in tokens:
        if t.isdigit():
            name = f"episode{int(t)}.hdf5"
            if name in by_name:
                out.append(by_name[name])
        else:
            if t in by_name:
                out.append(by_name[t])
    # de-duplicate while preserving order
    seen = set()
    uniq = []
    for p in out:
        if p in seen:
            continue
        seen.add(p)
        uniq.append(p)
    return uniq


def _dataset_candidates(dataset_dir: str) -> List[str]:
    name = os.path.basename(dataset_dir.rstrip("/"))
    if name.endswith("_episodes"):
        name = name[: -len("_episodes")]
    candidates = [name]
    for split in ["_test_", "_train_", "_val_", "_valid_", "_eval_"]:
        if split in name:
            candidates.append(name.split(split)[0])
    # also try trimming trailing numeric suffixes
    m = re.match(r"(.*)_\d+$", name)
    if m:
        candidates.append(m.group(1))
    # de-duplicate
    out = []
    for c in candidates:
        if c and c not in out:
            out.append(c)
    return out


def _auto_find_config(dataset_dir: str) -> Optional[str]:
    cfg_dir = os.path.join(REPO_ROOT, "demo-generation", "config")
    if not os.path.isdir(cfg_dir):
        return None
    candidates = _dataset_candidates(dataset_dir)
    yaml_paths = sorted(glob.glob(os.path.join(str(cfg_dir), "*.yaml")))
    for yp in yaml_paths:
        try:
            with open(yp, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            source_name = str(cfg.get("source_name", "")).strip()
            if source_name and source_name in candidates:
                return yp
        except Exception:
            continue
    return None


def _resolve_config_and_source(dataset_dir: str) -> Tuple[str, str]:
    cfg_path = DEMOGEN_CONFIG or _auto_find_config(dataset_dir)
    if not cfg_path or not os.path.exists(cfg_path):
        raise FileNotFoundError("无法自动定位 demogen 配置，请手动设置 DEMOGEN_CONFIG。")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    source_path = SOURCE_H5 or cfg.get("source_path", None)
    if not source_path:
        raise KeyError("配置中缺少 source_path，请手动设置 SOURCE_H5。")
    return os.path.expanduser(cfg_path), os.path.expanduser(source_path)


def _resolve_source_for_episode(ep_path: str, default_source: str, source_root: Optional[str]) -> str:
    if not source_root:
        return default_source
    m = re.search(r"episode(\d+)\.hdf5$", os.path.basename(ep_path))
    if not m:
        return default_source
    idx = int(m.group(1))
    cand = os.path.join(source_root, f"episode{idx}.hdf5")
    return cand if os.path.exists(cand) else default_source


def _maybe_camera_params(f: h5py.File, camera: str, T: int):
    if "observation" not in f:
        return None
    obs_grp = f["observation"]
    if camera not in obs_grp:
        return None
    cam_grp = obs_grp[camera]
    if "intrinsic_cv" not in cam_grp or "extrinsic_cv" not in cam_grp:
        return None
    K = cam_grp["intrinsic_cv"][()]
    E = cam_grp["extrinsic_cv"][()]
    width = 320
    height = 240
    if "depth" in cam_grp and cam_grp["depth"].ndim >= 3:
        _, h, w = cam_grp["depth"].shape[:3]
        height = int(h)
        width = int(w)
    params = []
    for t in range(T):
        Ki = K[min(t, K.shape[0] - 1)] if K.ndim == 3 else K
        Ei = E[min(t, E.shape[0] - 1)] if E.ndim == 3 else E
        params.append((Ki, Ei, width, height))
    return params


def _visualize_pointcloud(h5_path: str, out_dir: str, camera: str):
    with h5py.File(h5_path, "r") as f:
        if "pointcloud" in f:
            pc = f["pointcloud"][()]
        elif "point_cloud" in f:
            pc = f["point_cloud"][()]
        else:
            raise KeyError(f"{h5_path} missing pointcloud/point_cloud dataset")
        T = pc.shape[0]
        cam_params = _maybe_camera_params(f, camera, T)
    out_path = os.path.join(out_dir, os.path.basename(h5_path).replace(".hdf5", ".mp4"))
    pcd_utils.point_cloud_to_video(list(pc), out_path, camera_params=cam_params)
    return out_path


def _load_endpose_xyz(h5_path: str) -> np.ndarray:
    with h5py.File(h5_path, "r") as f:
        if "endpose" not in f:
            raise KeyError(f"{h5_path} missing endpose")
        endpose = np.asarray(f["endpose"][...])
    return endpose[:, 7:10]


def _render_endpose_gif(
    source_h5: str,
    synth_h5: str,
    out_path: str,
    camera: str,
    fps: int,
    point_size: int,
    overlap_l2_thresh: float = OVERLAP_L2_THRESH,
    fade_window: int = FADE_WINDOW,
    min_alpha: float = MIN_ALPHA,
):
    try:
        import cv2
        import imageio
    except Exception as e:
        print(f"[警告] 缺少可视化依赖（cv2/imageio），跳过 endpose: {e}")
        return None

    source_endpose = _load_endpose_xyz(source_h5)
    synth_endpose = _load_endpose_xyz(synth_h5)
    num_frames = min(len(source_endpose), len(synth_endpose))

    with h5py.File(source_h5, "r") as f:
        cam_params = _maybe_camera_params(f, camera, num_frames)

    if not cam_params:
        # Fallback to fixed 320x240 with identity camera
        K = np.array([[300.0, 0, 160.0], [0, 300.0, 120.0], [0, 0, 1.0]], dtype=np.float64)
        E = np.eye(4, dtype=np.float64)
        cam_params = [(K, E, 320, 240)] * num_frames

    # Build frames as colored point clouds of trajectories
    frames = []
    for t in range(num_frames):
        src_pts = source_endpose[: t + 1]
        syn_pts = synth_endpose[: t + 1]
        time_idx = np.arange(t + 1)

        dists = np.linalg.norm(src_pts - syn_pts, axis=1)
        overlap_mask = dists < overlap_l2_thresh

        overlap_pts = src_pts[overlap_mask]
        overlap_time = time_idx[overlap_mask]
        overlap_rgb = np.tile([90, 0, 140], (len(overlap_pts), 1))  # deep purple (RGB)

        src_pts = src_pts[~overlap_mask]
        syn_pts = syn_pts[~overlap_mask]
        src_time = time_idx[~overlap_mask]
        syn_time = time_idx[~overlap_mask]
        src_rgb = np.tile([70, 120, 230], (len(src_pts), 1))  # medium blue (RGB)
        syn_rgb = np.tile([255, 0, 0], (len(syn_pts), 1))     # red (RGB)

        pts = np.vstack([src_pts, syn_pts, overlap_pts])
        rgb = np.vstack([src_rgb, syn_rgb, overlap_rgb]).astype(np.float32)
        times = np.concatenate([src_time, syn_time, overlap_time], axis=0).astype(np.float32)
        frames.append(np.hstack([pts, rgb, times.reshape(-1, 1)]))

    # Render
    _, _, W, H = cam_params[0]
    W, H = int(W), int(H)
    gif_frames = []
    for i, (pcd, (K, E, _, _)) in enumerate(zip(frames, cam_params)):
        img = np.full((H, W, 3), 255, dtype=np.uint8)
        xyz = pcd[:, :3]
        rgb = pcd[:, 3:6]
        time_idx = pcd[:, 6] if pcd.shape[1] >= 7 else None
        ones = np.ones((xyz.shape[0], 1))
        X_world = np.hstack([xyz, ones])
        E = np.array(E, dtype=np.float64)
        X_cam = (E @ X_world.T).T
        z = X_cam[:, 2]
        valid = z > 1e-6
        if np.any(valid):
            X_cam = X_cam[valid]
            rgb_valid = rgb[valid]
            z_valid = z[valid]
            u = (K[0, 0] * X_cam[:, 0] / z_valid) + K[0, 2]
            v = (K[1, 1] * X_cam[:, 1] / z_valid) + K[1, 2]
            u = u.astype(int)
            v = v.astype(int)

            if time_idx is not None:
                time_valid = time_idx[valid]
                order = np.lexsort((-z_valid, time_valid))
            else:
                order = np.argsort(z_valid)[::-1]

            for idx_draw, (pt_u, pt_v, c) in enumerate(zip(u[order], v[order], rgb_valid[order])):
                if time_idx is not None:
                    age = int(i) - int(time_valid[order][idx_draw])
                    if age <= fade_window:
                        alpha = max(min_alpha, 1.0 - (age / max(float(fade_window), 1.0)))
                    else:
                        alpha = min_alpha
                    c = alpha * c + (1.0 - alpha) * 255.0

                color_bgr = (int(c[2]), int(c[1]), int(c[0]))
                cv2.circle(img, (pt_u, pt_v), point_size, color_bgr, -1)
        cv2.putText(
            img,
            f"Frame: {i}",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.6, W / 600.0),
            (0, 0, 0),
            max(1, int(W / 400.0)),
            cv2.LINE_AA,
        )
        # Legend with updated colors (BGR)
        cv2.putText(img, "Source (Blue)", (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 120, 70), 1, cv2.LINE_AA)
        cv2.putText(img, "Synth (Red)", (15, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(img, "Overlap (Purple)", (15, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 0, 90), 1, cv2.LINE_AA)
        gif_frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    gif_path = out_path
    try:
        imageio.mimsave(gif_path, gif_frames, fps=fps, loop=0)
    except Exception:
        pass
    return gif_path


def _compare_joint_action(source_h5: str, episode_path: str, segments: Sequence[cmp.Segment], dims: str, thr: float):
    src_vec = cmp._read_vec(source_h5)
    gen_vec = cmp._read_vec(episode_path)
    T = min(src_vec.shape[0], gen_vec.shape[0])
    D = min(src_vec.shape[1], gen_vec.shape[1])
    src = src_vec[:T, :D]
    gen = gen_vec[:T, :D]
    src_sel, sel_idx = cmp._select_dims(src, dims=dims)
    gen_sel, _ = cmp._select_dims(gen, dims=dims)
    results: Dict[str, Dict[str, float]] = {}
    for seg in segments:
        st = max(0, int(seg.start))
        ed = min(T, int(seg.end))
        if ed <= st:
            continue
        a = gen_sel[st:ed]
        b = src_sel[st:ed]
        metrics = cmp._metrics(a, b, thr=thr)
        worst, (tt, jj) = cmp._worst_abs(a, b)
        orig_dim = sel_idx[jj] if 0 <= jj < len(sel_idx) else jj
        metrics.update(
            {
                "segment_start": st,
                "segment_end": ed,
                "max_abs_location_frame": st + tt,
                "max_abs_location_dim": int(orig_dim),
                "max_abs": worst,
            }
        )
        results[seg.name] = metrics
    return results


def _save_joint_action_histogram(source_h5: str, episode_path: str, out_path: str, dims: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    src_vec = cmp._read_vec(source_h5)
    gen_vec = cmp._read_vec(episode_path)
    T = min(src_vec.shape[0], gen_vec.shape[0])
    D = min(src_vec.shape[1], gen_vec.shape[1])
    src = src_vec[:T, :D]
    gen = gen_vec[:T, :D]
    src_sel, _ = cmp._select_dims(src, dims=dims)
    gen_sel, _ = cmp._select_dims(gen, dims=dims)

    # 每帧 L2 误差
    l2_error = np.linalg.norm(src_sel - gen_sel, axis=1)
    frames = np.arange(T)

    plt.figure(figsize=(12, 6))
    plt.bar(frames, l2_error, alpha=0.7)
    plt.title("Joint Action Error Histogram (per-frame L2)")
    plt.xlabel("Frame Index")
    plt.ylabel("L2 Error")
    plt.grid(True, axis="y")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    return out_path


def main() -> int:
    dataset_dir = os.path.expanduser(DATASET_DIR)
    if not os.path.isdir(dataset_dir):
        raise FileNotFoundError(f"数据集目录不存在: {dataset_dir}")

    cfg_path, source_h5 = _resolve_config_and_source(dataset_dir)
    print(f"【配置】{cfg_path}")
    if SOURCE_ROOT:
        print(f"【源数据根目录】{SOURCE_ROOT}")
    else:
        print(f"【源数据】{source_h5}")
    all_paths = _list_episode_paths(dataset_dir)
    forced_paths = _parse_episode_list(EPISODE_LIST_RAW, all_paths)
    remain = max(0, NUM_SAMPLES - len(forced_paths))
    pool = [p for p in all_paths if p not in forced_paths]
    sample_paths = forced_paths + _pick_random(pool, remain, RANDOM_SEED)
    if forced_paths:
        print(f"【抽样】指定 {len(forced_paths)} 条 episode：{[os.path.basename(p) for p in forced_paths]}")
    print(f"【抽样】随机选择 {len(sample_paths) - len(forced_paths)} 条 episode")

    out_root = os.path.join(dataset_dir, "visualizations")
    if os.path.isdir(out_root):
        print(f"【清理】删除旧可视化目录：{out_root}")
        shutil.rmtree(out_root, ignore_errors=True)
    out_root = _ensure_dir(out_root)
    out_pc = _ensure_dir(os.path.join(out_root, "pointcloud"))
    out_endpose = _ensure_dir(os.path.join(out_root, "endpose"))
    out_joint = _ensure_dir(os.path.join(out_root, "joint_action"))

    segments = cmp._load_segments_from_config(cfg_path)
    # filter segments if specified
    if SEGMENTS:
        want = {s.strip() for s in SEGMENTS if s.strip()}
        segments = [s for s in segments if s.name in want]

    for ep_path in sample_paths:
        ep_name = os.path.basename(ep_path)
        print(f"\n【Episode】{ep_name}")

        # pointcloud
        try:
            pc_path = _visualize_pointcloud(ep_path, out_pc, CAMERA_NAME)
            print(f"  点云视频：{pc_path}")
        except Exception as e:
            print(f"  [警告] 点云可视化失败：{e}")

        # endpose
        try:
            ep_source_h5 = _resolve_source_for_episode(ep_path, source_h5, SOURCE_ROOT)
            endpose_out = os.path.join(out_endpose, ep_name.replace(".hdf5", ".gif"))
            gif_path = _render_endpose_gif(
                ep_source_h5,
                ep_path,
                endpose_out,
                CAMERA_NAME,
                FPS,
                POINT_SIZE,
                overlap_l2_thresh=OVERLAP_L2_THRESH,
                fade_window=FADE_WINDOW,
                min_alpha=MIN_ALPHA,
            )
            if gif_path:
                print(f"  endpose GIF：{gif_path}")
        except Exception as e:
            print(f"  [警告] endpose 可视化失败：{e}")

        # joint_action metrics
        try:
            ep_source_h5 = _resolve_source_for_episode(ep_path, source_h5, SOURCE_ROOT)
            print(f"  源数据：{ep_source_h5}")
            hist_out = os.path.join(out_joint, ep_name.replace(".hdf5", ".png"))
            _save_joint_action_histogram(ep_source_h5, ep_path, hist_out, DIMS)
            print(f"  joint_action 直方图：{hist_out}")
        except Exception as e:
            print(f"  [警告] joint_action 直方图失败：{e}")

    print(f"\n【完成】输出目录：{out_root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
