#!/usr/bin/env python3
"""Randomly sample generated DemoGen episodes for visualization and joint_action checks.

This helper performs two tasks for a selected subset of episodes:
  1. Render point cloud videos using DemoGen's built-in visualization util.
  2. Compare joint_action/vector segments against the source episode (skill segment by default).

Example:
    python scripts/validate/random_episode_quality_check.py \
    --episodes_dir data/datasets/generated/beat_block_hammer_loop_1_test_100_episodes \
    --source_h5 /home/liaohaoran/code/RoboTwin/data/.../episode0.hdf5 \
    --demogen_config demo-generation/config/beat_block_hammer_loop_1.yaml \
    --num_samples 10 --dims right7 --segments skill1 \
    --output_dir data/vis/random_checks/20260124
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
from datetime import datetime
from typing import Dict, List, Sequence, Tuple


# Ensure repo root (containing demo-generation modules) is on sys.path when invoked as a script.
THIS_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, os.pardir, os.pardir))
SRC_ROOT = os.path.join(REPO_ROOT, "demo-generation")
if SRC_ROOT not in sys.path:
    sys.path.insert(0, SRC_ROOT)

import h5py
import numpy as np

# Reuse DemoGen visualization + comparison helpers
from demogen import DemoGen
from tools import compare_vector_to_source as cmp


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes_dir", type=str, required=True, help="Folder with generated episode*.hdf5 files")
    ap.add_argument("--source_h5", type=str, required=True, help="Reference RoboTwin source episode (HDF5)")
    ap.add_argument("--demogen_config", type=str, required=True, help="Path to DemoGen config yaml (for parsing_frames)")
    ap.add_argument("--num_samples", type=int, default=10, help="How many episodes to sample")
    ap.add_argument("--seed", type=int, default=0, help="RNG seed for sampling")
    ap.add_argument("--segments", type=str, default="skill1", help="Comma separated segment names (e.g. 'skill1')")
    ap.add_argument("--dims", type=str, default="right7", help="Vector dims selector (all14|right7|right6|left7|left6)")
    ap.add_argument("--thr", type=float, default=0.15, help="Abs diff threshold for frac metric")
    ap.add_argument("--output_dir", type=str, required=True, help="Directory to save videos+JSON summary")
    ap.add_argument("--camera", type=str, default="head_camera", help="Camera name for projection (if data available)")
    ap.add_argument("--latest", action="store_true", help="Pick top-N latest episodes instead of random sampling")
    return ap.parse_args()


def _ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def _list_episode_paths(ep_dir: str) -> List[str]:
    paths = sorted(glob.glob(os.path.join(ep_dir, "episode*.hdf5")))
    if not paths:
        raise FileNotFoundError(f"No episode*.hdf5 found under {ep_dir}")
    return paths


def _select_samples(paths: Sequence[str], k: int, seed: int, latest: bool) -> List[str]:
    if latest:
        def _idx(p: str) -> int:
            import re
            m = re.search(r"episode(?:_)?(\d+)\.hdf5$", os.path.basename(p))
            return int(m.group(1)) if m else -1
        paths_sorted = sorted(paths, key=_idx, reverse=True)
        return paths_sorted[: min(k, len(paths_sorted))]
    rng = random.Random(seed)
    if k >= len(paths):
        return list(paths)
    return rng.sample(list(paths), k)


def _resolve_segments(config_path: str, segment_names: Sequence[str]) -> List[cmp.Segment]:
    segs = cmp._load_segments_from_config(config_path)
    wanted = {name.strip() for name in segment_names if name.strip()}
    if not wanted:
        return segs
    filtered = [s for s in segs if s.name in wanted]
    missing = wanted - {s.name for s in filtered}
    if missing:
        raise KeyError(f"Segments {sorted(missing)} not found in config {config_path}")
    return filtered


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


def _visualize_episode(h5_path: str, out_dir: str, camera: str) -> str:
    with h5py.File(h5_path, "r") as f:
        if "pointcloud" in f:
            pc = f["pointcloud"][()]
        elif "point_cloud" in f:
            pc = f["point_cloud"][()]
        else:
            raise KeyError(f"{h5_path} missing pointcloud/point_cloud dataset")
        T = pc.shape[0]
        cam_params = _maybe_camera_params(f, camera, T)
    video_path = os.path.join(out_dir, os.path.basename(h5_path).replace(".hdf5", ".mp4"))
    DemoGen.point_cloud_to_video(list(pc), video_path, camera_params=cam_params)
    return video_path


def _compare_episode(
    source_vec: np.ndarray,
    episode_path: str,
    segments: Sequence[cmp.Segment],
    dims: str,
    thr: float,
) -> Dict[str, Dict[str, float]]:
    gen_vec = cmp._read_vec(episode_path)
    T = min(source_vec.shape[0], gen_vec.shape[0])
    D = min(source_vec.shape[1], gen_vec.shape[1])
    src = source_vec[:T, :D]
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
        metrics.update({
            "segment_start": st,
            "segment_end": ed,
            "max_abs_location_frame": st + tt,
            "max_abs_location_dim": int(orig_dim),
            "max_abs": worst,
        })
        results[seg.name] = metrics
    return results


def main() -> int:
    args = _parse_args()
    episodes_dir = os.path.expanduser(args.episodes_dir)
    source_h5 = os.path.expanduser(args.source_h5)
    config_path = os.path.expanduser(args.demogen_config)
    output_dir = _ensure_dir(os.path.expanduser(args.output_dir))
    video_dir = _ensure_dir(os.path.join(output_dir, "videos"))

    all_paths = _list_episode_paths(episodes_dir)
    sample_paths = _select_samples(all_paths, args.num_samples, args.seed, args.latest)
    if not sample_paths:
        raise RuntimeError("No episodes selected for inspection")

    seg_names = [s.strip() for s in args.segments.split(",") if s.strip()]
    segments = _resolve_segments(config_path, seg_names)
    src_vec = cmp._read_vec(source_h5)

    summary = {
        "episodes_dir": episodes_dir,
        "source_h5": source_h5,
        "config": config_path,
        "dims": args.dims,
        "segments": seg_names,
        "threshold": args.thr,
        "timestamp": datetime.now().isoformat(),
        "samples": [],
    }

    for ep_path in sample_paths:
        print(f"[CHECK] {os.path.basename(ep_path)}")
        metrics = _compare_episode(src_vec, ep_path, segments, args.dims, args.thr)
        video_path = _visualize_episode(ep_path, video_dir, args.camera)
        summary["samples"].append({
            "episode": os.path.basename(ep_path),
            "video": os.path.relpath(video_path, output_dir),
            "metrics": metrics,
        })
        for seg_name, seg_metrics in metrics.items():
            rmse = seg_metrics.get("rmse", float("nan"))
            max_abs = seg_metrics.get("max_abs", float("nan"))
            print(f"  - {seg_name}: RMSE={rmse:.6f}, max_abs={max_abs:.6f}")

    summary_path = os.path.join(output_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Summary saved to {summary_path}")
    print(f"Videos saved under {video_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
