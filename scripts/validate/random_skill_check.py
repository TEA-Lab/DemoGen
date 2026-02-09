#!/usr/bin/env python3
"""Randomly sample generated RoboTwin-style episodes for visual and joint_action sanity.

For each sampled episode, this script:
    1) Renders a video using DemoGen's point-cloud visualization helper.
    2) Compares the skill segment's joint_action/vector against the original source episode.

Example:
    python tools/random_skill_check.py \
        --generated-dir data/datasets/generated/beat_block_hammer_loop_1_test_100_episodes \
        --source-dir /home/liaohaoran/code/RoboTwin/data/beat_block_hammer_loop/loop1-8-all/data \
        --num-samples 10 \
        --output-dir outputs/random_checks/beat_block_hammer_loop_1_test_100_episodes
"""

from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import dataclass, asdict
from typing import List, Optional, Sequence, Tuple

import h5py
import numpy as np


# Allow running as a standalone script without installing the package.
try:  # pragma: no cover - sys.path guard
    import sys
    from pathlib import Path

    _THIS_DIR = Path(__file__).resolve().parent
    _REPO_ROOT = _THIS_DIR.parent.parent
    _SRC_ROOT = _REPO_ROOT / "demo-generation"
    if str(_SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(_SRC_ROOT))
except Exception:  # pragma: no cover
    pass

from demogen import DemoGen


def _read_attr_int(attrs, key: str, default: int = -1) -> int:
    if key not in attrs:
        return int(default)
    try:
        return int(attrs[key])
    except Exception:
        try:
            return int(np.asarray(attrs[key]).item())
        except Exception:
            return int(default)


def _read_attr_array(attrs, key: str) -> Optional[np.ndarray]:
    if key not in attrs:
        return None
    try:
        return np.asarray(attrs[key])
    except Exception:
        return None


def _ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def _list_episode_files(directory: str) -> List[str]:
    directory = os.path.expanduser(directory)
    if not os.path.isdir(directory):
        raise FileNotFoundError(f"episodes_dir not found: {directory}")
    paths = [os.path.join(directory, fn) for fn in os.listdir(directory) if fn.startswith("episode") and fn.endswith(".hdf5")]
    if not paths:
        raise FileNotFoundError(f"No episode*.hdf5 under {directory}")
    return sorted(paths)


def _camera_params_from_h5(f: h5py.File, T: int) -> Optional[List[Tuple[np.ndarray, np.ndarray, int, int]]]:
    try:
        head = f["observation"]["head_camera"]
        intr = np.asarray(head["intrinsic_cv"])  # (T,3,3)
        extr = np.asarray(head["extrinsic_cv"])  # (T,3,4)
        depth = head["depth"]
        height = int(depth.shape[1]) if depth.ndim >= 2 else 240
        width = int(depth.shape[2]) if depth.ndim >= 3 else 320
        if intr.shape[0] != T or extr.shape[0] != T:
            return None
        camera_params: List[Tuple[np.ndarray, np.ndarray, int, int]] = []
        for i in range(T):
            camera_params.append((intr[i], extr[i], width, height))
        return camera_params
    except Exception:
        return None


def _load_joint_action(path: str) -> np.ndarray:
    with h5py.File(path, "r") as f:
        if "joint_action" not in f or "vector" not in f["joint_action"]:
            raise KeyError(f"joint_action/vector missing in {path}")
        return np.asarray(f["joint_action"]["vector"])  # (T,14)


@dataclass
class EpisodeCheckResult:
    episode_name: str
    source_episode: str
    skill_range: Tuple[int, int]
    frames_used: int
    rmse_left: float
    maxabs_left: float
    rmse_right: float
    maxabs_right: float


def _skill_slice(start: int, end: int, total: int) -> slice:
    if start < 0:
        start = 0
    if end <= start or end > total:
        end = total
    return slice(start, end)


def _rmse_and_max(diff: np.ndarray) -> Tuple[float, float]:
    if diff.size == 0:
        return float("nan"), float("nan")
    diff = diff.astype(np.float64)
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    maxabs = float(np.max(np.abs(diff)))
    return rmse, maxabs


def process_episode(
    gen_path: str,
    source_dir: str,
    output_dir: Optional[str],
    render_video: bool = True,
) -> EpisodeCheckResult:
    gen_path = os.path.abspath(gen_path)
    with h5py.File(gen_path, "r") as gf:
        T = int(gf["joint_action"]["vector"].shape[0])
        skill_1 = _read_attr_int(gf.attrs, "demogen_skill_1_frame", 0)
        motion_2 = _read_attr_int(gf.attrs, "demogen_motion_2_frame", T)
        source_idx = _read_attr_int(gf.attrs, "demogen_source_demo_idx", -1)
        skill_slice = _skill_slice(skill_1, motion_2, T)
        gen_vec = np.asarray(gf["joint_action"]["vector"][skill_slice])
        pcd = np.asarray(gf["pointcloud"][...])
        camera_params = _camera_params_from_h5(gf, pcd.shape[0])

    if source_idx < 0:
        raise ValueError(f"demogen_source_demo_idx missing for {gen_path}")
    source_path = os.path.join(os.path.abspath(source_dir), f"episode{source_idx}.hdf5")
    if not os.path.exists(source_path):
        raise FileNotFoundError(f"Source episode not found: {source_path}")
    src_vec = _load_joint_action(source_path)[skill_slice]
    frames_used = int(min(gen_vec.shape[0], src_vec.shape[0]))
    if frames_used == 0:
        raise ValueError(f"Skill slice empty for {os.path.basename(gen_path)}")
    gen_slice = gen_vec[:frames_used]
    src_slice = src_vec[:frames_used]
    diff = gen_slice - src_slice
    diff_left = diff[:, :7]
    diff_right = diff[:, 7:14]
    rmse_left, max_left = _rmse_and_max(diff_left)
    rmse_right, max_right = _rmse_and_max(diff_right)

    if render_video and output_dir:
        vid_dir = _ensure_dir(output_dir)
        vid_path = os.path.join(vid_dir, f"{os.path.basename(gen_path).replace('.hdf5', '.mp4')}")
        DemoGen.point_cloud_to_video(list(pcd), vid_path, fps=12, camera_params=camera_params)

    return EpisodeCheckResult(
        episode_name=os.path.basename(gen_path),
        source_episode=os.path.basename(source_path),
        skill_range=(skill_slice.start, skill_slice.stop),
        frames_used=frames_used,
        rmse_left=rmse_left,
        maxabs_left=max_left,
        rmse_right=rmse_right,
        maxabs_right=max_right,
    )


def summarize_results(results: Sequence[EpisodeCheckResult]) -> dict:
    if not results:
        return {}
    arr = {
        "rmse_left": [r.rmse_left for r in results],
        "maxabs_left": [r.maxabs_left for r in results],
        "rmse_right": [r.rmse_right for r in results],
        "maxabs_right": [r.maxabs_right for r in results],
    }
    summary = {}
    for key, vals in arr.items():
        vals = np.asarray(vals, dtype=np.float64)
        summary[key] = {
            "mean": float(np.nanmean(vals)),
            "max": float(np.nanmax(vals)),
            "min": float(np.nanmin(vals)),
        }
    summary["frames_used_mean"] = float(np.mean([r.frames_used for r in results]))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Randomly visualize and validate generated RoboTwin-style episodes.")
    parser.add_argument("--generated-dir", required=True, help="Directory containing generated episode*.hdf5 files")
    parser.add_argument("--source-dir", required=True, help="Directory containing source episode*.hdf5 files")
    parser.add_argument("--num-samples", type=int, default=10, help="Number of episodes to sample")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--output-dir", default=None, help="Where to store rendered videos")
    parser.add_argument("--no-video", action="store_true", help="Skip visualization step")
    parser.add_argument("--summary-json", default=None, help="Optional path to store JSON results")
    args = parser.parse_args()

    paths = _list_episode_files(args.generated_dir)
    random.seed(args.seed)
    num = min(max(1, int(args.num_samples)), len(paths))
    sampled = random.sample(paths, num)
    print(f"Sampling {num} / {len(paths)} episodes from {args.generated_dir}")

    output_dir = None if args.no_video else (args.output_dir or os.path.join(os.path.abspath(args.generated_dir), "vis"))
    if output_dir:
        _ensure_dir(output_dir)

    results: List[EpisodeCheckResult] = []
    for path in sampled:
        print(f"Processing {os.path.basename(path)} ...", flush=True)
        res = process_episode(path, args.source_dir, output_dir, render_video=not args.no_video)
        results.append(res)
        print(
            f"  skill frames {res.skill_range[0]}:{res.skill_range[1]} (len={res.frames_used}) | "
            f"rmse_left={res.rmse_left:.6f} max_left={res.maxabs_left:.6f} | "
            f"rmse_right={res.rmse_right:.6f} max_right={res.maxabs_right:.6f}"
        )

    summary = summarize_results(results)
    print("\nSummary stats:")
    for key, stats in summary.items():
        if isinstance(stats, dict):
            print(f"  {key}: mean={stats['mean']:.6f} min={stats['min']:.6f} max={stats['max']:.6f}")
        else:
            print(f"  {key}: {stats}")

    if args.summary_json:
        payload = {
            "results": [asdict(r) for r in results],
            "summary": summary,
            "generated_dir": os.path.abspath(args.generated_dir),
            "source_dir": os.path.abspath(args.source_dir),
        }
        json_path = os.path.abspath(args.summary_json)
        _ensure_dir(os.path.dirname(json_path))
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved summary to {json_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())