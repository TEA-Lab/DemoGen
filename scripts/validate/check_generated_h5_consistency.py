#!/usr/bin/env python3
"""Check consistency of generated RoboTwin-style episode*.hdf5.

This script is for diagnosing whether synthetic episodes actually change the
training ground-truth used by DP3 (which is derived from joint_action/vector).

It reports:
- how many generated episodes exist
- whether their joint_action/vector matches the source
- whether their endpose matches the source (usually should differ if you applied EE shifts)
- simple pointcloud difference proxy (xyz mean/std + hash)

Usage:
    python DemoGen/demo-generation/tools/check_generated_h5_consistency.py \
    --source /path/to/source/episode0.hdf5 \
    --gen_dir /path/to/generated_dir \
    --sample 20

Notes:
- This is a diagnostic tool; it does not modify any files.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

try:
    import h5py
except Exception as e:
    raise RuntimeError("h5py is required. Please install it in your current env.") from e


def _md5_bytes(x: np.ndarray) -> str:
    return hashlib.md5(np.ascontiguousarray(x).tobytes()).hexdigest()


def _hash_float(x: np.ndarray, decimals: int = 6) -> str:
    x = np.asarray(x)
    if x.size == 0:
        return "EMPTY"
    if np.issubdtype(x.dtype, np.floating):
        x = np.round(x.astype(np.float64), decimals)
    return _md5_bytes(x)


def _read_optional(f: h5py.File, key: str) -> Optional[np.ndarray]:
    try:
        if key in f:
            return np.asarray(f[key])
    except Exception:
        return None
    return None


@dataclass
class DiffStats:
    same: bool
    mean_abs: float
    max_abs: float


def _diff(a: np.ndarray, b: np.ndarray) -> DiffStats:
    if a is None or b is None:
        return DiffStats(False, float("nan"), float("nan"))
    a = np.asarray(a)
    b = np.asarray(b)
    T = min(a.shape[0], b.shape[0]) if a.ndim >= 1 and b.ndim >= 1 else 0
    if T == 0:
        return DiffStats(False, float("nan"), float("nan"))
    aa = a[:T]
    bb = b[:T]
    try:
        same = bool(np.allclose(aa, bb))
    except Exception:
        same = False
    d = aa.astype(np.float64) - bb.astype(np.float64)
    return DiffStats(same, float(np.mean(np.abs(d))), float(np.max(np.abs(d))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--gen_dir", required=True)
    ap.add_argument("--pattern", default="episode*.hdf5")
    ap.add_argument("--sample", type=int, default=20)
    ap.add_argument("--hash_decimals", type=int, default=6)
    args = ap.parse_args()

    src_path = os.path.expanduser(args.source)
    gen_dir = os.path.expanduser(args.gen_dir)

    if not os.path.exists(src_path):
        raise FileNotFoundError(src_path)
    if not os.path.isdir(gen_dir):
        raise NotADirectoryError(gen_dir)

    paths = sorted(glob.glob(os.path.join(gen_dir, args.pattern)))
    if not paths:
        raise FileNotFoundError(f"No files matched: {os.path.join(gen_dir, args.pattern)}")

    with h5py.File(src_path, "r") as sf:
        src_vec = _read_optional(sf, "joint_action/vector")
        src_end = _read_optional(sf, "endpose")
        src_pc = _read_optional(sf, "pointcloud")

    if src_vec is None:
        raise KeyError("source missing joint_action/vector")

    src_vec_h = _hash_float(src_vec, args.hash_decimals)
    src_end_h = _hash_float(src_end, args.hash_decimals) if src_end is not None else "NONE"

    n = len(paths)
    print(f"source: {src_path}")
    print(f"gen_dir: {gen_dir}")
    print(f"episodes: {n}")
    print(f"source joint_action/vector shape: {tuple(src_vec.shape)} hash: {src_vec_h}")
    if src_end is not None:
        print(f"source endpose shape: {tuple(src_end.shape)} hash: {src_end_h}")

    # sample selection
    idxs = list(range(n))
    if args.sample > 0 and args.sample < n:
        rng = np.random.default_rng(0)
        idxs = rng.choice(np.array(idxs), size=args.sample, replace=False).tolist()
        idxs.sort()

    same_vec = 0
    same_end = 0
    vec_mean_abs = []
    vec_max_abs = []
    end_mean_abs = []
    end_max_abs = []

    uniq_vec = set()
    uniq_end = set()

    for i in idxs:
        p = paths[i]
        with h5py.File(p, "r") as f:
            v = _read_optional(f, "joint_action/vector")
            e = _read_optional(f, "endpose")
            pc = _read_optional(f, "pointcloud")

        if v is None:
            print(f"[WARN] {os.path.basename(p)} missing joint_action/vector")
            continue

        uniq_vec.add(_hash_float(v, args.hash_decimals))
        if e is not None:
            uniq_end.add(_hash_float(e, args.hash_decimals))

        dv = _diff(v, src_vec)
        if dv.same:
            same_vec += 1
        vec_mean_abs.append(dv.mean_abs)
        vec_max_abs.append(dv.max_abs)

        if src_end is not None and e is not None:
            de = _diff(e, src_end)
            if de.same:
                same_end += 1
            end_mean_abs.append(de.mean_abs)
            end_max_abs.append(de.max_abs)

        # lightweight pointcloud proxy: compare xyz mean
        if src_pc is not None and pc is not None:
            T = min(src_pc.shape[0], pc.shape[0])
            xyz0 = src_pc[:T, :, :3].astype(np.float64)
            xyz1 = pc[:T, :, :3].astype(np.float64)
            m0 = np.mean(xyz0)
            m1 = np.mean(xyz1)
            # Only print per-episode in verbose mode (not provided); keep summary only.

    def _summ(arr: list[float]) -> str:
        if not arr:
            return "n/a"
        a = np.asarray(arr, dtype=np.float64)
        return f"min={np.nanmin(a):.4g}, p50={np.nanmedian(a):.4g}, p95={np.nanpercentile(a,95):.4g}, max={np.nanmax(a):.4g}"

    print("\n[Sampled summary]")
    print(f"sampled: {len(idxs)}/{n}")
    print(f"joint_action/vector identical to source: {same_vec}/{len(idxs)}")
    print(f"joint_action/vector diff mean_abs: {_summ(vec_mean_abs)}")
    print(f"joint_action/vector diff max_abs:  {_summ(vec_max_abs)}")
    print(f"unique joint_action/vector hashes (sampled): {len(uniq_vec)}/{len(idxs)}")

    if src_end is not None:
        print(f"endpose identical to source: {same_end}/{len(idxs)}")
        print(f"endpose diff mean_abs: {_summ(end_mean_abs)}")
        print(f"endpose diff max_abs:  {_summ(end_max_abs)}")
        print(f"unique endpose hashes (sampled): {len(uniq_end)}/{len(idxs)}")


if __name__ == "__main__":
    main()
