#!/usr/bin/env python3
"""Report joint_action/vector distribution and per-step jumps for RoboTwin-style HDF5.

This is a lightweight debugging tool to understand why deployment becomes unstable
("抽风") after synthesizing joint_action/vector via IK.

It prints:
- basic stats per dimension (min/max/mean/std)
- per-step jump stats (abs diff between consecutive frames): p50/p95/max
- a simple 2π-wrap suspicion score (how often a jump is near 2π)

Optionally compares two episodes and prints delta stats.

Usage:
    python DemoGen/demo-generation/tools/h5_joint_action_report.py --h5 /abs/path/episode0.hdf5
    python DemoGen/demo-generation/tools/h5_joint_action_report.py --h5 /abs/src.hdf5 --h5_b /abs/synth.hdf5

Notes:
- No plotting, no heavy deps; just numpy + h5py.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

try:
    import h5py
except Exception as e:
    raise RuntimeError("h5py is required") from e


def _p(a: np.ndarray, q: float) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return float("nan")
    return float(np.percentile(a, q))


def _summ(name: str, a: np.ndarray) -> str:
    a = np.asarray(a, dtype=np.float64)
    if a.size == 0:
        return f"{name}: empty"
    return (
        f"{name}: min={np.nanmin(a):.4g} p50={_p(a,50):.4g} p95={_p(a,95):.4g} max={np.nanmax(a):.4g} "
        f"mean={np.nanmean(a):.4g} std={np.nanstd(a):.4g}"
    )


@dataclass
class VecReport:
    vec: np.ndarray
    per_dim_min: np.ndarray
    per_dim_max: np.ndarray
    per_dim_mean: np.ndarray
    per_dim_std: np.ndarray
    jump_p50: np.ndarray
    jump_p95: np.ndarray
    jump_max: np.ndarray
    wrap2pi_rate: np.ndarray


def load_vector(h5_path: str) -> np.ndarray:
    with h5py.File(h5_path, "r") as f:
        if "joint_action" not in f or "vector" not in f["joint_action"]:
            raise KeyError(f"missing joint_action/vector in {h5_path}")
        v = np.asarray(f["joint_action"]["vector"], dtype=np.float64)
    if v.ndim != 2:
        raise ValueError(f"unexpected joint_action/vector shape {v.shape} in {h5_path}")
    return v


def report_vector(vec: np.ndarray) -> VecReport:
    vec = np.asarray(vec, dtype=np.float64)
    T, D = vec.shape

    per_dim_min = np.nanmin(vec, axis=0)
    per_dim_max = np.nanmax(vec, axis=0)
    per_dim_mean = np.nanmean(vec, axis=0)
    per_dim_std = np.nanstd(vec, axis=0)

    if T >= 2:
        dv = np.abs(vec[1:] - vec[:-1])  # (T-1, D)
    else:
        dv = np.zeros((0, D), dtype=np.float64)

    jump_p50 = np.nanpercentile(dv, 50, axis=0) if dv.size else np.zeros((D,), dtype=np.float64)
    jump_p95 = np.nanpercentile(dv, 95, axis=0) if dv.size else np.zeros((D,), dtype=np.float64)
    jump_max = np.nanmax(dv, axis=0) if dv.size else np.zeros((D,), dtype=np.float64)

    # Heuristic: if abs jump is frequently close to 2π, it hints wrap discontinuities.
    two_pi = 2.0 * np.pi
    if dv.size:
        wrap2pi_rate = np.mean(np.abs(dv - two_pi) < 0.25, axis=0)  # within 0.25 rad of 2π
    else:
        wrap2pi_rate = np.zeros((D,), dtype=np.float64)

    return VecReport(
        vec=vec,
        per_dim_min=per_dim_min,
        per_dim_max=per_dim_max,
        per_dim_mean=per_dim_mean,
        per_dim_std=per_dim_std,
        jump_p50=jump_p50,
        jump_p95=jump_p95,
        jump_max=jump_max,
        wrap2pi_rate=wrap2pi_rate,
    )


def print_report(tag: str, rep: VecReport):
    vec = rep.vec
    T, D = vec.shape
    print(f"== {tag} ==")
    print(f"shape: T={T}, D={D}")

    print("-- value stats (per-dim) --")
    print(_summ("min", rep.per_dim_min))
    print(_summ("max", rep.per_dim_max))
    print(_summ("mean", rep.per_dim_mean))
    print(_summ("std", rep.per_dim_std))

    print("-- per-step abs jump stats (per-dim) --")
    print(_summ("jump_p50", rep.jump_p50))
    print(_summ("jump_p95", rep.jump_p95))
    print(_summ("jump_max", rep.jump_max))

    print("-- wrap(2pi) suspicion (per-dim) --")
    print(_summ("rate", rep.wrap2pi_rate))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5", required=True, help="source or single episode hdf5")
    ap.add_argument("--h5_b", default=None, help="optional: another hdf5 for comparison")
    args = ap.parse_args()

    a = load_vector(args.h5)
    ra = report_vector(a)
    print_report("A", ra)

    if args.h5_b:
        b = load_vector(args.h5_b)
        rb = report_vector(b)
        print_report("B", rb)

        # Compare on the overlap length
        T = min(a.shape[0], b.shape[0])
        a2 = a[:T]
        b2 = b[:T]
        d = b2 - a2
        dd = np.abs(d)
        print("== B - A (overlap) ==")
        print(f"overlap T={T}, D={a.shape[1]}")
        print(_summ("abs_delta_per_dim_mean", np.mean(dd, axis=0)))
        print(_summ("abs_delta_per_dim_max", np.max(dd, axis=0)))


if __name__ == "__main__":
    main()
