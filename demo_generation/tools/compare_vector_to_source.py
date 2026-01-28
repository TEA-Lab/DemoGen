#!/usr/bin/env python3
"""Compare generated joint_action/vector to source over specific time segments.

CPU-only (no torch).

Typical use (auto segments from demogen config parsing_frames):
  python tools/compare_vector_to_source.py \
    --source_h5 /path/to/source_episode0.hdf5 \
    --episodes_dir /path/to/generated_*_episodes \
    --demogen_config demo_generation/config/beat_block_hammer_loop_1.yaml \
    --max 5

It will compare (by default):
- motion1: [motion-1, skill-1)
- skill1 : [skill-1, motion-2)

Metrics per segment:
- rmse (overall)
- max_abs
- frac(|diff| > thr)

You can override segments manually with repeated --segment:
  --segment motion1 0 8 --segment skill1 8 33

Note: This script assumes source and generated episodes use the same indexing/time base.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import yaml


@dataclass
class Segment:
    name: str
    start: int
    end: int  # exclusive


def _read_vec(h5_path: str) -> np.ndarray:
    with h5py.File(h5_path, "r") as f:
        if "joint_action" in f and isinstance(f["joint_action"], h5py.Group) and "vector" in f["joint_action"]:
            return np.asarray(f["joint_action"]["vector"][...])
        # fallback (older layouts)
        if "joint_action/vector" in f:
            return np.asarray(f["joint_action/vector"][...])
        raise KeyError(f"missing joint_action/vector in {h5_path}")


def _read_attr_backend(h5_path: str) -> str:
    with h5py.File(h5_path, "r") as f:
        v = f.attrs.get("demogen_joint_action_synth_backend", None)
        if v is None:
            return ""
        try:
            if isinstance(v, (bytes, np.bytes_)):
                return v.decode("utf-8", errors="ignore")
        except Exception:
            pass
        try:
            return str(v)
        except Exception:
            return ""


def _ep_index(p: str) -> int:
    m = re.search(r"episode(?:_)?(\d+)\.hdf5$", os.path.basename(p))
    return int(m.group(1)) if m else -1


def _load_segments_from_config(cfg_path: str) -> List[Segment]:
    cfg_path = os.path.expanduser(cfg_path)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    pf = cfg.get("parsing_frames", None)
    if not isinstance(pf, dict):
        raise KeyError(f"parsing_frames not found in config: {cfg_path}")

    def _get_int(k: str) -> Optional[int]:
        v = pf.get(k, None)
        if v is None:
            return None
        return int(v)

    m1 = _get_int("motion-1")
    s1 = _get_int("skill-1")
    m2 = _get_int("motion-2")

    if m1 is None or s1 is None:
        raise KeyError(f"config parsing_frames missing motion-1/skill-1: {pf}")

    segs: List[Segment] = []
    segs.append(Segment("motion1", int(m1), int(s1)))
    if m2 is not None and int(m2) > int(s1):
        segs.append(Segment("skill1", int(s1), int(m2)))
    else:
        # fallback: skill1 until end
        segs.append(Segment("skill1", int(s1), 10**9))

    return segs


def _metrics(a: np.ndarray, b: np.ndarray, thr: float) -> Dict[str, float]:
    # a,b: (T,D)
    d = (a.astype(np.float64) - b.astype(np.float64)).reshape(-1)
    rmse = float(np.sqrt(np.mean(d * d))) if d.size else float("nan")
    max_abs = float(np.max(np.abs(d))) if d.size else float("nan")
    frac = float(np.mean(np.abs(d) > float(thr))) if d.size else float("nan")
    return {"rmse": rmse, "max_abs": max_abs, f"frac_abs_gt_{thr}": frac}


def _select_dims(vec: np.ndarray, dims: str) -> Tuple[np.ndarray, List[int]]:
    """Select columns from joint_action/vector.

    Args:
        vec: (T,D)
        dims:
          - all14: keep all dims
          - right7: right_arm(6)+right_gripper(1) => indices 7..13 (for RoboTwin layout)
          - right6: right_arm only => indices 7..12
          - left7: left_arm(6)+left_gripper(1) => indices 0..6
          - left6: left_arm only => indices 0..5
    Returns:
        (vec_selected, selected_indices)
    """
    v = np.asarray(vec)
    if v.ndim != 2:
        raise ValueError(f"vector must be 2D (T,D), got shape={v.shape}")
    D = int(v.shape[1])
    name = str(dims or 'all14').strip().lower()
    if name in ['all', 'all14', 'full', '14']:
        return v, list(range(D))

    # RoboTwin expected layout is 14D:
    # [left_arm(6), left_gripper(1), right_arm(6), right_gripper(1)]
    if D < 14:
        raise ValueError(f"dims='{name}' requires D>=14, got D={D}")

    if name in ['right7', 'r7']:
        idx = list(range(7, 14))
    elif name in ['right6', 'r6']:
        idx = list(range(7, 13))
    elif name in ['left7', 'l7']:
        idx = list(range(0, 7))
    elif name in ['left6', 'l6']:
        idx = list(range(0, 6))
    else:
        raise ValueError(f"unknown dims selector: {dims}")

    return v[:, idx], idx


def _worst_abs(a: np.ndarray, b: np.ndarray) -> Tuple[float, Tuple[int, int]]:
    """Return (max_abs, (t, d)) for |a-b| over a segment."""
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    if d.size == 0:
        return float('nan'), (0, 0)
    flat = int(np.argmax(d.reshape(-1)))
    t = flat // d.shape[1]
    j = flat % d.shape[1]
    return float(d[t, j]), (int(t), int(j))


def _ansi(color: str) -> str:
    if not sys.stdout.isatty() or os.environ.get("NO_COLOR"):
        return ""
    colors = {
        "reset": "\033[0m",
        "red": "\033[31m",
        "green": "\033[32m",
        "yellow": "\033[33m",
        "blue": "\033[34m",
        "cyan": "\033[36m",
        "dim": "\033[2m",
        "bold": "\033[1m",
    }
    return colors.get(color, "")


def _c(text: str, color: str) -> str:
    if not _ansi(color):
        return text
    return f"{_ansi(color)}{text}{_ansi('reset')}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source_h5", type=str, required=True)
    ap.add_argument("--episodes_dir", type=str, required=True)
    ap.add_argument("--max", type=int, default=5)
    ap.add_argument("--latest", action="store_true", help="select latest episodes by numeric index")
    ap.add_argument("--thr", type=float, default=0.15, help="abs diff threshold (radians) for frac metric")

    ap.add_argument(
        "--dims",
        type=str,
        default="all14",
        help="which vector dims to compare: all14|right7|right6|left7|left6 (default: all14)",
    )

    ap.add_argument(
        "--segments",
        type=str,
        default="motion1,skill1",
        help="comma-separated segment names to report (e.g., 'skill1')",
    )

    ap.add_argument(
        "--fail_max_abs",
        type=float,
        default=None,
        help="if set, exit with code 3 when any reported segment has max_abs > this threshold",
    )

    ap.add_argument(
        "--demogen_config",
        type=str,
        default=None,
        help="path to demo_generation/config/*.yaml; if set and --segment not provided, use parsing_frames",
    )
    ap.add_argument(
        "--segment",
        action="append",
        nargs=3,
        metavar=("NAME", "START", "END"),
        help="manual segment (end is exclusive). Can be repeated.",
    )

    args = ap.parse_args()

    src = os.path.expanduser(args.source_h5)
    ep_dir = os.path.expanduser(args.episodes_dir)

    src_vec = _read_vec(src)

    paths = sorted(glob.glob(os.path.join(ep_dir, "episode*.hdf5")))
    if not paths:
        print(f"No episode*.hdf5 found under: {ep_dir}")
        return 2

    if args.latest:
        paths = sorted(paths, key=_ep_index, reverse=True)

    # segments
    segs: List[Segment] = []
    if args.segment:
        for name, s, e in args.segment:
            segs.append(Segment(str(name), int(s), int(e)))
    else:
        if not args.demogen_config:
            raise SystemExit("Need --demogen_config or --segment")
        segs = _load_segments_from_config(args.demogen_config)

    n = min(int(args.max), len(paths))

    want = [s.strip() for s in str(args.segments).split(',') if s.strip()]
    want_set = set(want) if want else set()

    # aggregate: seg_name -> list of rmse
    agg: Dict[str, List[float]] = {s.name: [] for s in segs}

    for p in paths[:n]:
        gen_vec = _read_vec(p)
        backend = _read_attr_backend(p)

        # align length/dim
        T = min(src_vec.shape[0], gen_vec.shape[0])
        D = min(src_vec.shape[1], gen_vec.shape[1])
        src_v = src_vec[:T, :D]
        gen_v = gen_vec[:T, :D]

        # select dims
        try:
            src_sel, sel_idx = _select_dims(src_v, dims=str(args.dims))
            gen_sel, _ = _select_dims(gen_v, dims=str(args.dims))
        except Exception as e:
            raise SystemExit(f"Failed to select dims '{args.dims}' for {os.path.basename(p)}: {e}")

        head = f"文件 {os.path.basename(p)} | 后端 {backend or 'N/A'} | T={T} | 维度 {args.dims}"
        print(_c(head, "cyan"))
        any_fail = False
        for s in segs:
            if want_set and (s.name not in want_set):
                continue
            st = max(0, int(s.start))
            ed = min(T, int(s.end))
            if ed <= st:
                print(f"  {s.name}: empty ({st}:{ed})")
                continue
            a = gen_sel[st:ed]
            b = src_sel[st:ed]
            m = _metrics(a, b, thr=float(args.thr))
            agg[s.name].append(float(m["rmse"]))
            worst, (tt, jj) = _worst_abs(a, b)
            # map jj back to original vector dim index
            orig_j = sel_idx[jj] if (0 <= jj < len(sel_idx)) else jj
            seg_name = f"段 {s.name} [{st}:{ed})"
            worst_msg = f"最大误差={worst:.6f} (帧={st+tt}, 维度={orig_j})"
            rmse_msg = f"RMSE={m['rmse']:.6f}"
            frac_msg = f"超阈比例>|{args.thr}|={m[f'frac_abs_gt_{args.thr}']:.4f}"

            color = "green"
            if float(m["max_abs"]) > float(args.thr):
                color = "yellow"
            if args.fail_max_abs is not None and float(m["max_abs"]) > float(args.fail_max_abs):
                color = "red"
                any_fail = True

            print("  " + _c(f"{seg_name}  {rmse_msg}  {worst_msg}  {frac_msg}", color))
            if args.fail_max_abs is not None and float(m['max_abs']) > float(args.fail_max_abs):
                any_fail = True

        if any_fail:
            # keep printing other episodes, but will fail overall at end
            pass

    print(_c("\n汇总（RMSE）：", "blue"))
    for s in segs:
        if want_set and (s.name not in want_set):
            continue
        vals = np.asarray(agg.get(s.name, []), dtype=np.float64)
        if vals.size == 0:
            print("  " + _c(f"{s.name}: 无数据", "dim"))
        else:
            print(
                "  "
                + _c(
                    f"{s.name}: 平均={float(np.mean(vals)):.6f}  标准差={float(np.std(vals)):.6f}  最小={float(np.min(vals)):.6f}  最大={float(np.max(vals)):.6f}",
                    "dim",
                )
            )

    # Optional hard fail on max_abs
    if args.fail_max_abs is not None:
        # re-scan quickly for max_abs over requested segments/dims
        fail = False
        for p in paths[:n]:
            gen_vec = _read_vec(p)
            T = min(src_vec.shape[0], gen_vec.shape[0])
            D = min(src_vec.shape[1], gen_vec.shape[1])
            src_v = src_vec[:T, :D]
            gen_v = gen_vec[:T, :D]
            src_sel, _ = _select_dims(src_v, dims=str(args.dims))
            gen_sel, _ = _select_dims(gen_v, dims=str(args.dims))
            for s in segs:
                if want_set and (s.name not in want_set):
                    continue
                st = max(0, int(s.start))
                ed = min(T, int(s.end))
                if ed <= st:
                    continue
                m = _metrics(gen_sel[st:ed], src_sel[st:ed], thr=float(args.thr))
                if float(m['max_abs']) > float(args.fail_max_abs):
                    fail = True
                    break
            if fail:
                break
        if fail:
            return 3

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
