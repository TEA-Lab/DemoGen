#!/usr/bin/env python3
"""pcd_depth_consistency_report.py

更可读地量化：HDF5 episode 中 pointcloud 与 observation/<camera>/depth 的几何一致性。

核心指标（每帧）：
- N_total: pointcloud 点数
- N_in_fov: 投影到图像内且 z>0 的点数
- N_depth_valid: 对应像素处 depth>0 的点数
- abs_err(m): |z_cam - depth(m)| 的 mean/median/p90/p99/max
- inlier@2cm: |err|<0.02m 的比例（在 depth_valid 集合上）

注意：如果你的 pointcloud 是“裁剪+FPS 的稀疏点”（例如只保留 bbox 内，且点数固定 2048），
而 depth 是“整幅场景深度图”，那么两者不可能严格一致；误差主要反映“你是否在改 pointcloud 但没有重渲染 depth”。
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import h5py  # type: ignore
except Exception as e:  # pragma: no cover
    raise RuntimeError("h5py is required") from e


@dataclass
class FrameReport:
    frame: int
    n_total: int
    n_in_fov: int
    n_depth_valid: int
    depth_unit: str
    abs_mean: float
    abs_median: float
    abs_p90: float
    abs_p99: float
    abs_max: float
    signed_mean: float
    inlier_2cm: float


def _as_np(a):
    return np.asarray(a)


def _get_cam_group(f: h5py.File, cam: str) -> h5py.Group:
    if "observation" not in f:
        raise KeyError("missing group: observation")
    obs = f["observation"]
    if cam not in obs:
        raise KeyError(f"missing camera group: observation/{cam}")
    g = obs[cam]
    if not isinstance(g, h5py.Group):
        raise TypeError(f"observation/{cam} is not a group")
    return g


def _infer_depth_unit(depth: np.ndarray) -> Tuple[np.ndarray, str]:
    """Return depth_m and unit label.

    Heuristic:
      - if max(depth) > 20: treat as mm
      - else: treat as meters
    """
    d = depth.astype(np.float32)
    mx = float(np.nanmax(d)) if d.size else 0.0
    if mx > 20.0:
        return d / 1000.0, "mm"
    return d, "m"


def _project_points(
    xyz_world: np.ndarray,
    intrinsic_cv: np.ndarray,
    extrinsic_cv: np.ndarray,
    width: int,
    height: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project world xyz to pixel coords.

    Returns:
      u (float32), v (float32), z_cam (float32) with shape (N,)

    Convention:
      x_cam = extrinsic_cv @ [x_w, y_w, z_w, 1]
      then u = fx*x/z + cx, v = fy*y/z + cy
    """
    xyz = xyz_world.astype(np.float32)
    n = xyz.shape[0]
    ones = np.ones((n, 1), dtype=np.float32)
    Xw = np.concatenate([xyz, ones], axis=1)  # (N,4)

    E = intrinsic_cv.astype(np.float32)  # actually K? (3,3)
    # name confusion: in RoboTwin h5 it's intrinsic_cv (K) and extrinsic_cv (4,4)
    K = E
    T = extrinsic_cv.astype(np.float32)

    Xc = (T @ Xw.T).T  # (N,4)
    x = Xc[:, 0]
    y = Xc[:, 1]
    z = Xc[:, 2]

    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])

    eps = 1e-8
    invz = 1.0 / np.maximum(z, eps)
    u = fx * x * invz + cx
    v = fy * y * invz + cy

    return u.astype(np.float32), v.astype(np.float32), z.astype(np.float32)


def _stats_abs(err: np.ndarray) -> Tuple[float, float, float, float, float]:
    if err.size == 0:
        return (math.nan, math.nan, math.nan, math.nan, math.nan)
    a = np.abs(err)
    return (
        float(np.mean(a)),
        float(np.median(a)),
        float(np.quantile(a, 0.90)),
        float(np.quantile(a, 0.99)),
        float(np.max(a)),
    )


def _fmt(x: float) -> str:
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "nan"
    return f"{x:.4f}"


def report_episode(h5_path: str, cam: str, frames: List[int], max_points: Optional[int]) -> List[FrameReport]:
    out: List[FrameReport] = []
    with h5py.File(h5_path, "r") as f:
        pc = _as_np(f["pointcloud"])  # (T,N,6)
        g = _get_cam_group(f, cam)
        depth = _as_np(g["depth"])  # (T,H,W)
        K_all = _as_np(g["intrinsic_cv"])  # (T,3,3) or (3,3)
        T_all = _as_np(g["extrinsic_cv"])  # (T,4,4) or (4,4)

        H = int(depth.shape[1])
        W = int(depth.shape[2])

        for fi in frames:
            p = pc[fi]
            if max_points is not None and p.shape[0] > max_points:
                p = p[:max_points]

            xyz = p[:, :3]
            d = depth[fi]
            d_m, unit = _infer_depth_unit(d)

            K = K_all[fi] if K_all.ndim == 3 else K_all
            T = T_all[fi] if T_all.ndim == 3 else T_all

            u, v, zc = _project_points(xyz, K, T, W, H)

            in_front = zc > 0
            ui = np.floor(u + 0.5).astype(np.int32)
            vi = np.floor(v + 0.5).astype(np.int32)
            in_img = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
            ok = in_front & in_img

            if not np.any(ok):
                out.append(
                    FrameReport(
                        frame=fi,
                        n_total=int(p.shape[0]),
                        n_in_fov=0,
                        n_depth_valid=0,
                        depth_unit=unit,
                        abs_mean=math.nan,
                        abs_median=math.nan,
                        abs_p90=math.nan,
                        abs_p99=math.nan,
                        abs_max=math.nan,
                        signed_mean=math.nan,
                        inlier_2cm=math.nan,
                    )
                )
                continue

            ui_ok = ui[ok]
            vi_ok = vi[ok]
            z_ok = zc[ok]
            d_ok = d_m[vi_ok, ui_ok].astype(np.float32)

            depth_valid = d_ok > 0
            z_ok2 = z_ok[depth_valid]
            d_ok2 = d_ok[depth_valid]

            if z_ok2.size == 0:
                out.append(
                    FrameReport(
                        frame=fi,
                        n_total=int(p.shape[0]),
                        n_in_fov=int(np.sum(ok)),
                        n_depth_valid=0,
                        depth_unit=unit,
                        abs_mean=math.nan,
                        abs_median=math.nan,
                        abs_p90=math.nan,
                        abs_p99=math.nan,
                        abs_max=math.nan,
                        signed_mean=math.nan,
                        inlier_2cm=math.nan,
                    )
                )
                continue

            err = (z_ok2 - d_ok2).astype(np.float32)
            abs_mean, abs_median, abs_p90, abs_p99, abs_max = _stats_abs(err)
            signed_mean = float(np.mean(err))
            inlier_2cm = float(np.mean(np.abs(err) < 0.02))

            out.append(
                FrameReport(
                    frame=fi,
                    n_total=int(p.shape[0]),
                    n_in_fov=int(np.sum(ok)),
                    n_depth_valid=int(np.sum(depth_valid)),
                    depth_unit=unit,
                    abs_mean=abs_mean,
                    abs_median=abs_median,
                    abs_p90=abs_p90,
                    abs_p99=abs_p99,
                    abs_max=abs_max,
                    signed_mean=signed_mean,
                    inlier_2cm=inlier_2cm,
                )
            )

    return out


def _print_table(title: str, rows: List[FrameReport]):
    print(f"\n== {title} ==")
    hdr = (
        "frame  N_total  N_in_fov  N_depth_valid  depth_unit  "
        "abs_mean  abs_med  abs_p90  abs_p99  abs_max  signed_mean  inlier@2cm"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r.frame:5d}  {r.n_total:7d}  {r.n_in_fov:8d}  {r.n_depth_valid:13d}  {r.depth_unit:9s}  "
            f"{_fmt(r.abs_mean):>7s}  {_fmt(r.abs_median):>7s}  {_fmt(r.abs_p90):>7s}  {_fmt(r.abs_p99):>7s}  {_fmt(r.abs_max):>7s}  "
            f"{_fmt(r.signed_mean):>11s}  {_fmt(r.inlier_2cm):>10s}"
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=str, default="", help="optional: source episode*.hdf5")
    ap.add_argument("--syn", type=str, required=True, help="synthetic episode*.hdf5")
    ap.add_argument("--camera", type=str, default="head_camera")
    ap.add_argument("--frames", type=str, default="0", help="comma list, e.g. 0,10,20 or 'all' (limited by --max_frames)")
    ap.add_argument("--max_frames", type=int, default=20, help="when --frames=all")
    ap.add_argument("--max_points", type=int, default=None, help="optional: limit points per frame for speed")
    args = ap.parse_args()

    def parse_frames(s: str, T: int) -> List[int]:
        s = s.strip().lower()
        if s == "all":
            return list(range(min(T, int(args.max_frames))))
        out = []
        for tok in s.split(","):
            tok = tok.strip()
            if not tok:
                continue
            out.append(int(tok))
        return out

    with h5py.File(args.syn, "r") as f:
        T = int(f["pointcloud"].shape[0])
    frames = parse_frames(args.frames, T)

    syn_rows = report_episode(args.syn, args.camera, frames, args.max_points)
    _print_table(f"SYN: {args.syn}", syn_rows)

    if args.src:
        src_rows = report_episode(args.src, args.camera, frames, args.max_points)
        _print_table(f"SRC: {args.src}", src_rows)

        # Aggregate comparison (simple): mean(abs_mean) over frames where defined
        def agg_mean_abs(rows: List[FrameReport]) -> float:
            xs = [r.abs_mean for r in rows if r.abs_mean == r.abs_mean]
            return float(np.mean(xs)) if xs else math.nan

        print("\n== Summary ==")
        print(f"frames: {frames}")
        print(f"SRC mean(abs_mean): {_fmt(agg_mean_abs(src_rows))} m")
        print(f"SYN mean(abs_mean): {_fmt(agg_mean_abs(syn_rows))} m")


if __name__ == "__main__":
    main()
