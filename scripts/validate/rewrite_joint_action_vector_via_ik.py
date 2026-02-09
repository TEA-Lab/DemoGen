#!/usr/bin/env python3
"""Rewrite RoboTwin-style joint_action/vector using IK from endpose.

Why:
  DP3 的数据处理会把 joint_action/vector 写入 zarr 的 state/action 作为监督信号。
  如果合成数据只改了 endpose/pointcloud，但 joint_action/vector 仍复用源数据，训练会学成
  不依赖观测的固定轨迹。

This tool post-processes already-generated episode*.hdf5 files:
  - reads endpose (expected 14D: left7 + right7)
  - runs IK (UR5 6-DoF) to match right EE position endpose[:,7:10]
  - updates joint_action/vector[:,7:13] and joint_action/right_arm

Usage:
    python DemoGen/demo-generation/tools/rewrite_joint_action_vector_via_ik.py \
    --gen_dir DemoGen/data/datasets/generated/beat_block_hammer_loop_1_test_100_episodes \
    --urdf /home/liaohaoran/code/RoboTwin/assets/embodiments/ur5-wsg/ur5_wsg_gripper.urdf

Notes:
  - Orientation is not constrained by default.
  - We preserve left_arm and grippers from existing files.
"""

from __future__ import annotations

import argparse
import glob
import os
import math
from typing import Optional, Sequence

import numpy as np

try:
    import h5py
except Exception as e:
    raise RuntimeError("h5py is required") from e


def build_chain(urdf_path: str):
    try:
        from ikpy.chain import Chain  # type: ignore
    except Exception as e:
        raise RuntimeError("ikpy is required: pip install ikpy") from e

    if not os.path.exists(urdf_path):
        raise FileNotFoundError(urdf_path)

    chain = Chain.from_urdf_file(urdf_path)
    mask = [False] * len(chain.links)
    for i, lk in enumerate(chain.links):
        if getattr(lk, "joint_type", None) == "revolute":
            mask[i] = True
    chain.active_links_mask = mask
    rev_idxs = [i for i, lk in enumerate(chain.links) if getattr(lk, "joint_type", None) == "revolute"]
    return chain, rev_idxs


def infer_urdf_base_elements_for_end_link(urdf_path: str, end_link_name: str) -> list[str]:
    """Infer ikpy `base_elements` for a given end link name.

    ikpy expects `base_elements` to alternate when `base_element_type='link'`:
      [link0, joint0, link1, joint1, link2, ...]
    """
    import xml.etree.ElementTree as ET

    tree = ET.parse(urdf_path)
    root = tree.getroot()
    link_names = set()
    for ln in root.findall("link"):
        name = ln.get("name")
        if name:
            link_names.add(name)
    if end_link_name not in link_names:
        raise ValueError(f"end_link_name '{end_link_name}' not found in URDF links")

    children = set()
    parent_of = {}  # child_link -> parent_link
    joint_between = {}  # (parent_link, child_link) -> joint_name
    for jn in root.findall("joint"):
        parent = jn.find("parent")
        child = jn.find("child")
        if parent is None or child is None:
            continue
        p = parent.get("link")
        c = child.get("link")
        if not p or not c:
            continue
        parent_of[c] = p
        children.add(c)
        jname = jn.get("name")
        if jname:
            joint_between[(p, c)] = jname

    roots = sorted(list(link_names - children))
    if not roots:
        raise RuntimeError("Cannot infer URDF root link")
    root_link = roots[0]

    link_path = [end_link_name]
    cur = end_link_name
    guard = 0
    while cur != root_link:
        guard += 1
        if guard > 256:
            raise RuntimeError("URDF link chain too long; possible cycle")
        if cur not in parent_of:
            raise RuntimeError(f"Cannot find parent for link '{cur}'")
        cur = parent_of[cur]
        link_path.append(cur)

    link_path = list(reversed(link_path))

    base_elements = [link_path[0]]
    for i in range(len(link_path) - 1):
        p = link_path[i]
        c = link_path[i + 1]
        j = joint_between.get((p, c), None)
        if j is None:
            raise RuntimeError(f"Cannot find joint between links '{p}' -> '{c}'")
        base_elements.append(j)
        base_elements.append(c)
    return base_elements


def build_chain_with_options(
    urdf_path: str,
    end_link: Optional[str] = None,
    arm_dof: int = 6,
    revolute_joint_names: Optional[Sequence[str]] = None,
):
    """Build ikpy chain, optionally truncating to a chosen end link and selecting revolute joints."""
    try:
        from ikpy.chain import Chain  # type: ignore
    except Exception as e:
        raise RuntimeError("ikpy is required: pip install ikpy") from e

    if not os.path.exists(urdf_path):
        raise FileNotFoundError(urdf_path)

    if end_link:
        base_elements = infer_urdf_base_elements_for_end_link(urdf_path, end_link)
        chain = Chain.from_urdf_file(urdf_path, base_elements=base_elements, base_element_type="link")
    else:
        chain = Chain.from_urdf_file(urdf_path)

    rev_all = [i for i, lk in enumerate(chain.links) if getattr(lk, "joint_type", None) == "revolute"]
    if revolute_joint_names:
        name_set = set([str(x) for x in revolute_joint_names])
        rev_idxs = [i for i in rev_all if str(getattr(chain.links[i], "name", "")) in name_set]
    else:
        dof = int(arm_dof or 0)
        rev_idxs = rev_all[:dof] if (dof > 0 and len(rev_all) > dof) else rev_all

    if not rev_idxs:
        raise RuntimeError(f"No revolute joints selected (rev_all={len(rev_all)}).")

    mask = [False] * len(chain.links)
    for i in rev_idxs:
        mask[i] = True
    chain.active_links_mask = mask

    bounds = []
    for i in rev_idxs:
        lk = chain.links[i]
        b = getattr(lk, "bounds", None)
        if b is not None:
            try:
                b = (float(b[0]), float(b[1]))
            except Exception:
                b = None
        bounds.append(b)

    return chain, rev_idxs, bounds


def make_init(n_links: int, rev_idxs: list[int], q6: np.ndarray) -> np.ndarray:
    init = np.zeros((n_links,), dtype=np.float64)
    for ii, qi in zip(rev_idxs, q6.tolist()):
        init[ii] = float(qi)
    return init


def _kabsch(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (R, t) minimizing ||R A + t - B|| with det(R)=+1.

    A, B are (N,3) arrays.
    """
    A = np.asarray(A, dtype=np.float64)
    B = np.asarray(B, dtype=np.float64)
    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != 3 or B.shape[1] != 3 or A.shape[0] != B.shape[0]:
        raise ValueError(f"bad shapes for kabsch: A{A.shape}, B{B.shape}")
    A0 = A - np.mean(A, axis=0)
    B0 = B - np.mean(B, axis=0)
    H = A0.T @ B0
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = np.mean(B, axis=0) - (R @ np.mean(A, axis=0))
    return R, t


def fit_world_from_base_from_h5(h5_path: str, chain, rev_idxs: list[int]) -> tuple[np.ndarray, np.ndarray, float]:
    """Fit a constant rigid transform world<-base using (q6 -> FK position) and endpose position.

    Returns (R, t, rms_err) where world_pos ~= R @ base_pos + t.
    """
    with h5py.File(h5_path, "r") as f:
        if "endpose" not in f:
            raise KeyError(f"{os.path.basename(h5_path)} missing endpose")
        if "joint_action" not in f or "vector" not in f["joint_action"]:
            raise KeyError(f"{os.path.basename(h5_path)} missing joint_action/vector")
        endpose = np.asarray(f["endpose"], dtype=np.float64)
        vec = np.asarray(f["joint_action"]["vector"], dtype=np.float64)

    T = min(int(endpose.shape[0]), int(vec.shape[0]))
    if T < 3:
        raise ValueError(f"need >=3 frames to fit transform, got T={T}")

    world_pos = endpose[:T, 7:10].astype(np.float64)
    q6_all = vec[:T, 7:13].astype(np.float64)

    base_pos = np.zeros((T, 3), dtype=np.float64)
    for t in range(T):
        angles = np.zeros((len(chain.links),), dtype=np.float64)
        # Assume rev_idxs are the first 6 revolute joints in this chain.
        # Map q6 into those indices.
        for ii, qi in zip(rev_idxs, q6_all[t].tolist()):
            angles[ii] = float(qi)
        mats = chain.forward_kinematics(angles, full_kinematics=True)
        base_pos[t] = mats[-1][:3, 3]

    R, tvec = _kabsch(base_pos, world_pos)
    pred = (base_pos @ R.T) + tvec
    err = np.linalg.norm(pred - world_pos, axis=1)
    rms = float(np.sqrt(np.mean(err**2)))
    return R, tvec, rms


def synth_right_arm_from_endpose(
    chain,
    rev_idxs: list[int],
    endpose: np.ndarray,
    seed_q6: Optional[np.ndarray] = None,
    bounds: Optional[list[Optional[tuple[float, float]]]] = None,
    unwrap: bool = True,
    clip_to_limits: bool = True,
    world_from_base_R: Optional[np.ndarray] = None,
    world_from_base_t: Optional[np.ndarray] = None,
):
    endpose = np.asarray(endpose)
    T = int(endpose.shape[0])

    if seed_q6 is None:
        q6 = np.zeros((len(rev_idxs),), dtype=np.float64)
    else:
        q6 = np.asarray(seed_q6, dtype=np.float64).reshape(-1)
        if q6.shape[0] != len(rev_idxs):
            q6 = np.zeros((len(rev_idxs),), dtype=np.float64)

    init_pos = make_init(len(chain.links), rev_idxs, q6)

    def _unwrap_to_nearest(q: np.ndarray, ref: np.ndarray):
        q = np.asarray(q, dtype=np.float64).reshape(-1)
        ref = np.asarray(ref, dtype=np.float64).reshape(-1)
        if q.shape != ref.shape:
            return q
        two_pi = 2.0 * math.pi
        k = np.round((ref - q) / two_pi)
        return q + k * two_pi

    def _clip_limits(q: np.ndarray):
        if (not clip_to_limits) or (bounds is None):
            return q
        q = np.asarray(q, dtype=np.float64).reshape(-1)
        for j in range(min(len(q), len(bounds))):
            b = bounds[j]
            if b is None:
                continue
            lo, hi = b
            if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
                q[j] = float(np.clip(q[j], lo, hi))
        return q

    out = np.zeros((T, len(rev_idxs)), dtype=np.float32)
    prev_q6 = np.array(q6, copy=True)

    use_base_frame = (world_from_base_R is not None) and (world_from_base_t is not None)
    if use_base_frame:
        R = np.asarray(world_from_base_R, dtype=np.float64).reshape(3, 3)
        tvec = np.asarray(world_from_base_t, dtype=np.float64).reshape(3)
        base_from_world_R = R.T

    for t in range(T):
        pos = endpose[t, 7:10].astype(np.float64)
        if use_base_frame:
            # base_pos = R^T (world_pos - t)
            pos = base_from_world_R @ (pos - tvec)
        try:
            sol = chain.inverse_kinematics(target_position=pos, initial_position=init_pos)
            sol = np.asarray(sol, dtype=np.float64)
            q6 = sol[rev_idxs]

            if unwrap:
                q6 = _unwrap_to_nearest(q6, prev_q6)
            q6 = _clip_limits(q6)

            for ii, qi in zip(rev_idxs, q6.tolist()):
                sol[ii] = float(qi)
            init_pos = sol
            prev_q6 = np.array(q6, copy=True)
        except Exception:
            # keep previous q6
            pass
        out[t, : len(q6)] = q6.astype(np.float32)

    # ensure 6D output for UR5
    if out.shape[1] != 6:
        out6 = np.zeros((T, 6), dtype=np.float32)
        out6[:, : min(6, out.shape[1])] = out[:, : min(6, out.shape[1])]
        out = out6
    return out


def rewrite_one(path: str, chain, rev_idxs: list[int], dry_run: bool = False):
    with h5py.File(path, "r+") as f:
        if "endpose" not in f:
            raise KeyError(f"{os.path.basename(path)} missing endpose")
        endpose = np.asarray(f["endpose"])
        if endpose.ndim != 2 or endpose.shape[1] < 10:
            raise ValueError(f"unexpected endpose shape: {endpose.shape}")
        T = int(endpose.shape[0])

        if "joint_action" not in f:
            raise KeyError(f"{os.path.basename(path)} missing joint_action group")
        ja = f["joint_action"]
        if "vector" not in ja:
            raise KeyError(f"{os.path.basename(path)} missing joint_action/vector")
        vec = np.asarray(ja["vector"])
        if vec.ndim != 2 or vec.shape[1] != 14:
            raise ValueError(f"unexpected joint_action/vector shape: {vec.shape}")
        vec = vec[:T]

        # seed from existing right_arm if present
        seed = None
        if "right_arm" in ja:
            try:
                ra = np.asarray(ja["right_arm"]).reshape(T, -1)
                if ra.shape[1] >= 6:
                    seed = ra[0, :6]
            except Exception:
                seed = None
        else:
            seed = vec[0, 7:13]

        new_ra = synth_right_arm_from_endpose(chain, rev_idxs, endpose, seed_q6=seed)
        new_vec = np.array(vec, copy=True)
        new_vec[:, 7:13] = new_ra

        mean_abs = float(np.mean(np.abs(new_vec[:, 7:13] - vec[:, 7:13])))
        max_abs = float(np.max(np.abs(new_vec[:, 7:13] - vec[:, 7:13])))

        if dry_run:
            return mean_abs, max_abs

        # overwrite datasets
        del ja["vector"]
        ja.create_dataset("vector", data=new_vec.astype(np.float32), compression="gzip")
        if "right_arm" in ja:
            del ja["right_arm"]
        ja.create_dataset("right_arm", data=new_ra.astype(np.float32), compression="gzip")

        return mean_abs, max_abs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_dir", required=True)
    ap.add_argument("--pattern", default="episode*.hdf5")
    ap.add_argument("--urdf", required=True)
    ap.add_argument("--end_link", default=None, help="Optional: IK end-effector link name (e.g., 'link6' for ARX-X5)")
    ap.add_argument("--arm_dof", type=int, default=6, help="Number of revolute joints to solve (default: 6)")
    ap.add_argument(
        "--fit_from_h5",
        default=None,
        help=(
            "Optional: reference episode*.hdf5 to fit a constant world<-base rigid transform using FK and endpose; "
            "then convert endpose(world) into base frame before IK. Useful when endpose is stored in world coordinates."
        ),
    )
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    gen_dir = os.path.expanduser(args.gen_dir)
    urdf = os.path.expanduser(args.urdf)

    paths = sorted(glob.glob(os.path.join(gen_dir, args.pattern)))
    if not paths:
        raise FileNotFoundError(f"No files matched: {os.path.join(gen_dir, args.pattern)}")

    if args.limit and args.limit > 0:
        paths = paths[: args.limit]

    chain, rev_idxs, bounds = build_chain_with_options(urdf, end_link=args.end_link, arm_dof=int(args.arm_dof or 6))

    world_R = None
    world_t = None
    if args.fit_from_h5:
        ref = os.path.expanduser(args.fit_from_h5)
        world_R, world_t, rms = fit_world_from_base_from_h5(ref, chain, rev_idxs)
        print(f"fit_from_h5: {ref}")
        print(f"fit world<-base RMS error: {rms:.4g} m")

    diffs = []
    for p in paths:
        # inline rewrite_one so we can pass bounds/unwrap options without changing file format
        with h5py.File(p, "r+") as f:
            if "endpose" not in f:
                raise KeyError(f"{os.path.basename(p)} missing endpose")
            endpose = np.asarray(f["endpose"])
            if endpose.ndim != 2 or endpose.shape[1] < 10:
                raise ValueError(f"unexpected endpose shape: {endpose.shape}")
            T = int(endpose.shape[0])

            if "joint_action" not in f:
                raise KeyError(f"{os.path.basename(p)} missing joint_action group")
            ja = f["joint_action"]
            if "vector" not in ja:
                raise KeyError(f"{os.path.basename(p)} missing joint_action/vector")
            vec = np.asarray(ja["vector"])
            if vec.ndim != 2 or vec.shape[1] != 14:
                raise ValueError(f"unexpected joint_action/vector shape: {vec.shape}")
            vec = vec[:T]

            seed = None
            if "right_arm" in ja:
                try:
                    ra = np.asarray(ja["right_arm"]).reshape(T, -1)
                    if ra.shape[1] >= 6:
                        seed = ra[0, :6]
                except Exception:
                    seed = None
            else:
                seed = vec[0, 7:13]

            new_ra = synth_right_arm_from_endpose(
                chain,
                rev_idxs,
                endpose,
                seed_q6=seed,
                bounds=bounds,
                unwrap=True,
                clip_to_limits=True,
                world_from_base_R=world_R,
                world_from_base_t=world_t,
            )
            new_vec = np.array(vec, copy=True)
            new_vec[:, 7:13] = new_ra

            mean_abs = float(np.mean(np.abs(new_vec[:, 7:13] - vec[:, 7:13])))
            max_abs = float(np.max(np.abs(new_vec[:, 7:13] - vec[:, 7:13])))
            if not args.dry_run:
                del ja["vector"]
                ja.create_dataset("vector", data=new_vec.astype(np.float32), compression="gzip")
                if "right_arm" in ja:
                    del ja["right_arm"]
                ja.create_dataset("right_arm", data=new_ra.astype(np.float32), compression="gzip")

        
        
        
        diffs.append((mean_abs, max_abs))

    diffs = np.asarray(diffs, dtype=np.float64)
    print(f"episodes: {len(paths)}")
    print(f"dry_run: {bool(args.dry_run)}")
    print(f"right_arm delta mean_abs: min={diffs[:,0].min():.4g}, p50={np.median(diffs[:,0]):.4g}, max={diffs[:,0].max():.4g}")
    print(f"right_arm delta max_abs:  min={diffs[:,1].min():.4g}, p50={np.median(diffs[:,1]):.4g}, max={diffs[:,1].max():.4g}")


if __name__ == "__main__":
    main()
