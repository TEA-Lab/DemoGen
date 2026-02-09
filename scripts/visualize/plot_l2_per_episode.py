import argparse
import os
import re
import glob
import h5py
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _alphanum_key(s: str):
    def tryint(x):
        try:
            return int(x)
        except Exception:
            return x
    return [tryint(c) for c in re.split(r"([0-9]+)", s)]


def _load_joint_action(path: str):
    with h5py.File(path, "r") as f:
        if "joint_action" in f:
            obj = f["joint_action"]
            if isinstance(obj, h5py.Group) and "vector" in obj:
                return obj["vector"][()]
            if isinstance(obj, h5py.Dataset):
                return obj[()]
        if "observations" in f:
            obs = f["observations"]
            if "joint_action" in obs:
                obj = obs["joint_action"]
                if isinstance(obj, h5py.Dataset):
                    return obj[()]
                if isinstance(obj, h5py.Group) and "vector" in obj:
                    return obj["vector"][()]
            if "qpos" in obs:
                return obs["qpos"][()]
        if "qpos" in f:
            return f["qpos"][()]
        if "action" in f:
            return f["action"][()]
    raise KeyError(f"No joint_action/qpos/action found in {path}")


def _select_arm(vec: np.ndarray, arm: str):
    if vec.ndim != 2 or vec.shape[1] < 14:
        return vec
    if arm == "right":
        return vec[:, 7:13]
    if arm == "left":
        return vec[:, 0:6]
    return vec


def main():
    ap = argparse.ArgumentParser(description="Plot per-episode L2 bar charts.")
    ap.add_argument("--src", required=True, help="Source HDF5 path")
    ap.add_argument("--episodes_dir", required=True, help="Generated episodes directory")
    ap.add_argument("--out_dir", default=None, help="Output directory for plots")
    ap.add_argument("--arm", default="right", choices=["right", "left", "full"], help="Arm selection for L2")
    ap.add_argument("--limit", type=int, default=None, help="Limit number of episodes (take last N)")
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join(args.episodes_dir, "l2_plots")
    os.makedirs(out_dir, exist_ok=True)

    files = sorted(glob.glob(os.path.join(args.episodes_dir, "episode*.hdf5")), key=_alphanum_key)
    if args.limit is not None and args.limit > 0:
        files = files[-args.limit :]
    if not files:
        raise SystemExit("No episode files found.")

    src_vec = _load_joint_action(args.src)
    src_vec = _select_arm(src_vec, args.arm)

    for fp in files:
        gen_vec = _load_joint_action(fp)
        gen_vec = _select_arm(gen_vec, args.arm)

        n = min(len(src_vec), len(gen_vec))
        if n == 0:
            continue
        l2 = np.linalg.norm(src_vec[:n] - gen_vec[:n], axis=1)

        name = os.path.basename(fp)
        plt.figure(figsize=(12, 4))
        plt.bar(np.arange(n), l2, alpha=0.8)
        plt.title(f"L2 Error per Frame ({args.arm}) - {name}")
        plt.xlabel("Frame Index")
        plt.ylabel("L2 Error")
        plt.grid(True, axis="y", alpha=0.3)
        out_path = os.path.join(out_dir, f"{os.path.splitext(name)[0]}_l2_{args.arm}.png")
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()

    print(f"Saved L2 plots to: {out_dir}")


if __name__ == "__main__":
    main()
