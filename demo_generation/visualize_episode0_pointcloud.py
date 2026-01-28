import os
import sys
import h5py
import numpy as np
import types

# 确保可以导入 DemoGen
REPO_ROOT = "/home/liaohaoran/code"
DEMOGEN_ROOT = "/home/liaohaoran/code/DemoGen"
for p in (REPO_ROOT, DEMOGEN_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

# 提供最小占位模块，避免 DemoGen 顶层依赖失败（本脚本仅调用静态可视化方法）
if "diffusion_policies" not in sys.modules:
    dp = types.ModuleType("diffusion_policies")
    common = types.ModuleType("diffusion_policies.common")
    rb = types.ModuleType("diffusion_policies.common.replay_buffer")
    class _ReplayBuffer:  # noqa: D401
        pass
    rb.ReplayBuffer = _ReplayBuffer
    sys.modules["diffusion_policies"] = dp
    sys.modules["diffusion_policies.common"] = common
    sys.modules["diffusion_policies.common.replay_buffer"] = rb

# 使用 demogen 中的点云可视化实现
from DemoGen.demo_generation.demo_generation.demogen import DemoGen

H5_PATH = "/home/liaohaoran/code/RoboTwin/data/beat_block_hammer_loop/loop1-8-all/data/episode0.hdf5"
OUT_PATH = "/home/liaohaoran/code/tmp/episode0_pointcloud_cam.mp4"
MAX_FRAMES = 200  # 只渲染前 N 帧，避免视频过大
STEP = 1
CAM_NAME = "head_camera"  # head_camera / left_camera / right_camera


def main():
    if not os.path.isfile(H5_PATH):
        print(f"[错误] 找不到文件: {H5_PATH}")
        sys.exit(1)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    with h5py.File(H5_PATH, "r") as f:
        if "pointcloud" not in f:
            keys = list(f.keys())
            print(f"[错误] HDF5 缺少 'pointcloud' 数据集。现有顶层键: {keys}")
            sys.exit(1)
        pc = f["pointcloud"][:]

        # 读取相机参数（用于相机视角渲染）
        cam_params = None
        obs = f.get("observation", None)
        if obs is None or CAM_NAME not in obs:
            print(f"[错误] observation 中缺少相机 {CAM_NAME}，无法使用相机视角渲染。")
            sys.exit(1)
        cg = obs[CAM_NAME]
        if "intrinsic_cv" not in cg or "extrinsic_cv" not in cg:
            print(f"[错误] {CAM_NAME} 缺少 intrinsic_cv/extrinsic_cv。")
            sys.exit(1)
        K = cg["intrinsic_cv"][:]
        E = cg["extrinsic_cv"][:]
        # 解析分辨率
        if "depth" in cg and cg["depth"].ndim >= 3:
            H = int(cg["depth"].shape[1])
            W = int(cg["depth"].shape[2])
        else:
            # fallback
            H, W = 240, 320

        cam_params = (K, E, W, H)

    pc = np.asarray(pc)
    if pc.ndim != 3 or pc.shape[-1] < 3:
        print(f"[错误] pointcloud 形状异常: {pc.shape}")
        sys.exit(1)

    # 取前 MAX_FRAMES 帧
    total = pc.shape[0]
    end = min(total, MAX_FRAMES)
    frames = pc[:end:STEP]

    # 构造每帧相机参数 (K, E, width, height)
    K_all, E_all, W, H = cam_params
    if K_all.ndim == 2:
        K_all = np.repeat(K_all[None, ...], frames.shape[0], axis=0)
    if E_all.ndim == 2:
        E_all = np.repeat(E_all[None, ...], frames.shape[0], axis=0)
    cam_list = []
    for i in range(frames.shape[0]):
        fi = min(i * STEP, K_all.shape[0] - 1)
        cam_list.append((K_all[fi], E_all[fi], W, H))

    # 使用 DemoGen 自带可视化（相机视角）输出视频
    DemoGen.point_cloud_to_video(frames, OUT_PATH, fps=15, camera_params=cam_list)
    print(f"[完成] 已生成相机视角视频: {OUT_PATH} (frames={len(frames)}/{total}, cam={CAM_NAME})")


if __name__ == "__main__":
    main()
