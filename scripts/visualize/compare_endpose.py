#!/usr/bin/env python3
"""
脚本：比较源数据和合成数据的末端执行器endpose轨迹，使用相机视角渲染。
"""

import os
import sys
import h5py
import numpy as np
import types

# 确保可以导入 DemoGen
REPO_ROOT = "/home/liaohaoran/code"
DEMOGEN_ROOT = "/home/liaohaoran/code/DemoGen"
SRC_ROOT = os.path.join(DEMOGEN_ROOT, "demo-generation")
for p in (REPO_ROOT, SRC_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

# 提供最小占位模块，避免 DemoGen 顶层依赖失败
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

from demogen import DemoGen
import cv2
import imageio

def render_video(frames, cam_list, output_path, fps=6, point_size=5, fade_window=25, min_alpha=0.35):
    """
    Local rendering function to avoid depending on DemoGen internals for customization.
    Renders point clouds to video using OpenCV.
    """
    if not frames:
        print("No frames to render.")
        return

    # Use dimensions from the first frame's camera info
    # cam_list structure: [(K, E, W, H), ...]
    _, _, W, H = cam_list[0]
    W, H = int(W), int(H)
    print(f"Video Resolution: {W}x{H}")
    
    # Initialize VideoWriter
    # Try creating a GIF as fallback/primary because it's universally viewable in VS Code
    gif_frames = []
    
    # Also try MP4 with avc1 (H.264) which works best in VS Code
    mp4_path = output_path.replace('.avi', '.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    out = cv2.VideoWriter(mp4_path, fourcc, fps, (W, H))
    
    if not out.isOpened():
        print("Warning: Could not open avc1 video writer. Trying mp4v...")
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(mp4_path, fourcc, fps, (W, H))

    print(f"Rendering {len(frames)} frames...")
    
    for i, (pcd, (K, E, _, _)) in enumerate(zip(frames, cam_list)):
        # Create white background (BGR: 255, 255, 255)
        img = np.full((H, W, 3), 255, dtype=np.uint8)
        
        if pcd.shape[0] > 0:
            xyz = pcd[:, :3]
            rgb = pcd[:, 3:6]
            time_idx = None
            if pcd.shape[1] >= 7:
                time_idx = pcd[:, 6]
            
            # Homogeneous coordinates
            ones = np.ones((xyz.shape[0], 1))
            X_world = np.hstack([xyz, ones])
            
            # Transform to camera coordinates
            # Ensure E is float matrix
            E = np.array(E, dtype=np.float64)
            X_cam = (E @ X_world.T).T
            
            z = X_cam[:, 2]
            
            # Filter points behind camera
            valid = z > 1e-6
            
            if np.any(valid):
                X_cam = X_cam[valid]
                rgb_valid = rgb[valid]
                z_valid = z[valid]
                
                # Project to image plane
                u = (K[0, 0] * X_cam[:, 0] / z_valid) + K[0, 2]
                v = (K[1, 1] * X_cam[:, 1] / z_valid) + K[1, 2]
                
                u = u.astype(int)
                v = v.astype(int)
                
                if time_idx is not None:
                    time_valid = time_idx[valid]
                    # Sort by time (old -> new), and within same time by depth (far -> near)
                    order = np.lexsort((-z_valid, time_valid))
                else:
                    # Sort by depth (far -> near) if no time layering info
                    order = np.argsort(z_valid)[::-1]

                u_sorted = u[order]
                v_sorted = v[order]
                rgb_sorted = rgb_valid[order]
                if time_idx is not None:
                    time_sorted = time_valid[order]
                else:
                    time_sorted = None
                
                # Draw points
                for idx_draw, (pt_u, pt_v, c) in enumerate(zip(u_sorted, v_sorted, rgb_sorted)):
                    if time_sorted is not None:
                        age = int(i) - int(time_sorted[idx_draw])
                        if age <= fade_window:
                            alpha = max(min_alpha, 1.0 - (age / max(float(fade_window), 1.0)))
                        else:
                            alpha = min_alpha
                        # Blend with white background for fading
                        c = alpha * c + (1.0 - alpha) * 255.0

                    # Color conversion RGB -> BGR for OpenCV
                    color_bgr = (int(c[2]), int(c[1]), int(c[0]))
                    cv2.circle(img, (pt_u, pt_v), point_size, color_bgr, -1)
        
        # Draw frame number clearly
        # Text color: Black (0, 0, 0)
        # Position: Top-Left, dynamic scaling. 
        # For 320x240, use smaller font but ensure visibility (margin).
        font_scale = max(0.6, W / 600.0)
        thickness = max(1, int(W / 400.0))
        text_x = 15
        text_y = 30
        
        cv2.putText(img, f"Frame: {i}", (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 
                    font_scale, (0, 0, 0), thickness, cv2.LINE_AA)
        
        # Draw Legend
        legend_y_start = text_y + 25
        cv2.putText(img, "Source (Blue)", (text_x, legend_y_start), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 120, 70), 1, cv2.LINE_AA)
        cv2.putText(img, "Synth (Red)", (text_x, legend_y_start + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
        cv2.putText(img, "Overlap (Purple)", (text_x, legend_y_start + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 0, 90), 1, cv2.LINE_AA)

        if i == 0:
            print(f"DEBUG: Font Scale={font_scale}, Thickness={thickness}, Pos=({text_x}, {text_y})")
            cv2.imwrite("debug_frame0.png", img)
            print("Saved debug_frame0.png for inspection.")

        if out.isOpened():
            out.write(img)
        
        # Collect for GIF (convert BGR to RGB)
        gif_frames.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        
    if out.isOpened():
        out.release()
        print(f"Video saved to {mp4_path}")
        
    # Save GIF
    gif_path = mp4_path.replace('.mp4', '.gif')
    try:
        imageio.mimsave(gif_path, gif_frames, fps=fps, loop=0)
        print(f"GIF saved to {gif_path}")
    except Exception as e:
        print(f"Failed to save GIF: {e}")

    print("Done.")

def load_endpose_from_hdf5(hdf5_path):
    """
    从HDF5文件中加载endpose数据，返回右臂的xyz: (N, 3)
    """
    with h5py.File(hdf5_path, 'r') as f:
        if 'endpose' in f:
            endpose = np.array(f['endpose'])
        else:
            raise KeyError(f"未找到 'endpose' 键 in {hdf5_path}")
    return endpose[:, 7:10]  # 右臂xyz

def load_camera_params(hdf5_path, cam_name='head_camera'):
    """
    从HDF5加载相机参数序列。
    """
    with h5py.File(hdf5_path, 'r') as f:
        cg = f['observation'][cam_name]
        K_all = np.array(cg['intrinsic_cv'])
        E_all = np.array(cg['extrinsic_cv'])
        # 解析分辨率
        if 'depth' in cg and cg['depth'].ndim >= 3:
            H = int(cg['depth'].shape[1])
            W = int(cg['depth'].shape[2])
        else:
            W, H = 320, 240  # fallback
    return K_all, E_all, W, H

def main(source_hdf5, synth_hdf5, output_video='endpose_comparison.mp4', cam_name='head_camera', overlap_l2_thresh=0.001, fade_window=25, min_alpha=0.35):
    # 加载数据
    source_endpose = load_endpose_from_hdf5(source_hdf5)
    synth_endpose = load_endpose_from_hdf5(synth_hdf5)

    num_frames = min(len(source_endpose), len(synth_endpose))
    print(f"比较前 {num_frames} 帧")

    # 检查endpose差异
    diff = np.abs(source_endpose - synth_endpose)
    max_diff = np.max(diff, axis=0)
    mean_diff = np.mean(diff, axis=0)
    print(f"Endpose 最大位置差异: X={max_diff[0]:.6f}, Y={max_diff[1]:.6f}, Z={max_diff[2]:.6f}")
    print(f"Endpose 平均位置差异: X={mean_diff[0]:.6f}, Y={mean_diff[1]:.6f}, Z={mean_diff[2]:.6f}")
    print(f"Overlap L2 阈值: {overlap_l2_thresh}")
    print(f"Fade window: {fade_window}, min_alpha: {min_alpha}")

    # 加载相机参数
    K_all, E_all, W, H = load_camera_params(source_hdf5, cam_name)

    # 为每一帧创建点云：包含到当前帧的轨迹点
    frames = []
    cam_list = []
    for frame_idx in range(num_frames):
        # 源/合成轨迹点
        source_points = source_endpose[:frame_idx+1]
        synth_points = synth_endpose[:frame_idx+1]
        time_idx = np.arange(frame_idx + 1)

        # 对齐并判断重合（L2 小于阈值）
        dists = np.linalg.norm(source_points - synth_points, axis=1)
        overlap_mask = dists < overlap_l2_thresh

        # 重合点：紫色（仅显示一次）
        overlap_points = source_points[overlap_mask]
        overlap_time = time_idx[overlap_mask]
        overlap_colors = np.tile([90, 0, 140], (len(overlap_points), 1))  # RGB: deep purple

        # 非重合点：保留原本蓝/红
        source_points = source_points[~overlap_mask]
        synth_points = synth_points[~overlap_mask]
        source_time = time_idx[~overlap_mask]
        synth_time = time_idx[~overlap_mask]
        source_colors = np.tile([70, 120, 230], (len(source_points), 1))  # RGB: medium blue
        synth_colors = np.tile([255, 0, 0], (len(synth_points), 1))    # RGB: red

        # 合并点云
        points = np.vstack([source_points, synth_points, overlap_points])
        colors = np.vstack([source_colors, synth_colors, overlap_colors])
        times = np.concatenate([source_time, synth_time, overlap_time], axis=0)

        # 添加颜色与时间到点云 (N, 7)
        pcd = np.hstack([points, colors.astype(np.float32), times.reshape(-1, 1).astype(np.float32)])

        frames.append(pcd)

        # 相机参数
        fi = min(frame_idx, K_all.shape[0] - 1)
        if K_all.ndim == 3:
            K = K_all[fi]
        else:
            K = K_all
        if E_all.ndim == 3:
            E = E_all[fi]
        else:
            E = E_all
        cam_list.append((K, E, W, H))

    # 使用本地自定义渲染渲染 render_video
    output_video = os.path.join(os.getcwd(), output_video)
    # DemoGen.point_cloud_to_video(np.array(frames), output_video, fps=10, camera_params=cam_list, background_color=(255, 255, 255), point_size=5)
    render_video(frames, cam_list, output_video, fps=6, point_size=5, fade_window=fade_window, min_alpha=min_alpha)
    print(f"视频保存到: {output_video}")

if __name__ == "__main__":
    
    synth_path = "/home/liaohaoran/code/DemoGen/data/datasets/generated/beat_block_hammer_loop_1_train_20_episodes/episode0.hdf5"
    source_path = "/home/liaohaoran/code/RoboTwin/data/beat_block_hammer_loop/loop1-8-all/data/episode0.hdf5"
    main(source_path, synth_path)