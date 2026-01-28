import os
import sys
import numpy as np
import h5py

h5_path = "/home/liaohaoran/code/RoboTwin/data/beat_block_hammer_loop/loop1-8-all/data/episode0.hdf5"

# 确保能导入 pcd_visualizer
sys.path.append("/home/liaohaoran/code/DemoGen/pcd_visualizer")
from pcd_visualizer import pcd_visualizer

if not os.path.isfile(h5_path):
    raise FileNotFoundError(f"未找到文件: {h5_path}")

with h5py.File(h5_path, "r") as f:
    if "pointcloud" not in f:
        raise KeyError("HDF5 缺少 'pointcloud' 数据集")
    pcd = f["pointcloud"]
    if pcd.ndim < 2:
        raise RuntimeError(f"pointcloud 维度异常: {pcd.shape}")
    frame0 = np.array(pcd[0])

out_dir = "/home/liaohaoran/code/tmp"
os.makedirs(out_dir, exist_ok=True)
html_path = os.path.join(out_dir, "episode0_pointcloud_frame0.html")

vis = pcd_visualizer()
vis.save_visualization_to_file(frame0, html_path)
print(html_path)
