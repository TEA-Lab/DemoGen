import os
import sys

import numpy as np
from termcolor import cprint


def examine_episode(ctx, episode, aug_setting, episode_id, obj_trans, tar_trans):
    """
    Examine the episode to see if the point cloud is correct.
    """
    cprint(f"Examine episode {episode_id}", "green")

    vfunc = np.vectorize("{:.3f}".format)
    ee_sl = ctx._ee_xyz_slice()

    debug_save_dir = (
        f"/home/zhengrong/data/dp3/debug/demo_generation/"
        f"{ctx.demo_name}/{aug_setting}/{episode_id}-{vfunc(obj_trans)}-{vfunc(tar_trans)}"
    )
    os.makedirs(debug_save_dir, exist_ok=True)
    cprint(f"Saving episode examination to {debug_save_dir}", "yellow")
    try:
        repo_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, os.pardir)
        )
        pcd_vis_dir = os.path.join(repo_root, "real_world", "pcd_visualizer")
        if pcd_vis_dir not in sys.path:
            sys.path.insert(0, pcd_vis_dir)

        from pcd_visualizer import pcd_visualizer

        vis = pcd_visualizer()
    except Exception as e:
        cprint(f"[WARN] pcd_visualizer import failed in examine_episode: {e}", "yellow")
        vis = None

    pcds = []
    for i in range(0, 200, 1):
        cprint(f"end_pose {i}: {vfunc(episode['end_pose'][i])}", "blue")
        cprint(f"end_pose xyz {i}: {vfunc(episode['end_pose'][i][ee_sl])}", "blue")
        pcd = episode["point_cloud"][i]
        pcds.append(pcd)
        if vis is not None:
            vis.save_visualization_to_file(
                pointcloud=pcd,
                file_path=os.path.join(debug_save_dir, f"frame_{i}.html"),
            )

    # vis.preview_in_open3d(pcds)


def examine_actions(ctx, demo_trajectory):
    vfunc = np.vectorize("{:.2e}".format)
    actions = demo_trajectory["end_pose"][:30]
    ee_actions = actions[:, :3]
    intensity = np.linalg.norm(ee_actions, axis=1)
    print(f"ee_actions: {vfunc(ee_actions)}")
    print(f"inensity: {vfunc(intensity)}")
