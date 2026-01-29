import os

import numpy as np
from termcolor import cprint
from tqdm import tqdm


def one_stage_augment(ctx, n_demos, render_video=False, gen_mode='random'):
    # 准备平移向量
    trans_vectors = []      # [n_demos, 6 (obj_xyz + targ_xyz)]
    if gen_mode == 'random':
        trans_vectors = ctx.generate_trans_vectors(ctx.object_trans_range, n_demos, mode="random")
    elif gen_mode == 'grid':
        def check_squared_number(arr):
            return np.isclose(np.sqrt(arr), np.round(np.sqrt(arr)))
        assert check_squared_number(n_demos), "n_demos must be a squared number"
        trans_vectors = ctx.generate_trans_vectors(ctx.object_trans_range, n_demos, mode="grid")

    generated_episodes = []
    ee_sl = ctx._ee_xyz_slice()

    for i in tqdm(range(ctx.n_source_episodes)):
        cprint(f"正在生成源示例 {i} 的演示", "blue")
        source_demo = ctx.replay_buffer.get_episode(i)
        pcds = source_demo["point_cloud"]
        # visualizer.visualize_pointcloud(pcds[0])

        if ctx.use_manual_parsing_frames:
            skill_1_frame = ctx.parsing_frames["skill-1"]
        else:
            ee_poses = source_demo["state"][:, ee_sl]
            skill_1_frame = ctx.parse_frames_one_stage(pcds, i, ee_poses)
        print(f"技能1: {skill_1_frame}")

        pcd_obj = ctx.get_objects_pcd_from_sam_mask(pcds[0], i, "object")
        obj_bbox = ctx.pcd_bbox(pcd_obj)

        def _build_episode(obj_trans_vec):
            ############## 开始生成一个 episode ##############
            current_frame = 0

            traj_states = []
            traj_actions = []
            traj_pcds = []
            trans_sofar = np.zeros(3)

            ############# 阶段 {motion-1} 开始 #############
            trans_togo = obj_trans_vec.copy()
            source_demo = ctx.replay_buffer.get_episode(i)
            start_pos = source_demo["state"][0][ee_sl] - source_demo["action"][0][ee_sl] # 初始位姿
            end_pos = source_demo["state"][skill_1_frame-1][ee_sl] + trans_togo

            if ctx.use_linear_interpolation:
                step_action = (end_pos - start_pos) / skill_1_frame
            else:
                xy_stage_frame = skill_1_frame
                step_actions = []
                z_action = end_pos[2] - start_pos[2]
                xy_action = end_pos[:2] - start_pos[:2]

                if z_action != 0:
                    z_action = np.sign(z_action) * round(np.abs(z_action), 3)
                    z_step_num = int(np.abs(z_action) / 0.015)
                    for _ in range(z_step_num):
                        step_actions.append(np.array([0, 0, np.sign(z_action) * 0.015]))
                        xy_stage_frame -= 1

                if xy_stage_frame > 0:
                    action = xy_action / xy_stage_frame
                    for _ in range(xy_stage_frame):
                        step_actions.append(np.array([*action, 0]))

                # 反转 step_actions
                step_actions = step_actions[::-1]

            for j in range(skill_1_frame):
                if not ctx.use_linear_interpolation:
                    step_action = step_actions[j]

                source_action = source_demo["action"][current_frame]
                new_action = source_action.copy()
                new_action[ee_sl] = step_action
                traj_actions.append(new_action)
                trans_this_frame = step_action - source_action[ee_sl]
                trans_sofar[:2] += trans_this_frame[:2] # for x y only

                # "state" 和 "point_cloud" 应考虑累积平移
                state = source_demo["state"][current_frame].copy()
                state[ee_sl] += trans_sofar
                traj_states.append(state)

                source_pcd = source_demo["point_cloud"][current_frame].copy()
                if ctx.enable_visibility_clipping:
                    # 预裁剪：移除相机后方点（便于 bbox/mask 切分）
                    source_pcd = ctx._clip_pcd_by_visibility(source_pcd, current_frame, mode='behind')
                pcd_obj, pcd_robot = ctx.pcd_divide(source_pcd, [obj_bbox])
                pcd_obj = ctx.pcd_translate(pcd_obj, obj_trans_vec)
                left_static, robot_movable = ctx._split_left_static_points(pcd_robot)
                robot_movable = ctx.pcd_translate(robot_movable, trans_sofar)
                merged = np.concatenate([left_static, robot_movable, pcd_obj], axis=0)
                if ctx.enable_visibility_clipping:
                    merged = ctx._post_clip_and_resample(merged, current_frame)
                traj_pcds.append(merged)

                current_frame += 1
            ############## 阶段 {motion-1} 结束 #############
            num_frames = source_demo["state"].shape[0]
            ############# 阶段 {skill-1} 开始 #############
            while current_frame < num_frames:
                action = source_demo["action"][current_frame].copy()
                traj_actions.append(action)

                # "state" 和 "point_cloud" 应考虑累积平移
                state = source_demo["state"][current_frame].copy()
                state[ee_sl] += trans_sofar
                traj_states.append(state)

                pcd_obj_robot = source_demo["point_cloud"][current_frame].copy()
                extra_movable = None
                try:
                    extra_movable = np.all(pcd_obj_robot[:, :3] > obj_bbox[0], axis=1) & np.all(pcd_obj_robot[:, :3] < obj_bbox[1], axis=1)
                except Exception:
                    extra_movable = None
                left_static, movable = ctx._split_left_static_points(pcd_obj_robot, extra_movable_mask=extra_movable)
                movable = ctx.pcd_translate(movable, trans_sofar)
                pcd_obj_robot = np.concatenate([left_static, movable], axis=0)
                if ctx.enable_visibility_clipping:
                    pcd_obj_robot = ctx._post_clip_and_resample(pcd_obj_robot, current_frame)
                traj_pcds.append(pcd_obj_robot)

                current_frame += 1
                ############## 阶段 {skill-1} 结束 #############

            generated_episode = {
                "state": traj_states,
                "action": traj_actions,
                "point_cloud": traj_pcds
            }
            ############## 结束生成一个 episode ##############
            return generated_episode

        for obj_trans_vec in tqdm(trans_vectors):
            first_try = True
            while True:
                if first_try:
                    cur_trans_vec = obj_trans_vec
                else:
                    if ctx.gen_mode == 'random':
                        cur_trans_vec = ctx.generate_trans_vectors(ctx.object_trans_range, 1, mode="random")[0]
                    else:
                        cur_trans_vec = obj_trans_vec
                try:
                    generated_episode = _build_episode(cur_trans_vec)
                    generated_episodes.append(generated_episode)

                    if render_video:
                        vfunc = np.vectorize("{:.3f}".format)
                        video_name = f"{i}_obj[{np.round(cur_trans_vec[0], 3)},{np.round(cur_trans_vec[1], 3)}].mp4"
                        video_path = os.path.join(ctx.data_root, "videos", ctx.source_name, ctx.gen_name, video_name)
                        cam_name = getattr(ctx, 'video_camera', None) or getattr(ctx, 'visibility_camera', None) or 'head_camera'
                        if isinstance(cam_name, str) and cam_name.lower() in ['all', 'any']:
                            cams = list(getattr(ctx, '_source_camera', {}).keys())
                            cam_name = cams[0] if cams else 'head_camera'
                        try:
                            T = len(generated_episode["point_cloud"])
                            camera_params = [ctx._get_camera_params(str(cam_name), fi) for fi in range(T)]
                        except Exception:
                            camera_params = None
                        ctx.point_cloud_to_video(generated_episode["point_cloud"], video_path, camera_params=camera_params)
                    break
                except RuntimeError as e:
                    if str(e).startswith("IK_FAIL:"):
                        seed = ctx._reset_episode_seed()
                        cprint(
                            f"[WARN] 该 episode IK 失败（src={i}）。已重置种子={seed}，继续重试直到成功。",
                            'yellow'
                        )
                        first_try = False
                        continue
                    raise

    # 保存生成的 episodes
    save_path = os.path.join(ctx.data_root, "datasets", "generated", f"{ctx.source_name}_{ctx.gen_name}_{n_demos}.hdf5")
    ctx.save_episodes(generated_episodes, save_path)
