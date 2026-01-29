import os
import json
import shutil

import numpy as np
from termcolor import cprint
from tqdm import tqdm

from utils.io import hdf5_io


def two_stage_augment(ctx, n_demos, render_video=False, gen_mode='random'):
    """
    DemoGen 的双物体任务增强实现。任务包含 4 个子阶段：
      (1) 运动1, (2) 技能1, (3) 运动2, (4) 技能2。
    TODO: 重构以支持任意数量的物体与操作阶段。
    """
    # 准备平移向量
    trans_vectors = []      # [n_demos, 6 (obj_xyz + targ_xyz)]
    if gen_mode == 'random':
        for _ in range(n_demos):
            obj_xyz = ctx.generate_trans_vectors(ctx.object_trans_range, 1, mode="random")[0]
            targ_xyz = ctx.generate_trans_vectors(ctx.target_trans_range, 1, mode="random")[0]
            trans_vectors.append(np.concatenate([obj_xyz, targ_xyz], axis=0))
    elif gen_mode == 'grid':
        def check_fourth_power(arr):
            fourth_roots = np.power(arr, 1/4)
            return np.isclose(fourth_roots, np.round(fourth_roots))
        assert check_fourth_power(n_demos), "n_demos must be a fourth power"
        sqrt_n_demos = int(np.sqrt(n_demos))
        obj_xyz = ctx.generate_trans_vectors(ctx.object_trans_range, sqrt_n_demos, mode="grid")
        targ_xyz = ctx.generate_trans_vectors(ctx.target_trans_range, sqrt_n_demos, mode="grid")
        for o_xyz in obj_xyz:
            for t_xyz in targ_xyz:
                trans_vectors.append(np.concatenate([o_xyz, t_xyz], axis=0))
    else:
        raise NotImplementedError

    generated_episodes = []
    ee_sl = ctx._ee_xyz_slice()
    # 遍历每个源演示
    for i in range(ctx.n_source_episodes):
        cprint(f"正在生成源示例 {i} 的演示", "blue")
        source_demo = ctx.replay_buffer.get_episode(i)
        
        # 提取 Seed Qpos (Problem 3 FIX)
        seed_qpos = None
        try:
             src_j = None
             # 优先使用上下文中直接加载的 joint_action (避免 ReplayBuffer 丢弃)
             if getattr(ctx, '_source_joint_action', None) is not None:
                 src_j = ctx._source_joint_action
                 # 注意：如果文件中含多个 Episode，这里假设是第 0 个或只有一个。
                 # 如果后续处理多 Episode 文件，需结合 replay_buffer.meta['episode_ends'] 切片。
                 if i > 0 and hasattr(ctx.replay_buffer, 'meta') and 'episode_ends' in ctx.replay_buffer.meta:
                     ends = ctx.replay_buffer.meta['episode_ends']
                     start = 0 if i == 0 else ends[i-1]
                     src_j = src_j[start:]
             
             # Fallback: 尝试从 episode dict 中获取
             if src_j is None:
                 if 'joint_action' in source_demo:
                     src_j = source_demo['joint_action']
                     if isinstance(src_j, dict) and 'vector' in src_j:
                         src_j = src_j['vector']
                 elif 'qpos' in source_demo:
                     src_j = source_demo['qpos']
                 elif 'observation' in source_demo and 'qpos' in source_demo['observation']:
                     src_j = source_demo['observation']['qpos']
             
             if src_j is not None:
                 aa = str(getattr(ctx, 'active_arm', 'auto')).lower()
                 is_right = (aa == 'right')
                 limit = min(len(src_j), 50)
                 for k in range(limit):
                      vk = src_j[k]
                      curr_q = None
                      # 假设 14 维或 7 维?
                      if len(vk) >= 14:
                          active_part = vk[7:13] if is_right else vk[0:6]
                          if np.linalg.norm(active_part) > 0.1:
                              seed_qpos = vk  # Capture FULL vector (14 dims)
                              break
                      # 如果只有单臂数据 7维?
                      elif len(vk) >= 6: 
                          curr_q = vk[:6] 
                          if np.linalg.norm(curr_q) > 0.1:
                              seed_qpos = curr_q
                              break
        except Exception:
             pass
        
        pcds = source_demo["point_cloud"]

        if ctx.use_manual_parsing_frames:
            skill_1_frame = ctx.parsing_frames["skill-1"]
            motion_2_frame = ctx.parsing_frames["motion-2"]
            skill_2_frame = ctx.parsing_frames["skill-2"]
        else:
            ee_poses = source_demo["state"][:, ee_sl]
            skill_1_frame, motion_2_frame, skill_2_frame = ctx.parse_frames_two_stage(pcds, i, ee_poses)
        print(f"技能1: {skill_1_frame}，运动2: {motion_2_frame}，技能2: {skill_2_frame}")

        pcd_obj = ctx.get_objects_pcd_from_sam_mask(pcds[0], i, "object")
        pcd_tar = ctx.get_objects_pcd_from_sam_mask(pcds[0], i, "target")
        # 若 SAM mask 后物体或目标ctx点云为空，则跳过该源演示
        if pcd_obj is None or pcd_obj.shape[0] == 0 or pcd_tar is None or pcd_tar.shape[0] == 0:
            cprint(f"[WARN] 跳过源示例 {i}：SAM mask 过滤后物体/目标点云为空。", 'yellow')
            continue

        obj_bbox = ctx.pcd_bbox(pcd_obj)
        tar_bbox = ctx.pcd_bbox(pcd_tar)

        # 按平移向量生成演示
        def _build_episode(obj_trans_vec, tar_trans_vec):
            # 若被操作物体（如锤子）未移动，则应保持 motion-2 之前动作与源演示一致。
            # 否则即使场景变化仅在目标上，策略也可能无法抓取。
            try:
                obj_static = bool(np.linalg.norm(np.asarray(obj_trans_vec, dtype=np.float32)) < 1e-6)
            except Exception:
                obj_static = False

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
                source_action = source_demo["action"][current_frame]
                if obj_static:
                    # 物体静止时，保持 action/state 完全一致。
                    traj_actions.append(source_action.copy())
                    state = source_demo["state"][current_frame].copy()
                    traj_states.append(state)
                    # trans_sofar 保持为零
                else:
                    if not ctx.use_linear_interpolation:
                        step_action = step_actions[j]

                    new_action = source_action.copy()
                    new_action[ee_sl] = step_action
                    traj_actions.append(new_action)
                    trans_this_frame = step_action - source_action[ee_sl]

                    trans_sofar[:3] += trans_this_frame[:3]

                    # "state" 和 "point_cloud" 应考虑累积平移
                    state = source_demo["state"][current_frame].copy()
                    state[ee_sl] += trans_sofar
                    traj_states.append(state)

                source_pcd = source_demo["point_cloud"][current_frame].copy()
                if ctx.enable_visibility_clipping:
                    # 预裁剪：移除相机后方点
                    source_pcd = ctx._clip_pcd_by_visibility(source_pcd, current_frame, mode='behind')
                pcd_obj, pcd_tar, pcd_robot = ctx.pcd_divide(source_pcd, [obj_bbox, tar_bbox])
                # visualizer.visualize_pointcloud(pcd_robot)
                pcd_obj = ctx.pcd_translate(pcd_obj, obj_trans_vec)
                pcd_tar = ctx.pcd_translate(pcd_tar, tar_trans_vec)
                left_static, robot_movable = ctx._split_left_static_points(pcd_robot)
                robot_movable = ctx.pcd_translate(robot_movable, trans_sofar)
                merged = np.concatenate([left_static, robot_movable, pcd_obj, pcd_tar], axis=0)
                if ctx.enable_visibility_clipping:
                    # 后裁剪：移除视锥外点，再重采样回固定 N
                    merged = ctx._post_clip_and_resample(merged, current_frame)
                traj_pcds.append(merged)

                current_frame += 1
            ############## 阶段 {motion-1} 结束 #############

            ############# 阶段 {skill-1} 开始 #############
            is_stage_motion2 = current_frame >= motion_2_frame
            while not is_stage_motion2:
                action = source_demo["action"][current_frame].copy()
                traj_actions.append(action)

                # "state" 和 "point_cloud" 应考虑累积平移
                state = source_demo["state"][current_frame].copy()
                state[ee_sl] += trans_sofar
                traj_states.append(state)

                source_pcd = source_demo["point_cloud"][current_frame].copy()
                if ctx.enable_visibility_clipping:
                    source_pcd = ctx._clip_pcd_by_visibility(source_pcd, current_frame, mode='behind')
                pcd_tar, pcd_obj_robot = ctx.pcd_divide(source_pcd, [tar_bbox])
                pcd_tar = ctx.pcd_translate(pcd_tar, tar_trans_vec)
                # 在 skill-1 中，物体被抓取，应随右臂一起移动。
                # 即使物体点落在左侧，也不应被当作静止点。
                extra_movable = None
                try:
                    extra_movable = np.all(pcd_obj_robot[:, :3] > obj_bbox[0], axis=1) & np.all(pcd_obj_robot[:, :3] < obj_bbox[1], axis=1)
                except Exception:
                    extra_movable = None
                left_static, movable = ctx._split_left_static_points(pcd_obj_robot, extra_movable_mask=extra_movable)
                movable = ctx.pcd_translate(movable, trans_sofar)
                merged = np.concatenate([left_static, movable, pcd_tar], axis=0)
                if ctx.enable_visibility_clipping:
                    merged = ctx._post_clip_and_resample(merged, current_frame)
                traj_pcds.append(merged)

                current_frame += 1
                is_stage_motion2 = current_frame >= motion_2_frame
            ############## 阶段 {skill-1} 结束 #############

            ############# 阶段 {motion-2} 开始 #############
            trans_togo = tar_trans_vec - obj_trans_vec
            start_pos = source_demo["state"][motion_2_frame][ee_sl]
            end_pos = source_demo["state"][skill_2_frame-1][ee_sl] + trans_togo

            total_steps = (skill_2_frame - motion_2_frame)
            if ctx.use_linear_interpolation:
                step_action = (end_pos - start_pos) / total_steps
            else:
                xy_stage_frame = skill_2_frame - motion_2_frame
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

            for k in range(total_steps):
                if not ctx.use_linear_interpolation:
                    step_action = step_actions[k]
                source_action = source_demo["action"][current_frame]
                new_action = source_action.copy()
                new_action[ee_sl] = step_action
                traj_actions.append(new_action)

                if ctx.use_linear_interpolation:
                    ratio = float(k + 1) / float(total_steps)
                    trans_sofar[:3] = trans_togo * ratio
                else:
                    # Use State difference instead of Action [ee_sl] because Action might be Joint space
                    src_state_curr = source_demo["state"][current_frame][ee_sl]
                    # Ensure we don't go out of bounds (though range limit protects us)
                    if current_frame + 1 < len(source_demo["state"]):
                        src_state_next = source_demo["state"][current_frame+1][ee_sl]
                        src_delta = src_state_next - src_state_curr
                    else:
                        src_delta = source_action[ee_sl] # Fallback

                    trans_this_frame = step_action - src_delta
                    trans_sofar[:3] += trans_this_frame[:3]

                # "state" 和 "point_cloud" 应考虑累积平移
                state = source_demo["state"][current_frame].copy()
                state[ee_sl] += trans_sofar
                traj_states.append(state)

                source_pcd = source_demo["point_cloud"][current_frame].copy()
                if ctx.enable_visibility_clipping:
                    source_pcd = ctx._clip_pcd_by_visibility(source_pcd, current_frame, mode='behind')
                pcd_tar, pcd_obj_robot = ctx.pcd_divide(source_pcd, [tar_bbox])
                pcd_tar = ctx.pcd_translate(pcd_tar, tar_trans_vec)
                extra_movable = None
                try:
                    extra_movable = np.all(pcd_obj_robot[:, :3] > obj_bbox[0], axis=1) & np.all(pcd_obj_robot[:, :3] < obj_bbox[1], axis=1)
                except Exception:
                    extra_movable = None
                left_static, movable = ctx._split_left_static_points(pcd_obj_robot, extra_movable_mask=extra_movable)
                movable = ctx.pcd_translate(movable, trans_sofar)
                merged = np.concatenate([left_static, movable, pcd_tar], axis=0)
                if ctx.enable_visibility_clipping:
                    merged = ctx._post_clip_and_resample(merged, current_frame)
                traj_pcds.append(merged)

                current_frame += 1
            ############## 阶段 {motion-2} 结束 #############

            ############# 阶段 {skill-2} 开始 #############
            later_frames = ctx.translate_all_frames(
                source_demo,
                tar_trans_vec,
                current_frame,
                state_xyz_start=int(getattr(ctx, '_ee_xyz_start', 0) or 0),
                arm_split_enabled=bool(getattr(ctx, 'arm_split_enabled', False)),
                arm_split_axis=str(getattr(ctx, 'arm_split_axis', 'x')),
                arm_split_value=float(getattr(ctx, 'arm_split_value', -0.05)),
                arm_split_left_is_less=bool(getattr(ctx, 'arm_split_left_is_less', True)),
            )
            if ctx.enable_visibility_clipping and later_frames.get('point_cloud', None) is not None:
                # 对后续帧做后裁剪（使用源数据对应帧号）
                pcds_later = later_frames['point_cloud']
                clipped = []
                for off in range(len(pcds_later)):
                    fi = current_frame + off
                    clipped.append(ctx._post_clip_and_resample(pcds_later[off], fi))
                later_frames['point_cloud'] = np.stack(clipped, axis=0)
            ############# 阶段 {skill-2} 结束 #############

            generated_episode = {
                "state": np.concatenate([traj_states, later_frames["state"]], axis=0) if len(traj_states) > 0 else later_frames["state"],
                "action": np.concatenate([traj_actions, later_frames["action"]], axis=0) if len(traj_actions) > 0 else later_frames["action"],
                "point_cloud": np.concatenate([traj_pcds, later_frames["point_cloud"]], axis=0) if len(traj_pcds) > 0 else later_frames["point_cloud"]
            }
            
            # 传递 Seed Qpos 给 hdf5_io / ik_synth
            if seed_qpos is not None:
                generated_episode["seed_qpos"] = seed_qpos


            # 缓存一些来源/调试信息，便于后续校验
            try:
                generated_episode["_demogen_meta"] = {
                    "source_demo_idx": int(i),
                    "obj_trans_vec": np.asarray(obj_trans_vec, dtype=np.float32),
                    "tar_trans_vec": np.asarray(tar_trans_vec, dtype=np.float32),
                    "skill_1_frame": int(skill_1_frame),
                    "motion_2_frame": int(motion_2_frame),
                    "skill_2_frame": int(skill_2_frame),
                    "obj_static": bool(obj_static),
                }
            except Exception:
                pass

            ############## 结束生成一个 episode ##############
            return generated_episode

        for trans_vec in tqdm(trans_vectors):
            first_try = True
            while True:
                if first_try:
                    obj_trans_vec = trans_vec[:3]
                    tar_trans_vec = trans_vec[3:6]
                else:
                    if ctx.gen_mode == 'random':
                        obj_trans_vec = ctx.generate_trans_vectors(ctx.object_trans_range, 1, mode="random")[0]
                        tar_trans_vec = ctx.generate_trans_vectors(ctx.target_trans_range, 1, mode="random")[0]
                    else:
                        obj_trans_vec = trans_vec[:3]
                        tar_trans_vec = trans_vec[3:6]
                try:
                    generated_episode = _build_episode(obj_trans_vec, tar_trans_vec)
                    
                    # L2 验证：检查生成的 joint_action 与源数据的差距
                    l2_threshold = float(getattr(ctx, 'ik_l2_threshold', 1.0))
                    if l2_threshold > 0:
                        try:
                            src_joint = ctx._source_joint_action if hasattr(ctx, '_source_joint_action') else None
                            if src_joint is None and 'joint_action' in source_demo:
                                src_joint = source_demo['joint_action']
                                if isinstance(src_joint, dict) and 'vector' in src_joint:
                                    src_joint = src_joint['vector']
                            
                            if src_joint is None:
                                raise ValueError("源数据 joint_action 未找到")
                            
                            gen_joint = generated_episode['joint_action']
                            if isinstance(gen_joint, dict) and 'vector' in gen_joint:
                                gen_joint = gen_joint['vector']
                            
                            # 计算活动臂的 L2 误差
                            aa = str(getattr(ctx, 'active_arm', 'auto')).lower()
                            if aa == 'right':
                                src_arm = src_joint[:, 7:13] if src_joint.ndim == 2 else src_joint[7:13]
                                gen_arm = gen_joint[:, 7:13] if gen_joint.ndim == 2 else gen_joint[7:13]
                            elif aa == 'left':
                                src_arm = src_joint[:, 0:6] if src_joint.ndim == 2 else src_joint[0:6]
                                gen_arm = gen_joint[:, 0:6] if gen_joint.ndim == 2 else gen_joint[0:6]
                            else:
                                # auto: 使用全部
                                src_arm = src_joint
                                gen_arm = gen_joint
                            
                            l2_per_frame = np.linalg.norm(src_arm - gen_arm, axis=1 if src_arm.ndim == 2 else 0)
                            avg_l2 = float(np.mean(l2_per_frame))
                            max_l2 = float(np.max(l2_per_frame))
                            
                            if avg_l2 > l2_threshold:
                                seed = ctx._reset_episode_seed()
                                cprint(
                                    f"[WARN] Episode L2={avg_l2:.3f} (max={max_l2:.3f}) > {l2_threshold}。"
                                    f"已重置种子={seed}，重新生成。",
                                    'yellow'
                                )
                                first_try = False
                                continue
                        except Exception as e:
                            if getattr(ctx, 'l2_precheck_warn', False):
                                cprint(f"[WARN] L2 预检查失败，已跳过：{e}", 'yellow')
                    
                    generated_episodes.append(generated_episode)

                    if render_video:
                        vfunc = np.vectorize("{:.3f}".format)
                        video_name = f"{i}_obj[{np.round(obj_trans_vec[0], 3)},{np.round(obj_trans_vec[1], 3)}]_tar[{np.round(tar_trans_vec[0], 3)},{np.round(tar_trans_vec[1], 3)}].mp4"
                        video_path = os.path.join(ctx.data_root, "videos", ctx.source_name, ctx.gen_name, video_name)
                        # 若可用则使用相机参数渲染（相机视角投影）。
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
                    
                    # 【完整重采样：立即保存并验证，不合格则重新生成】
                    l2_threshold = float(getattr(ctx, 'ik_l2_threshold', 0.9))
                    if l2_threshold > 0:
                        source_h5_path = getattr(ctx, '_source_h5_path', None)
                        active_arm = str(getattr(ctx, 'active_arm', 'right')).lower()
                        
                        if source_h5_path:
                            # 创建输出目录
                            base_dir = os.path.join(ctx.data_root, "datasets", "generated", f"{ctx.source_name}_{ctx.gen_name}_{n_demos}_episodes")
                            os.makedirs(base_dir, exist_ok=True)
                            
                            ep_idx = len(generated_episodes) - 1
                            ep_path = os.path.join(base_dir, f'episode{ep_idx}.hdf5')
                            
                            # 临时保存
                            temp_episodes = [generated_episode]
                            temp_save_path = os.path.join(ctx.data_root, "datasets", "generated", f"temp_episode.hdf5")
                            ctx.save_episodes(temp_episodes, temp_save_path)
                            
                            # 移动到目标位置
                            temp_episode_file = os.path.join(temp_save_path.replace('.hdf5', '_episodes'), 'episode0.hdf5')
                            if os.path.exists(temp_episode_file):
                                if os.path.exists(ep_path):
                                    os.remove(ep_path)
                                shutil.move(temp_episode_file, ep_path)
                                temp_dir = temp_save_path.replace('.hdf5', '_episodes')
                                if os.path.exists(temp_dir):
                                    shutil.rmtree(temp_dir, ignore_errors=True)
                                
                                # 验证 L2
                                is_valid, avg_l2, max_l2 = hdf5_io.validate_episode_l2(
                                    ep_path, source_h5_path, l2_threshold, active_arm
                                )
                                
                                if not is_valid:
                                    cprint(
                                        f"❌ Episode {ep_idx} L2={avg_l2:.3f} (max={max_l2:.3f}) > {l2_threshold}。"
                                        f"删除并重新生成...",
                                        'yellow'
                                    )
                                    os.remove(ep_path)
                                    generated_episodes.pop()  # 移除刚添加的不合格 episode
                                    
                                    # 重置种子并继续循环重新生成
                                    seed = ctx._reset_episode_seed()
                                    cprint(f"    重置种子={seed}，重新生成...", 'cyan')
                                    first_try = False
                                    continue
                                else:
                                    cprint(f"✅ Episode {ep_idx}: L2={avg_l2:.3f} (max={max_l2:.3f}) 合格", 'green')
                    
                    # ctx._examine_episode(generated_episode, aug_setting, i, obj_trans_vec, tar_trans_vec)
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
