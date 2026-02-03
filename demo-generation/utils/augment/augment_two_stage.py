import os
import json
import shutil
import glob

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
    saved_by_temp = False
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
            ee_poses = source_demo["end_pose"][:, ee_sl]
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
            traj_pcds = []
            
            # --- 重构核心：统一使用 end_pose ---
            traj_end_poses = []


            ############# 阶段 {motion-1} 开始 #############
            # 此阶段目标：从初始位置平滑插值到 skill-1 的起始位置
            
            # 初始 end_pose
            # 注意：源数据的第0帧 action 通常是零或无意义的，因此从 state 中推断初始位置
            initial_end_pose = source_demo["end_pose"][0][ee_sl].copy()
            
            # 目标 end_pose
            target_end_pose_m1 = source_demo["end_pose"][skill_1_frame - 1][ee_sl].copy() + obj_trans_vec
            
            # 总位移和步数
            total_displacement_m1 = target_end_pose_m1 - initial_end_pose
            num_steps_m1 = skill_1_frame
            
            current_end_pose = initial_end_pose.copy()

            for j in range(num_steps_m1):
                if obj_static:
                    # 物体静止时，保持 end_pose 与源数据一致
                    new_end_pose_xyz = source_demo["end_pose"][current_frame][ee_sl].copy()
                else:
                    # 线性插值计算当前帧的 end_pose
                    ratio = (j + 1) / num_steps_m1
                    new_end_pose_xyz = initial_end_pose + total_displacement_m1 * ratio

                full_end_pose = source_demo["end_pose"][current_frame].copy()
                full_end_pose[ee_sl] = new_end_pose_xyz
                traj_end_poses.append(full_end_pose)
                current_end_pose = new_end_pose_xyz

                # --- 点云变换 ---
                # trans_sofar 代表了当前帧 end_pose 相对于源轨迹的偏移量
                trans_sofar = current_end_pose - source_demo["end_pose"][current_frame][ee_sl]
                
                source_pcd = source_demo["point_cloud"][current_frame].copy()
                if ctx.enable_visibility_clipping:
                    source_pcd = ctx._clip_pcd_by_visibility(source_pcd, current_frame, mode='behind')
                
                pcd_obj, pcd_tar, pcd_robot = ctx.pcd_divide(source_pcd, [obj_bbox, tar_bbox])
                pcd_obj = ctx.pcd_translate(pcd_obj, obj_trans_vec)
                pcd_tar = ctx.pcd_translate(pcd_tar, tar_trans_vec)
                left_static, robot_movable = ctx._split_left_static_points(pcd_robot)
                robot_movable = ctx.pcd_translate(robot_movable, trans_sofar)
                
                merged = np.concatenate([left_static, robot_movable, pcd_obj, pcd_tar], axis=0)
                if ctx.enable_visibility_clipping:
                    merged = ctx._post_clip_and_resample(merged, current_frame)
                traj_pcds.append(merged)

                current_frame += 1
            ############## 阶段 {motion-1} 结束 #############

            ############# 阶段 {skill-1} 开始 #############
            # 此阶段，物体被抓取，end_pose 相对源数据有固定偏移
            trans_sofar_at_skill1_start = traj_end_poses[-1][ee_sl] - source_demo["end_pose"][skill_1_frame - 1][ee_sl]

            while current_frame < motion_2_frame:
                # end_pose 在源数据基础上叠加固定的偏移
                new_end_pose_xyz = source_demo["end_pose"][current_frame][ee_sl].copy() + trans_sofar_at_skill1_start
                full_end_pose = source_demo["end_pose"][current_frame].copy()
                full_end_pose[ee_sl] = new_end_pose_xyz
                traj_end_poses.append(full_end_pose)

                # --- 点云变换 ---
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
                # 整个右臂+锤子都跟随偏移
                movable = ctx.pcd_translate(movable, trans_sofar_at_skill1_start)
                
                merged = np.concatenate([left_static, movable, pcd_tar], axis=0)
                if ctx.enable_visibility_clipping:
                    merged = ctx._post_clip_and_resample(merged, current_frame)
                traj_pcds.append(merged)

                current_frame += 1
            ############## 阶段 {skill-1} 结束 #############

            ############# 阶段 {motion-2} 开始 #############
            # 此阶段目标：从当前位置平滑插值到 skill-2 的起始位置
            
            # 起始 end_pose
            start_end_pose_m2 = traj_end_poses[-1][ee_sl].copy()
            
            # 目标 end_pose
            target_end_pose_m2 = source_demo["end_pose"][skill_2_frame][ee_sl].copy() + tar_trans_vec
            
            # 总位移和步数
            total_displacement_m2 = target_end_pose_m2 - start_end_pose_m2
            num_steps_m2 = skill_2_frame - motion_2_frame

            for k in range(num_steps_m2):
                # 线性插值计算当前帧的 end_pose
                ratio = (k + 1) / num_steps_m2
                new_end_pose_xyz = start_end_pose_m2 + total_displacement_m2 * ratio
                full_end_pose = source_demo["end_pose"][current_frame].copy()
                full_end_pose[ee_sl] = new_end_pose_xyz
                traj_end_poses.append(full_end_pose)

                # --- 点云变换 ---
                # trans_sofar 代表了当前帧 end_pose 相对于源轨迹的偏移量
                trans_sofar = new_end_pose_xyz - source_demo["end_pose"][current_frame][ee_sl]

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
            # 此阶段，物体和机械臂一起运动，相对源数据有固定偏移
            trans_sofar_at_skill2_start = traj_end_poses[-1][ee_sl] - source_demo["end_pose"][skill_2_frame][ee_sl]

            while current_frame < len(source_demo["end_pose"]):
                new_end_pose_xyz = source_demo["end_pose"][current_frame][ee_sl].copy() + trans_sofar_at_skill2_start
                full_end_pose = source_demo["end_pose"][current_frame].copy()
                full_end_pose[ee_sl] = new_end_pose_xyz
                traj_end_poses.append(full_end_pose)

                # --- 点云变换 ---
                source_pcd = source_demo["point_cloud"][current_frame].copy()
                if ctx.enable_visibility_clipping:
                    source_pcd = ctx._clip_pcd_by_visibility(source_pcd, current_frame, mode='behind')
                
                # 在这个阶段，锤子和积木块都可能被移动，但我们的增强只针对目标（积木块）
                # 因此，我们只平移目标点云，机械臂+锤子点云则根据 end_pose 偏移进行平移
                pcd_tar, pcd_obj_robot = ctx.pcd_divide(source_pcd, [tar_bbox])
                pcd_tar = ctx.pcd_translate(pcd_tar, tar_trans_vec)
                
                extra_movable = None
                try:
                    extra_movable = np.all(pcd_obj_robot[:, :3] > obj_bbox[0], axis=1) & np.all(pcd_obj_robot[:, :3] < obj_bbox[1], axis=1)
                except Exception:
                    extra_movable = None

                left_static, movable = ctx._split_left_static_points(pcd_obj_robot, extra_movable_mask=extra_movable)
                movable = ctx.pcd_translate(movable, trans_sofar_at_skill2_start)
                
                merged = np.concatenate([left_static, movable, pcd_tar], axis=0)
                if ctx.enable_visibility_clipping:
                    merged = ctx._post_clip_and_resample(merged, current_frame)
                traj_pcds.append(merged)
                
                current_frame += 1
            ############# 阶段 {skill-2} 结束 #############

            # --- 最终数据组装 ---
            final_end_poses = np.array(traj_end_poses)
            
            # 确保长度与源数据一致
            if len(final_end_poses) != len(source_demo["end_pose"]):
                cprint(f"[WARN] 生成的轨迹长度 {len(final_end_poses)} 与源数据 {len(source_demo['end_pose'])} 不匹配，将进行截断或填充。", "yellow")
                min_len = min(len(final_end_poses), len(source_demo["end_pose"]))
                final_end_poses = final_end_poses[:min_len]
                traj_pcds = traj_pcds[:min_len]

            generated_episode = {
                "end_pose": final_end_poses,
                "point_cloud": np.array(traj_pcds)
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

                            # 追加编号：避免覆盖已有 episode
                            ep_idx = len(generated_episodes) - 1
                            if not bool(getattr(ctx, 'overwrite_episodes', False)):
                                try:
                                    import re
                                    existing = glob.glob(os.path.join(base_dir, 'episode*.hdf5'))
                                    nums = []
                                    for p in existing:
                                        m = re.search(r'episode(?:_)?(\d+)\.hdf5$', os.path.basename(p))
                                        if m:
                                            nums.append(int(m.group(1)))
                                    if nums:
                                        ep_idx = max(nums) + 1
                                except Exception:
                                    pass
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
                                saved_by_temp = True
                    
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

    # 保存生成的 episodes
    # 若已通过临时文件+L2校验逐条写入，则无需再次整批写入，避免重复。
    if not saved_by_temp:
        save_path = os.path.join(ctx.data_root, "datasets", "generated", f"{ctx.source_name}_{ctx.gen_name}_{n_demos}.hdf5")
        ctx.save_episodes(generated_episodes, save_path)
