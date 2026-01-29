"""HDF5 IO helpers extracted from demogen.py."""
from __future__ import annotations

import glob
import os
import shutil
from typing import Any, Dict, Optional

import numpy as np
from termcolor import cprint


def validate_episode_l2(episode_path: str, source_h5_path: str, l2_threshold: float, active_arm: str = 'right') -> tuple:
    """
    验证单个 episode 的 IK L2 误差
    
    Args:
        episode_path: 生成的 episode HDF5 文件路径
        source_h5_path: 源数据 HDF5 文件路径
        l2_threshold: L2 阈值（超过则认为不合格）
        active_arm: 'left' 或 'right'
    
    Returns:
        (is_valid, avg_l2, max_l2): 是否合格，平均 L2，最大 L2
    """
    import h5py
    import numpy as np
    
    try:
        with h5py.File(source_h5_path, 'r') as src_f:
            src_joint = src_f['joint_action/vector'][()]
        
        with h5py.File(episode_path, 'r') as gen_f:
            gen_joint = gen_f['joint_action/vector'][()]
        
        # 提取目标手臂的关节角 (左臂 0:6, 右臂 7:13)
        if active_arm.lower() == 'right':
            src_arm = src_joint[:, 7:13]
            gen_arm = gen_joint[:, 7:13]
        else:
            src_arm = src_joint[:, 0:6]
            gen_arm = gen_joint[:, 0:6]
        
        # 计算 L2 误差
        l2_per_frame = np.linalg.norm(src_arm - gen_arm, axis=1)
        avg_l2 = float(np.mean(l2_per_frame))
        max_l2 = float(np.max(l2_per_frame))
        
        is_valid = (avg_l2 <= l2_threshold)
        
        return is_valid, avg_l2, max_l2
    
    except Exception as e:
        cprint(f"[ERROR] L2 验证失败: {e}", 'red')
        return False, float('inf'), float('inf')


def load_from_hdf5(ctx, hdf5_path: str) -> None:
    cprint(f"正在加载数据: {hdf5_path}", "blue")
    if not (str(hdf5_path).endswith('.hdf5') or str(hdf5_path).endswith('.h5')):
        raise RuntimeError(f"仅支持 HDF5，当前为: {hdf5_path}")

    try:
        import h5py
    except Exception:
        raise RuntimeError('加载 .hdf5 需要 h5py，请在环境中安装 h5py。')

    ctx._source_h5_path = os.path.expanduser(str(hdf5_path))
    ctx._source_endpose = None
    ctx._source_point_cloud_dtype = None
    ctx._source_camera = {}

    with h5py.File(os.path.expanduser(hdf5_path), 'r') as f:
        try:
            if 'observation' in f and isinstance(f['observation'], h5py.Group):
                obs = f['observation']
                for cam_name in obs.keys():
                    camg = obs[cam_name]
                    if not isinstance(camg, h5py.Group):
                        continue
                    entry = {}
                    for kk in ['intrinsic_cv', 'extrinsic_cv', 'cam2world_gl']:
                        if kk in camg:
                            entry[kk] = camg[kk][()]
                    if 'depth' in camg:
                        d = camg['depth']
                        if len(d.shape) >= 3:
                            entry['height'] = int(d.shape[1])
                            entry['width'] = int(d.shape[2])
                    if 'width' not in entry or 'height' not in entry:
                        entry['width'] = 320
                        entry['height'] = 240
                    ctx._source_camera[cam_name] = entry
        except Exception:
            ctx._source_camera = {}

        if 'endpose' not in f:
            raise KeyError('HDF5 缺少 "endpose" 数据集')
        state = f['endpose'][:]
        ctx._source_endpose = np.asarray(state)

        # PROBLEM FIX: action was aliased to state (endpose).
        # We try to load 'joint_action/vector' or 'action' if available to preserve joint info for IK seeding.
        joint_action = None
        if 'joint_action' in f:
            jg = f['joint_action']
            if isinstance(jg, h5py.Group) and 'vector' in jg:
                joint_action = jg['vector'][:]
        elif 'action' in f:
            joint_action = f['action'][:]
            
        # Default fallback if no action found
        action = np.asarray(state)
        
        # We store joint_action separately if possible

        if 'pointcloud' not in f:
            raise KeyError('HDF5 缺少 "pointcloud" 数据集')
        point_cloud = f['pointcloud'][:]
        try:
            ctx._source_point_cloud_dtype = np.asarray(point_cloud).dtype
        except Exception:
            ctx._source_point_cloud_dtype = None

        try:
            if hasattr(point_cloud, 'shape') and len(point_cloud.shape) >= 2:
                ctx._pcd_num = int(point_cloud.shape[1])
            else:
                ctx._pcd_num = 2048
        except Exception:
            ctx._pcd_num = 2048

        if 'episode_ends' in f:
            episode_ends = f['episode_ends'][:]
        else:
            episode_ends = np.array([state.shape[0]], dtype=np.int64)

        data_dict = {'state': state, 'action': action, 'point_cloud': point_cloud}
        if joint_action is not None:
             data_dict['joint_action'] = joint_action
             # PROBLEM FIX: ReplayBuffer might drop extra keys. Store in ctx explicitly for retrieval.
             ctx._source_joint_action = joint_action
        else:
             ctx._source_joint_action = None

        root = {
            'meta': {'episode_ends': episode_ends},
            'data': data_dict,
        }
        ctx.replay_buffer = ctx._replay_buffer_ctor(root)

    ctx.n_source_episodes = ctx.replay_buffer.n_episodes
    ctx.demo_name = os.path.basename(hdf5_path).split(".")[0]

    ee0 = ctx._infer_ee_xyz_start()
    try:
        side = 'right' if int(ee0) == 7 else 'left'
        cprint(f"[INFO] active_arm={getattr(ctx, 'active_arm', 'auto')} -> 使用 {side} endpose xyz 切片 [{ee0}:{ee0+3}]", 'yellow')
    except Exception:
        pass


def save_episodes(ctx, generated_episodes, save_dir: str) -> None:
    import h5py

    base_dir = save_dir.replace('.hdf5', '_episodes')
    overwrite = bool(getattr(ctx, 'overwrite_episodes', False))
    if overwrite and os.path.isdir(base_dir):
        cprint(f"[WARN] 覆盖已有输出目录: {base_dir}", "yellow")
        shutil.rmtree(base_dir, ignore_errors=True)
    os.makedirs(base_dir, exist_ok=True)
    cprint(f"Saving each episode to {base_dir}", "green")

    source_h5_path = getattr(ctx, '_source_h5_path', None)
    source_cache = None
    if source_h5_path and os.path.exists(source_h5_path):
        try:
            with h5py.File(source_h5_path, 'r') as sf:
                source_cache = {
                    'loop_counter': sf['loop_counter'][()] if 'loop_counter' in sf else None,
                    'loop_times': sf['loop_times'][()] if 'loop_times' in sf else None,
                    'object_pos': {},
                    'observation': {},
                }
                if 'object_pos' in sf:
                    for k in sf['object_pos'].keys():
                        source_cache['object_pos'][k] = sf['object_pos'][k][()]
                if 'observation' in sf:
                    for cam in sf['observation'].keys():
                        cg = sf['observation'][cam]
                        source_cache['observation'][cam] = {}
                        for kk in cg.keys():
                            source_cache['observation'][cam][kk] = cg[kk][()]
        except Exception:
            source_cache = None

    def _match_length(arr, T, axis0=True):
        if arr is None:
            return None
        a = np.asarray(arr)
        if not axis0:
            return a
        if a.shape == ():
            return a
        if a.shape[0] == T:
            return a
        if a.shape[0] > T:
            return a[:T]
        pad_len = T - a.shape[0]
        if a.shape[0] == 0:
            pad_val = np.zeros(a.shape[1:], dtype=a.dtype)
        else:
            pad_val = a[-1]
        pad = np.repeat(np.expand_dims(pad_val, 0), pad_len, axis=0)
        return np.concatenate([a, pad], axis=0)

    start_idx = 0
    if not overwrite:
        existing = glob.glob(os.path.join(base_dir, 'episode*.hdf5'))
        if existing:
            try:
                import re
                nums = []
                for p in existing:
                    m = re.search(r'episode(?:_)?(\d+)\.hdf5$', os.path.basename(p))
                    if m:
                        nums.append(int(m.group(1)))
                if nums:
                    start_idx = max(nums) + 1
                else:
                    start_idx = len(existing)
            except Exception:
                start_idx = len(existing)

    strict = bool(getattr(ctx, 'strict_output_match_source', False))

    def _cast_like(arr, ref):
        if not strict or ref is None:
            return np.asarray(arr)
        try:
            return np.asarray(arr, dtype=np.asarray(ref).dtype)
        except Exception:
            return np.asarray(arr)

    ref_endpose = getattr(ctx, '_source_endpose', None)
    ref_pcd_dtype = getattr(ctx, '_source_point_cloud_dtype', None)

    for rel_idx, ep in enumerate(generated_episodes):
        idx = start_idx + rel_idx
        ep_agent_pos = _cast_like(ep["state"], ref_endpose)
        ep_point_cloud = np.array(ep["point_cloud"])
        if strict and ref_pcd_dtype is not None:
            try:
                ep_point_cloud = np.asarray(ep_point_cloud, dtype=ref_pcd_dtype)
            except Exception:
                ep_point_cloud = np.asarray(ep_point_cloud)
        ep_action = np.array(ep["action"])
        T = ep_agent_pos.shape[0]
        ep_path = os.path.join(base_dir, f'episode{idx}.hdf5')

        with h5py.File(ep_path, 'w') as f:
            f.create_dataset('endpose', data=ep_agent_pos, compression='gzip')

            ja_grp = f.create_group('joint_action')
            try:
                legacy_synth = bool(getattr(ctx, 'synth_joint_action_from_endpose', False))
                backend = getattr(ctx, 'joint_action_synth_backend', None)
                backend = None if backend is None else str(backend).strip().lower()
                if not backend:
                    backend = 'ik' if legacy_synth else 'none'
                if backend not in ['none', 'ik']:
                    backend = 'none'

                if backend == 'ik':
                    init_qpos = None
                    if True: # Removed try-except for DEBUG
                        # 尝试从 action (如果它是 joint action) 获取"最能代表构型"的种子
                        # 由于 Source 数据前几帧可能是 0 (Waiting/Home)，直接用 Frame 0 可能误导 (导致全0解或无解)
                        # 策略：寻找前 30 帧中第一个非零 vector
                        if 'seed_qpos' in ep:
                             init_qpos = ep['seed_qpos']
                             print(f"DEBUG: Using Seed Qpos passed from augment: {init_qpos}")
                        elif 'action' in ep and len(ep['action']) > 0:
                             actions = ep['action']
                             aa = str(getattr(ctx, 'active_arm', 'auto')).lower()
                             is_right = (aa == 'right')
                             
                             seed_ac = None
                             # 搜索前 30 帧
                             search_limit = min(len(actions), 30)
                             for k in range(search_limit):
                                 vk = actions[k]
                                 
                                 # 提取 active arm joints (排除 gripper 和另一只手)
                                 # 假设 standard 14-dim structure: L(6) + G(1) + R(6) + G(1)
                                 curr_q = None
                                 if len(vk) >= 14:
                                      if is_right:
                                           curr_q = vk[7:13]
                                      else:
                                           curr_q = vk[0:6]
                                 
                                 if curr_q is not None and np.linalg.norm(curr_q) > 0.1:
                                      seed_ac = vk
                                      # print(f"Found non-zero seed at frame {k}")
                                      break
                             
                             # 如果都没找到 (说明前30帧都没动?)，再尝试随便找个中间的
                             if (seed_ac is None or (len(seed_ac)>=14 and 
                                 (np.linalg.norm(seed_ac[7:13])<1e-3 if is_right else np.linalg.norm(seed_ac[0:6])<1e-3))) \
                                 and len(actions) > 20:
                                  seed_ac = actions[20] # Force frame 20

                             if seed_ac is not None and len(seed_ac) >= 14:
                                  if is_right:
                                       init_qpos = seed_ac[7:13]
                                  else:
                                       init_qpos = seed_ac[0:6]
                                  print(f"DEBUG: Extracted seed qpos: {init_qpos}")
                    # except Exception:
                    #    pass
                        
                    ja_vec, ja_parts = ctx._synth_joint_action_vector_from_endpose(ep_agent_pos, init_qpos=init_qpos)
                else:
                    ja_vec = np.asarray(ep_action)
                    ja_parts = None

                layout = {
                    'order': ['left_arm', 'left_gripper', 'right_arm', 'right_gripper'],
                    'dims': {'left_arm': 6, 'left_gripper': 1, 'right_arm': 6, 'right_gripper': 1},
                }

                ja_grp.create_dataset('vector', data=ja_vec, compression='gzip')

                if ja_parts is not None:
                    for name, data in ja_parts.items():
                        try:
                            ja_grp.create_dataset(name, data=_match_length(data, T), compression='gzip')
                        except Exception:
                            pass
                if layout is not None and ja_vec.ndim == 2:
                    offset = 0
                    for name in layout['order']:
                        dim = int(layout['dims'][name])
                        if dim <= 0:
                            continue
                        if offset + dim <= ja_vec.shape[1]:
                            data = ja_vec[:, offset] if dim == 1 else ja_vec[:, offset:offset + dim]
                            try:
                                if name not in ja_grp:
                                    ja_grp.create_dataset(name, data=data, compression='gzip')
                            except Exception:
                                pass
                        offset += dim

                if layout is not None:
                    for name in layout['order']:
                        if name in ja_grp:
                            continue
                        dim = int(layout['dims'][name])
                        if dim <= 0:
                            continue
                        shape = (T,) if dim == 1 else (T, dim)
                        try:
                            ja_grp.create_dataset(name, data=np.zeros(shape, dtype=ja_vec.dtype), compression='gzip')
                        except Exception:
                            pass
            except Exception as e_ja:
                raise RuntimeError(
                    f"joint_action write failed for episode {idx}: {type(e_ja).__name__}: {str(e_ja)}"
                ) from e_ja

            if source_cache is not None and source_cache.get('loop_counter') is not None:
                lc = _match_length(source_cache['loop_counter'], T)
                f.create_dataset('loop_counter', data=lc, compression='gzip')
            else:
                f.create_dataset('loop_counter', data=np.zeros((T,), dtype=np.int64), compression='gzip')

            if source_cache is not None and source_cache.get('loop_times') is not None:
                f.create_dataset('loop_times', data=np.asarray(source_cache['loop_times']).astype(np.int32))
            else:
                f.create_dataset('loop_times', data=np.array(1, dtype=np.int32))

            obj_grp = f.create_group('object_pos')
            if source_cache is not None and source_cache.get('object_pos'):
                for name, val in source_cache['object_pos'].items():
                    v = _match_length(val, T)
                    obj_grp.create_dataset(name, data=v, compression='gzip')
            else:
                obj_name = None
                try:
                    obj_name = ctx.mask_names.get('object', None)
                except Exception:
                    obj_name = None
                if not obj_name:
                    obj_name = 'hammer'
                obj_grp.create_dataset(obj_name, data=np.zeros((T, 7), dtype=np.float32), compression='gzip')

            obs_grp = f.create_group('observation')
            for cam in ['head_camera', 'left_camera', 'right_camera']:
                cg = obs_grp.create_group(cam)
                if source_cache is not None and cam in source_cache.get('observation', {}):
                    src_cam = source_cache['observation'][cam]
                    for kk in ['cam2world_gl', 'depth', 'extrinsic_cv', 'intrinsic_cv', 'rgb']:
                        if kk not in src_cam:
                            continue
                        v = src_cam[kk]
                        if np.asarray(v).shape != () and np.asarray(v).ndim >= 1 and kk != 'rgb':
                            v = _match_length(v, T)
                        else:
                            v = _match_length(v, T)
                        try:
                            cg.create_dataset(kk, data=v, compression='gzip')
                        except Exception:
                            cg.create_dataset(kk, data=v)
                else:
                    cg.create_dataset('cam2world_gl', data=np.zeros((T, 4, 4), dtype=np.float32), compression='gzip')
                    try:
                        cg.create_dataset('depth', data=np.zeros((T, 240, 320), dtype=np.float64), compression='gzip')
                    except Exception:
                        cg.create_dataset('depth', data=np.zeros((T, 4, 4), dtype=np.float64), compression='gzip')
                    cg.create_dataset('extrinsic_cv', data=np.zeros((T, 3, 4), dtype=np.float32), compression='gzip')
                    cg.create_dataset('intrinsic_cv', data=np.zeros((T, 3, 3), dtype=np.float32), compression='gzip')
                    cg.create_dataset('rgb', data=np.zeros((T,), dtype='S1'))

            f.create_dataset('pointcloud', data=ep_point_cloud.astype(np.float32), compression='gzip')

        cprint(f'Saved: {ep_path}', 'cyan')
