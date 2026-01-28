"""IK synthesis helpers extracted from demogen.py."""
from __future__ import annotations

import math
import os
from typing import Tuple

import numpy as np
import transforms3d as t3d

from . import ik_utils


def get_ik_chain(ctx):
    if getattr(ctx, '_ik_chain', None) is not None:
        return ctx._ik_chain
    try:
        from ikpy.chain import Chain  # type: ignore
    except Exception as e:
        raise RuntimeError(
            'synth_joint_action_from_endpose=True 需要 ikpy，但当前环境未安装。'
            '请在 demogen 环境中执行: pip install ikpy'
        ) from e

    urdf = os.path.expanduser(str(getattr(ctx, 'ik_urdf_path', '')))
    if not os.path.isabs(urdf):
        urdf = os.path.join(ctx.data_root, urdf)
    if not os.path.exists(urdf):
        raise FileNotFoundError(f"未找到 IK URDF: {urdf}")

    base_elements = None
    try:
        if getattr(ctx, 'ik_base_elements', None):
            base_elements = list(getattr(ctx, 'ik_base_elements'))
        elif getattr(ctx, 'ik_end_link_name', None):
            base_elements = ik_utils.infer_urdf_base_elements_for_end_link(urdf, str(ctx.ik_end_link_name))
    except Exception as e:
        from termcolor import cprint

        cprint(f"[WARN] 从 URDF 推断 ik_base_elements 失败：{e}。回退为完整链。", 'yellow')
        base_elements = None

    if base_elements is not None and len(base_elements) >= 2:
        chain = Chain.from_urdf_file(urdf, base_elements=base_elements, base_element_type='link')
    else:
        chain = Chain.from_urdf_file(urdf)

    # 兜底：即使 base_elements 未生效，也强制截断到指定末端链接
    end_link_name = getattr(ctx, 'ik_end_link_name', None)
    if end_link_name:
        try:
            end_link_name = str(end_link_name)
            link_names = [str(getattr(lk, 'name', '')) for lk in chain.links]

            def _map_end_name(name: str) -> str | None:
                if name in link_names:
                    return name
                # 常见 URDF 约定：link6 vs joint6
                if name.startswith('link'):
                    alt = 'joint' + name[len('link'):]
                    if alt in link_names:
                        return alt
                if name.startswith('joint'):
                    alt = 'link' + name[len('joint'):]
                    if alt in link_names:
                        return alt
                # 末尾数字兜底匹配
                import re
                m = re.search(r'(\d+)$', name)
                if m:
                    suf = m.group(1)
                    for ln in link_names:
                        if ln.endswith(suf):
                            return ln
                return None

            mapped = _map_end_name(end_link_name)
            if mapped is not None:
                end_idx = link_names.index(mapped)
                chain = Chain(
                    links=chain.links[:end_idx + 1],
                    active_links_mask=chain.active_links_mask[:end_idx + 1],
                    name=chain.name,
                )
            else:
                from termcolor import cprint
                cprint(f"[WARN] ik_end_link_name='{end_link_name}' 不在链中，未截断。", 'yellow')
        except Exception as e:
            from termcolor import cprint
            cprint(f"[WARN] 截断 IK 链失败：{e}", 'yellow')

    rev_all = [i for i, lk in enumerate(chain.links) if getattr(lk, 'joint_type', None) == 'revolute']
    if getattr(ctx, 'ik_revolute_joint_names', None):
        name_set = set([str(x) for x in ctx.ik_revolute_joint_names])
        rev_idxs = [i for i in rev_all if str(getattr(chain.links[i], 'name', '')) in name_set]
    else:
        dof = int(getattr(ctx, 'ik_arm_dof', 6) or 6)
        rev_idxs = rev_all[:dof] if (dof > 0 and len(rev_all) > dof) else rev_all

    if not rev_idxs:
        raise RuntimeError(f"IK 链未选中任何转动关节。rev_all={len(rev_all)}")

    mask = [False] * len(chain.links)
    for i in rev_idxs:
        mask[i] = True
    chain.active_links_mask = mask

    bounds = []
    for i in rev_idxs:
        lk = chain.links[i]
        b = getattr(lk, 'bounds', None)
        if b is None:
            lo = getattr(lk, 'lower_bound', None)
            hi = getattr(lk, 'upper_bound', None)
            if lo is not None and hi is not None:
                b = (float(lo), float(hi))
        if b is not None:
            try:
                b = (float(b[0]), float(b[1]))
            except Exception:
                b = None
        bounds.append(b)

    ctx._ik_chain = chain
    ctx._ik_rev_idxs = list(rev_idxs)
    ctx._ik_rev_bounds = list(bounds)

    ctx._ik_world_from_base_R = None
    ctx._ik_world_from_base_t = None
    ctx._ik_world_from_base_rms = None
    return ctx._ik_chain


def synth_joint_action_vector_from_endpose(ctx, ep_endpose: np.ndarray, init_qpos: np.ndarray | None = None):
    ep_endpose = np.asarray(ep_endpose)
    T = int(ep_endpose.shape[0])

    left_arm = np.zeros((T, 6), dtype=np.float32)
    right_arm = np.zeros((T, 6), dtype=np.float32)
    left_grip = np.zeros((T,), dtype=np.float32)
    right_grip = np.zeros((T,), dtype=np.float32)

    try:
        if ep_endpose.ndim == 2 and ep_endpose.shape[1] >= 7:

            left_grip = ep_endpose[:, 6].astype(np.float32).reshape(-1)
        if ep_endpose.ndim == 2 and ep_endpose.shape[1] >= 14:
            right_grip = ep_endpose[:, 13].astype(np.float32).reshape(-1)
    except Exception:
        pass

    def _get_ik_mats(side: str):
        if side == 'left':
            G = np.asarray(getattr(ctx, 'ik_global_trans_matrix_left', np.eye(3)), dtype=np.float64).reshape(3, 3)
            D = np.asarray(getattr(ctx, 'ik_delta_matrix_left', np.eye(3)), dtype=np.float64).reshape(3, 3)
            bias = float(getattr(ctx, 'ik_gripper_bias_left', 0.0))
            robot_pose = getattr(ctx, 'ik_robot_pose_left', None)
        else:
            G = np.asarray(getattr(ctx, 'ik_global_trans_matrix_right', np.eye(3)), dtype=np.float64).reshape(3, 3)
            D = np.asarray(getattr(ctx, 'ik_delta_matrix_right', np.eye(3)), dtype=np.float64).reshape(3, 3)
            bias = float(getattr(ctx, 'ik_gripper_bias_right', 0.0))
            robot_pose = getattr(ctx, 'ik_robot_pose_right', None)
        
        # 预计算 world_to_base 变换
        T_world_to_base = np.eye(4, dtype=np.float64)
        if robot_pose is not None:
            try:
                rp = np.asarray(robot_pose, dtype=np.float64).reshape(-1)
                # [x, y, z, qw, qx, qy, qz]
                if len(rp) >= 7:
                    t_base = rp[:3]
                    q_base = rp[3:7]  # qw, qx, qy, qz
                    R_base = ik_utils.quat2mat(q_base) # assumes qw, qx, qy, qz input
                    
                    T_base_to_world = np.eye(4, dtype=np.float64)
                    T_base_to_world[:3, :3] = R_base
                    T_base_to_world[:3, 3] = t_base
                    
                    T_world_to_base = np.linalg.inv(T_base_to_world)
            except Exception as e:
                from termcolor import cprint
                cprint(f"[WARN] 解析 ik_robot_pose_{side} 失败: {e}", "yellow")
        
        if bool(getattr(ctx, "ik_debug", False)):
            print(f"DEBUG: side={side}, robot_pose={robot_pose}, T_w2b={T_world_to_base[:3,3]}")

        return G, D, bias, T_world_to_base

    def _inverse_endpose(pos: np.ndarray, rpy: np.ndarray | None, side: str):
        if pos is None:
            return pos, rpy
        pos = np.asarray(pos, dtype=np.float64).reshape(3)
        
        # 1. World -> Base 变换
        G, D, bias, T_world_to_base = _get_ik_mats(side)



        
        # 对位置应用逆变换
        pos_h = np.array([*pos, 1.0], dtype=np.float64)
        pos_base = (T_world_to_base @ pos_h)[:3]
        
        # 此时 pos_base 是相对于机器人基座的坐标
        # 下面继续应用原来的逻辑 (Global Trans, Delta, Gripper Bias) 
        # 注意: 原逻辑中的 "pos" 是期望的末端位置，这里的 pos_base 就是这个值
        
        if rpy is None:
            # 仅位置变换
            is_endpose = bool(getattr(ctx, 'ik_is_endpose', True))
            offset = float(getattr(ctx, 'ik_gripper_offset', 0.12))
            dis = bias if is_endpose else (bias - offset)
            # 如果没有旋转信息，我们只能假设末端没有额外的旋转偏移，或者直接用 pos_base 解算
            # 这是一个简化的处理，实际 IK 求解时可能只需要 target_position
            return pos_base, None

        rpy = np.asarray(rpy, dtype=np.float64).reshape(3)
        R_end_world = ik_utils.euler_xyz_to_rot(float(rpy[0]), float(rpy[1]), float(rpy[2]))
        
        # 对旋转应用逆变换 T_world_to_base
        R_world_to_base = T_world_to_base[:3, :3]
        R_end_base = R_world_to_base @ R_end_world
        
        try:
            R_gd = np.asarray(G @ D, dtype=np.float64).reshape(3, 3)
            # 这里的 R_ee 是指 URDF 定义下的 End-Effector 姿态
            R_ee = R_end_base @ np.linalg.inv(R_gd)
        except Exception:
            R_ee = R_end_base
            
        is_endpose = bool(getattr(ctx, 'ik_is_endpose', True))
        offset = float(getattr(ctx, 'ik_gripper_offset', 0.12))
        dis = bias if is_endpose else (bias - offset)
        
        # 沿当前的末端方向回退一段距离 (gripper bias)
        # 注意: 这里的 R_end_base 是当前末端在基座系下的姿态
        pos_ee = pos_base - (R_end_base @ np.array([dis, 0.0, 0.0], dtype=np.float64))
        
        try:
            rpy_ee = np.asarray(t3d.euler.mat2euler(R_ee), dtype=np.float64)
        except Exception:
            # fallback: 如果转换失败，使用变换后的 rpy (虽然可能定义不同)
            # 这里需要 mat2euler，如果失败则返回 None 或原始值
            rpy_ee = np.asarray(t3d.euler.mat2euler(R_end_base), dtype=np.float64)
            
        return pos_ee, rpy_ee

    aa = str(getattr(ctx, 'active_arm', 'auto')).lower()
    if aa in ['left', 'right']:
        active_side = aa
    else:
        active_side = 'right' if int(getattr(ctx, '_ee_xyz_start', 0) or 0) == 7 else 'left'

    # Handle dual-arm init_qpos
    ik_seed_q = None
    if init_qpos is not None:
        # Check if full vector (14) or single arm (6/7)
        if len(init_qpos) >= 14:
            if active_side == 'right':
                left_arm[:] = init_qpos[0:6]
                ik_seed_q = init_qpos[7:13]
            else:
                right_arm[:] = init_qpos[7:13]
                ik_seed_q = init_qpos[0:6]
        else:
            ik_seed_q = init_qpos

    chain = get_ik_chain(ctx)
    rev_idxs = list(getattr(ctx, '_ik_rev_idxs', None) or [])
    rev_bounds = list(getattr(ctx, '_ik_rev_bounds', None) or [None] * len(rev_idxs))
    if not rev_idxs:
        rev_idxs = [i for i, lk in enumerate(chain.links) if getattr(lk, 'joint_type', None) == 'revolute']
        rev_bounds = [None] * len(rev_idxs)

    dof_expect = int(getattr(ctx, 'ik_arm_dof', 6) or 6)
    if dof_expect > 0 and len(rev_idxs) != dof_expect:
        from termcolor import cprint

        cprint(f"[WARN] IK 选中的转动关节数 = {len(rev_idxs)}（期望 {dof_expect}）。", 'yellow')

    def _make_init(q6: np.ndarray):
        # 优先使用传入的 init_qpos (ik_seed_q) 作为第一帧的种子
        if ik_seed_q is not None:
             # print(f"DEBUG_IK_SEED: {ik_seed_q}")
             # 安全检查维度
             if len(ik_seed_q) == len(rev_idxs):
                  # Map init_qpos (which corresponds to rev_idxs) to full chain init
                  init = np.zeros((len(chain.links),), dtype=np.float64)
                  for ii, qi in zip(rev_idxs, ik_seed_q.tolist()):
                       init[ii] = float(qi)
                  return init

        init = np.zeros((len(chain.links),), dtype=np.float64)
        for ii, qi in zip(rev_idxs, q6.tolist()):
            init[ii] = float(qi)
        return init

    def _unwrap_to_nearest(q: np.ndarray, ref: np.ndarray):
        q = np.asarray(q, dtype=np.float64).reshape(-1)
        ref = np.asarray(ref, dtype=np.float64).reshape(-1)
        if q.shape != ref.shape:
            return q
        two_pi = 2.0 * math.pi
        k = np.round((ref - q) / two_pi)
        return q + k * two_pi

    def _clip_limits(q: np.ndarray):
        if not bool(getattr(ctx, 'ik_clip_to_limits', True)):
            return q
        q = np.asarray(q, dtype=np.float64).reshape(-1)
        for j in range(min(len(q), len(rev_bounds))):
            b = rev_bounds[j]
            if b is None:
                continue
            lo, hi = b
            if np.isfinite(lo) and np.isfinite(hi) and hi > lo:
                q[j] = float(np.clip(q[j], lo, hi))
        return q

    q6 = np.zeros((len(rev_idxs),), dtype=np.float64)
    init_pos = _make_init(q6)
    prev_q6 = np.array(q6, copy=True)

    for t in range(T):
        if active_side == 'right':
            pos = ep_endpose[t, 7:10].astype(np.float64)
            rpy_raw = ep_endpose[t, 10:13].astype(np.float64) if ep_endpose.shape[1] >= 13 else None
        else:
            pos = ep_endpose[t, 0:3].astype(np.float64)
            rpy_raw = ep_endpose[t, 3:6].astype(np.float64) if ep_endpose.shape[1] >= 6 else None

        pos, rpy_ee = _inverse_endpose(pos, rpy_raw, active_side)
        # 硬编码：强制使用姿态约束 (只要源数据包含姿态信息)
        rpy = rpy_ee

        try:
            # 已经不需要下面这段逻辑了，因为我们已经在 _get_ik_mats 里通过 ik_robot_pose 处理了基座变换
            # 保持向后兼容：如果原来设定了奇怪的 _ik_world_from_base_R，可能会重复变换
            # 但鉴于 DemoGen 原逻辑里这些通常是 None，我们可以注释掉或仅保留纯平移备用
            pass
            # Rwb = getattr(ctx, '_ik_world_from_base_R', None)
            # twb = getattr(ctx, '_ik_world_from_base_t', None)
            # if Rwb is not None and twb is not None:
            #     Rwb = np.asarray(Rwb, dtype=np.float64).reshape(3, 3)
            #     twb = np.asarray(twb, dtype=np.float64).reshape(3)
            #     pos = (Rwb.T @ (pos - twb)).astype(np.float64)
        except Exception:
            pass

        try:
            if bool(getattr(ctx, "ik_debug", False)) and (t == 0 or t == 50):
                print(f"DEBUG IK Frame {t}: pos={pos}")
                if rpy is not None:
                    R_debug = ik_utils.euler_xyz_to_rot(float(rpy[0]), float(rpy[1]), float(rpy[2]))
                    print(f"DEBUG IK Frame {t}: rot=\n{R_debug}")
                print(f"DEBUG IK Frame {t}: seed={init_pos}")
                print(f"DEBUG IK Frame {t}: chain_last={chain.links[-1].name}")

            if rpy is not None:
                R = ik_utils.euler_xyz_to_rot(float(rpy[0]), float(rpy[1]), float(rpy[2]))
                sol = chain.inverse_kinematics(
                    target_position=pos,
                    target_orientation=R,
                    orientation_mode='all',
                    initial_position=init_pos,
                )
            else:
                sol = chain.inverse_kinematics(
                    target_position=pos,
                    initial_position=init_pos,
                )
            sol = np.asarray(sol, dtype=np.float64)
            if bool(getattr(ctx, "ik_debug", False)) and (t == 0 or t == 50):
                print(f"DEBUG IK Frame {t}: solution_full={sol}")
            q6 = sol[rev_idxs]

            if bool(getattr(ctx, 'ik_unwrap', True)):
                q6 = _unwrap_to_nearest(q6, prev_q6)

            q6 = _clip_limits(q6)

            for ii, qi in zip(rev_idxs, q6.tolist()):
                sol[ii] = float(qi)
            init_pos = sol
            prev_q6 = np.array(q6, copy=True)
        except Exception as e:
            raise RuntimeError(
                f"IK_FAIL: frame={t}, active_side={active_side}, pos={pos.tolist()}"
            ) from e

        if active_side == 'right':
            right_arm[t, :len(q6)] = q6.astype(np.float32)
        else:
            left_arm[t, :len(q6)] = q6.astype(np.float32)

    vector = np.concatenate(
        [left_arm, left_grip.reshape(T, 1), right_arm, right_grip.reshape(T, 1)],
        axis=1,
    ).astype(np.float32)
    parts = {
        'left_arm': left_arm,
        'left_gripper': left_grip,
        'right_arm': right_arm,
        'right_gripper': right_grip,
    }
    return vector, parts
