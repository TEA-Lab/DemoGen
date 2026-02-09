import numpy as np
from termcolor import cprint


def init_data_and_source(ctx, cfg):
    """数据源与基础参数相关初始化。"""
    ctx.data_root = cfg.data_root
    ctx.source_name = cfg.source_name
    strict = bool(getattr(cfg, 'strict_config', False))

    # 覆盖输出目录（避免重复运行追加 episode）
    try:
        ctx.overwrite_episodes = bool(getattr(cfg, 'overwrite_episodes', False))
    except Exception:
        ctx.overwrite_episodes = False

    # 可选：允许直接指定源数据路径（HDF5）
    # 避免在缺少预期 HDF5 时触发交互式输入。
    ctx.source_path = None
    try:
        ctx.source_path = getattr(cfg, 'source_path', None)
    except Exception:
        ctx.source_path = None
    if strict:
        if ctx.source_path is None or str(ctx.source_path).strip() == "":
            raise ValueError("strict_config=True 时必须显式提供 source_path。")

    ctx.task_n_object = cfg.task_n_object
    ctx.use_linear_interpolation = cfg.use_linear_interpolation
    ctx.interpolate_step_size = cfg.interpolate_step_size

    ctx.use_manual_parsing_frames = cfg.use_manual_parsing_frames
    ctx.parsing_frames = cfg.parsing_frames
    ctx.mask_names = cfg.mask_names


def init_masks_visibility_and_pcd(ctx, cfg):
    """mask、可见性裁剪与点云采样相关初始化。"""
    strict = bool(getattr(cfg, 'strict_config', False))
    # 可选：SAM mask 对应的相机（例如 'head_camera'）。
    # 未设置时依次回退到 visibility_camera / video_camera / 'head_camera'。
    try:
        ctx.mask_camera = getattr(cfg, 'mask_camera', None)
    except Exception:
        ctx.mask_camera = None
    if strict and (ctx.mask_camera is None or str(ctx.mask_camera).strip() == ""):
        raise ValueError("strict_config=True 时必须显式提供 mask_camera。")
    if ctx.mask_camera is None or str(ctx.mask_camera).strip() == "":
        ctx.mask_camera = 'head_camera'

    # 将 SAM mask 膨胀 N 像素（只在过滤时生效，不会修改 mask 文件）。
    # 简化：一个整数同时作用于 object/target。
    md = getattr(cfg, 'mask_dilate_px', 0)
    try:
        v = int(md) if md is not None else 0
    except Exception:
        v = 0
    ctx.mask_dilate_px = {'object': v, 'target': v}

    # 已加载的 SAM mask 缓存：key=(mask_demo_idx, 'object'/'target') -> bool mask
    ctx._sam_mask_cache = {}

    # 可选：将可见的左臂/夹爪点云分离并保持静止。
    # 适用于单臂数据集且另一只手臂在相机中可见的场景。
    # 默认关闭以保持历史行为。
    try:
        ctx.arm_split_enabled = bool(getattr(cfg, 'arm_split_enabled', False))
    except Exception:
        ctx.arm_split_enabled = False
    try:
        ctx.arm_split_axis = str(getattr(cfg, 'arm_split_axis', 'x')).lower()
    except Exception:
        ctx.arm_split_axis = 'x'
    try:
        ctx.arm_split_value = float(getattr(cfg, 'arm_split_value', -0.05))
    except Exception:
        ctx.arm_split_value = -0.05
    try:
        # 若为 True：left_mask = coord < split_value；否则 left_mask = coord > split_value
        ctx.arm_split_left_is_less = bool(getattr(cfg, 'arm_split_left_is_less', True))
    except Exception:
        ctx.arm_split_left_is_less = True

    # mask 索引映射（支持 per-demo 映射）
    try:
        ctx.mask_demo_idx_offset = int(getattr(cfg, 'mask_demo_idx_offset', 0) or 0)
    except Exception:
        ctx.mask_demo_idx_offset = 0
    try:
        _ids = getattr(cfg, 'mask_demo_ids', None)
    except Exception:
        _ids = None
    if _ids is None or (isinstance(_ids, (list, tuple)) and len(_ids) == 0):
        ctx.mask_demo_ids = None
    else:
        try:
            ctx.mask_demo_ids = [int(x) for x in list(_ids)]
        except Exception:
            ctx.mask_demo_ids = None

    # 可见性裁剪设置（简化默认值）
    ctx.enable_visibility_clipping = True
    ctx.visibility_camera = getattr(cfg, 'visibility_camera', 'head_camera')

    # 点云采样策略（简化默认值）
    try:
        ctx.pcd_sampling = getattr(cfg, 'pcd_sampling', None)
    except Exception:
        ctx.pcd_sampling = None
    if strict and (ctx.pcd_sampling is None or str(ctx.pcd_sampling).strip() == ""):
        raise ValueError("strict_config=True 时必须显式提供 pcd_sampling。")
    if ctx.pcd_sampling is None or str(ctx.pcd_sampling).strip() == "":
        ctx.pcd_sampling = 'fps'

    try:
        ctx.pcd_fps_use_cuda = bool(getattr(cfg, 'pcd_fps_use_cuda', False))
    except Exception:
        ctx.pcd_fps_use_cuda = False
    try:
        ctx.pcd_fps_random_start = bool(getattr(cfg, 'pcd_fps_random_start', True))
    except Exception:
        ctx.pcd_fps_random_start = True
    if strict:
        if getattr(cfg, 'pcd_fps_use_cuda', None) is None:
            raise ValueError("strict_config=True 时必须显式提供 pcd_fps_use_cuda。")
        if getattr(cfg, 'pcd_fps_random_start', None) is None:
            raise ValueError("strict_config=True 时必须显式提供 pcd_fps_random_start。")

    # 可选的 bbox 裁剪（对齐 RoboTwin Camera.pcd_crop / pcd_crop_bbox）
    try:
        ctx.pcd_crop = bool(getattr(cfg, 'pcd_crop', False))
    except Exception:
        ctx.pcd_crop = False
    try:
        ctx.pcd_crop_bbox = np.array(getattr(
            cfg,
            'pcd_crop_bbox',
            [[-0.6, -0.35, 0.7401], [0.6, 0.35, 2.0]]
        ), dtype=np.float32)
    except Exception:
        ctx.pcd_crop_bbox = np.array([[-0.6, -0.35, 0.7401], [0.6, 0.35, 2.0]], dtype=np.float32)


def init_generation_and_ik(ctx, cfg):
    """生成参数与 IK 相关初始化。"""
    ctx.gen_name = cfg.generation.range_name
    ctx.object_trans_range = cfg.trans_range[ctx.gen_name]["object"]
    ctx.target_trans_range = cfg.trans_range[ctx.gen_name]["target"]

    ctx.n_gen_per_source = cfg.generation.n_gen_per_source
    ctx.render_video = cfg.generation.render_video
    if ctx.render_video:
        cprint("[NOTE] 已启用渲染视频。单条轨迹渲染约需 ~10 秒。", "yellow")
    ctx.gen_mode = cfg.generation.mode

    # 尽量严格匹配输出的 dtype/shape 与源 HDF5。
    # 开启后会将关键数据集强制转换为源 dtype。
    try:
        ctx.strict_output_match_source = bool(getattr(cfg, 'strict_output_match_source', True))
    except Exception:
        ctx.strict_output_match_source = True

    # action/state 固定策略：state 对应 endpose，action 直接等于 endpose（无配置、无推断）

    # 可选：用 IK 从合成后的 endpose 合成 RoboTwin 的 joint_action/vector。
    # DP3 的 process_data.py 会把 joint_action/vector 写入 HDF5 的 state/action 作为监督信号。
    # 若合成数据仅修改 endpose/pointcloud 而 vector 沿用源数据，训练会学成“固定轨迹”。
    try:
        ctx.synth_joint_action_from_endpose = bool(getattr(cfg, 'synth_joint_action_from_endpose', False))
    except Exception:
        ctx.synth_joint_action_from_endpose = False

    # joint_action 合成后端：none | ik
    # - 为兼容旧配置：若 synth_joint_action_from_endpose=True 且未显式指定 backend，则默认 ik。
    try:
        _backend = getattr(cfg, 'joint_action_synth_backend', None)
        ctx.joint_action_synth_backend = None if _backend is None else str(_backend).strip().lower()
    except Exception:
        ctx.joint_action_synth_backend = None
    if not ctx.joint_action_synth_backend:
        ctx.joint_action_synth_backend = 'ik' if bool(ctx.synth_joint_action_from_endpose) else 'none'
    if ctx.joint_action_synth_backend not in ['none', 'ik']:
        cprint(f"[WARN] 未知 joint_action_synth_backend='{ctx.joint_action_synth_backend}'，回退为 'none'。", 'yellow')
        ctx.joint_action_synth_backend = 'none'
    ctx.ik_urdf_path = cfg.ik_urdf_path
    if ctx.ik_urdf_path is None or str(ctx.ik_urdf_path).strip() == "":
        raise ValueError("ik_urdf_path 不能为空，请在配置中显式指定。")

    # IK 链配置（可选，适用于非 UR5 的机构如 ARX-X5）
    # - ik_end_link_name：指定末端执行器链接（如 ARX-X5 的 'link6'），
    #   避免使用 URDF 最末端（可能是手指/相机，导致 IK 错位）。
    # - ik_base_elements：直接提供 ikpy 的 base_elements（base_element_type='link' 时为链接名列表）。
    # - ik_revolute_joint_names：按名称显式选择手臂关节（URDF/ikpy 链中的关节名）。
    # - ik_arm_dof：回退为链上前 N 个转动关节。
    ctx.ik_end_link_name = cfg.ik_end_link_name
    _be = getattr(cfg, 'ik_base_elements', None)
    ctx.ik_base_elements = None if _be is None else [str(x) for x in list(_be)]
    _jn = cfg.ik_revolute_joint_names
    ctx.ik_revolute_joint_names = None if _jn is None else [str(x) for x in list(_jn)]
    ctx.ik_arm_dof = int(cfg.ik_arm_dof)
    ctx.ik_unwrap = bool(getattr(cfg, 'ik_unwrap', True))
    ctx.ik_clip_to_limits = bool(getattr(cfg, 'ik_clip_to_limits', True))
    # ctx.ik_use_orientation is now unused (hardcoded in ik_synth.py), 
    # but let's keep it safe with a default or removal.
    ctx.ik_use_orientation = bool(getattr(cfg, 'ik_use_orientation', True))
    # RoboTwin endpose 逆变换配置（用于将 endpose 恢复到 EE pose 再 IK）
    # endpose = R_ee * G * D, p_end = p_ee + R_end * [dis, 0, 0]
    # 其中 dis = gripper_bias（is_endpose=True）或 gripper_bias-0.12（is_endpose=False）
    ctx.ik_is_endpose = bool(cfg.ik_is_endpose)
    ctx.ik_gripper_offset = float(cfg.ik_gripper_offset)
    # 左/右臂的 global_trans_matrix 与 delta_matrix（必须显式配置，如未配置则默认为 Identity）
    ctx.ik_global_trans_matrix_left = np.asarray(getattr(cfg, 'ik_global_trans_matrix_left', np.eye(3)), dtype=np.float64)
    ctx.ik_global_trans_matrix_right = np.asarray(getattr(cfg, 'ik_global_trans_matrix_right', np.eye(3)), dtype=np.float64)
    ctx.ik_delta_matrix_left = np.asarray(getattr(cfg, 'ik_delta_matrix_left', np.eye(3)), dtype=np.float64)
    ctx.ik_delta_matrix_right = np.asarray(getattr(cfg, 'ik_delta_matrix_right', np.eye(3)), dtype=np.float64)
    # 左/右臂 gripper_bias（必须显式配置）
    ctx.ik_gripper_bias_left = float(cfg.ik_gripper_bias_left)
    ctx.ik_gripper_bias_right = float(cfg.ik_gripper_bias_right)
    
    # IK 质量控制：L2 误差阈值（> 阈值则重新生成）
    ctx.ik_l2_threshold = float(getattr(cfg, 'ik_l2_threshold', 1.0))

    # 机器人基座 Pose（RoboTwin 风格）
    ctx.ik_robot_pose_left = getattr(cfg, 'ik_robot_pose_left', None)
    ctx.ik_robot_pose_right = getattr(cfg, 'ik_robot_pose_right', None)

    ctx._ik_chain = None
    ctx._ik_rev_idxs = None
    ctx._ik_rev_bounds = None

    # 决定 `state/endpose` 中哪一侧末端 xyz 作为可控 EE。
    # RoboTwin endpose 通常为 14D：left(7) + right(7)。单臂任务可能一侧静止。
    # 选项：'auto'（默认）、'left'、'right'。
    try:
        ctx.active_arm = str(getattr(cfg, 'active_arm', 'auto')).lower()
    except Exception:
        ctx.active_arm = 'auto'
    if ctx.active_arm not in ['auto', 'left', 'right']:
        ctx.active_arm = 'auto'
    # 将在加载数据后推断。
    ctx._ee_xyz_start = 0
