# from re import T
# from turtle import st
# 强制使用 Agg 后端，解决 FigureCanvasTkAgg 无 tstring_rgb 报错
import matplotlib
matplotlib.use('Agg')
from utils.optional_imports import get_replay_buffer_ctor
# from regex import I
# import pcd_visualizer
import numpy as np
import copy
import os
import random
from termcolor import cprint
import imageio
from tqdm import tqdm
from utils import pcd_utils, ik_utils, pcd_pipeline, ik_synth, hdf5_io, debug_utils, augment_two_stage, augment_one_stage, demo_helpers, init_groups


class DemoGen:
    """
    DemoGen 类：用于生成增强的演示数据，支持单阶段和双阶段任务。

    初始化时需要配置对象 cfg，包含数据路径、IK 参数等。
    主要方法：
    - generate_demo(): 根据任务对象数量调用相应增强方法
    - one_stage_augment(): 单对象任务增强
    - two_stage_augment(): 双对象任务增强
    """

    def __init__(self, cfg):
        """
        初始化 DemoGen 实例。

        Args:
            cfg: 配置对象，包含所有必要参数

        Raises:
            FileNotFoundError: 如果源 HDF5 文件不存在
        """
        # 注入 replay buffer 构造函数
        self._replay_buffer_ctor = get_replay_buffer_ctor()

        # 初始化各模块
        init_groups.init_data_and_source(self, cfg)
        init_groups.init_masks_visibility_and_pcd(self, cfg)
        init_groups.init_generation_and_ik(self, cfg)

        # 加载源数据：只支持 HDF5 格式
        source_hdf5 = self._resolve_source_path()
        self._load_from_hdf5(source_hdf5)

    def _resolve_source_path(self) -> str:
        """
        解析源数据路径。

        Returns:
            str: 绝对路径的 HDF5 文件路径

        Raises:
            FileNotFoundError: 如果文件不存在
        """
        if self.source_path:
            source_hdf5 = os.path.expanduser(str(self.source_path))
            if not os.path.isabs(source_hdf5):
                source_hdf5 = os.path.join(self.data_root, source_hdf5)
        else:
            # 默认路径：data_root/datasets/source/{source_name}.hdf5
            source_dir = os.path.join(self.data_root, "datasets", "source")
            source_hdf5 = os.path.join(source_dir, f"{self.source_name}.hdf5")

        if not os.path.exists(source_hdf5):
            raise FileNotFoundError(f"源数据文件不存在: {source_hdf5}")

        return source_hdf5

    # 输入: None；输出: int（ee_xyz 起始索引）
    def _infer_ee_xyz_start(self):
        return demo_helpers.infer_ee_xyz_start(self)

    # 输入: None；输出: slice（ee_xyz 切片）
    def _ee_xyz_slice(self):
        s0 = int(getattr(self, '_ee_xyz_start', 0) or 0)
        return slice(s0, s0 + 3)

    def _reset_episode_seed(self) -> int:
        """
        重置随机种子（RoboTwin 风格）。

        Returns:
            int: 新生成的种子值
        """
        seed = int.from_bytes(os.urandom(4), byteorder='little', signed=False)
        np.random.seed(seed)
        random.seed(seed)

        # 如果有 torch，设置其种子
        try:
            import torch
            torch.manual_seed(seed)
        except ImportError:
            pass  # 可选依赖，不影响核心功能

        return seed

    def _ik_requires_validation(self) -> bool:
        """
        判断是否需要 IK 校验。

        Returns:
            bool: 如果 joint_action_synth_backend 为 'ik' 或 synth_joint_action_from_endpose 为 True，则需要校验
        """
        backend = getattr(self, 'joint_action_synth_backend', None)
        if backend is None:
            return bool(getattr(self, 'synth_joint_action_from_endpose', False))
        return str(backend).strip().lower() == 'ik'

    # 输入: ep_endpose(np.ndarray)；输出: None（校验失败会抛错）
    def _validate_episode_ik(self, ep_endpose: np.ndarray):
        """验证单个 episode 的 IK 合成；失败直接抛错。"""
        _ = self._synth_joint_action_vector_from_endpose(ep_endpose)

    # 输入: None；输出: IK 链对象
    def _get_ik_chain(self):
        return ik_synth.get_ik_chain(self)

    @staticmethod
    # 输入: urdf_path(str), end_link_name(str)；输出: base 元素信息
    def _infer_urdf_base_elements_for_end_link(urdf_path: str, end_link_name: str):
        return ik_utils.infer_urdf_base_elements_for_end_link(urdf_path, end_link_name)

    @staticmethod
    # 输入: roll, pitch, yaw(float)；输出: 旋转矩阵/表示
    def _euler_xyz_to_rot(roll: float, pitch: float, yaw: float):
        return ik_utils.euler_xyz_to_rot(roll, pitch, yaw)

    # 输入: ep_endpose(np.ndarray)；输出: 合成的关节动作向量
    def _synth_joint_action_vector_from_endpose(self, ep_endpose: np.ndarray, init_qpos: np.ndarray | None = None):
        return ik_synth.synth_joint_action_vector_from_endpose(self, ep_endpose, init_qpos)

    # 输入: hdf5_path(str)；输出: ReplayBuffer/加载结果
    def _load_from_hdf5(self, hdf5_path):
        return hdf5_io.load_from_hdf5(self, hdf5_path)

    # 输入: None；输出: 可见相机列表/集合
    def _get_visibility_cameras(self):
        return demo_helpers.get_visibility_cameras(self)

    # 输入: cam_name(str), frame_idx(int)；输出: (K, E, width, height) 或 None
    def _get_camera_params(self, cam_name: str, frame_idx: int):
        """Get (K, E, width, height) for a camera at a given frame index.

        K: (3,3) intrinsic
        E: (3,4) extrinsic (world->cam, CV convention as stored in RoboTwin)
        """
        cam = getattr(self, '_source_camera', {}).get(cam_name, None)
        if cam is None:
            return None
        K = cam.get('intrinsic_cv', None)
        E = cam.get('extrinsic_cv', None)
        if K is None or E is None:
            return None
        K = np.asarray(K)
        E = np.asarray(E)

        # Select per-frame matrices if time dimension exists
        if K.ndim == 3:
            fi = min(max(int(frame_idx), 0), K.shape[0] - 1)
            Kf = K[fi]
        else:
            Kf = K
        if E.ndim == 3:
            fi = min(max(int(frame_idx), 0), E.shape[0] - 1)
            Ef = E[fi]
        else:
            Ef = E

        width = int(cam.get('width', 320))
        height = int(cam.get('height', 240))
        return Kf.astype(np.float64), Ef.astype(np.float64), width, height

    def _split_left_static_points(self, pcd: np.ndarray, extra_movable_mask: np.ndarray | None = None):
        """
        使用轴阈值将点云分割为 (left_static, movable_rest)。

        设计用于另一手臂可见且应保持静态的情况。
        当启用时，平面左侧的点被视为静态。

        Args:
            pcd: (N,6) 点云
            extra_movable_mask: 可选布尔掩码 (N,)，指示即使在左侧也必须可移动的点（例如抓取对象点）。

        Returns:
            tuple: (left_static, movable_rest) 点云数组
        """
        if pcd is None or pcd.size == 0 or pcd.shape[0] == 0:
            return np.zeros((0, pcd.shape[1]), dtype=pcd.dtype), pcd

        if not bool(getattr(self, 'arm_split_enabled', False)):
            return np.zeros((0, pcd.shape[1]), dtype=pcd.dtype), pcd

        axis = str(getattr(self, 'arm_split_axis', 'x')).lower()
        axis_to_i = {'x': 0, 'y': 1, 'z': 2}
        ai = axis_to_i.get(axis, 0)
        split_v = float(getattr(self, 'arm_split_value', -0.05))
        left_is_less = bool(getattr(self, 'arm_split_left_is_less', True))

        coord = pcd[:, ai]
        left_mask = coord < split_v if left_is_less else coord > split_v

        if extra_movable_mask is not None:
            em = np.asarray(extra_movable_mask).astype(bool)
            if em.shape[0] == left_mask.shape[0]:
                left_mask = left_mask & (~em)

        left = pcd[left_mask]
        rest = pcd[~left_mask]
        return left, rest

    @staticmethod
    # 输入: pcd, mask, K, E, width, height, z_min；输出: 过滤后的点云
    def _filter_world_pcd_by_2d_mask(
        pcd: np.ndarray,
        mask: np.ndarray,
        K: np.ndarray,
        E: np.ndarray,
        width: int,
        height: int,
        z_min: float = 1e-6,
    ):
        return pcd_utils.filter_world_pcd_by_2d_mask(pcd, mask, K, E, width, height, z_min=z_min)

    @staticmethod
    # 输入: mask(np.ndarray|None), dilate_px(int)；输出: 膨胀后的 mask 或 None
    def _dilate_bool_mask(mask: np.ndarray | None, dilate_px: int) -> np.ndarray | None:
        return pcd_utils.dilate_bool_mask(mask, dilate_px)

    @staticmethod
    # 输入: pcd_xyz, K, E, width, height, mode, z_min；输出: 可见性 mask
    def _visibility_mask_world_pcd(pcd_xyz: np.ndarray, K: np.ndarray, E: np.ndarray, width: int, height: int,
                                  mode: str = 'frustum', z_min: float = 1e-6):
        return pcd_utils.visibility_mask_world_pcd(pcd_xyz, K, E, width, height, mode=mode, z_min=z_min)

    # 输入: pcd(np.ndarray), frame_idx(int), mode(str)；输出: 裁剪后的点云
    def _clip_pcd_by_visibility(self, pcd: np.ndarray, frame_idx: int, mode: str):
        return pcd_pipeline.clip_pcd_by_visibility(
            pcd,
            frame_idx,
            get_visibility_cameras=self._get_visibility_cameras,
            get_camera_params=self._get_camera_params,
            mode=mode,
        )

    @staticmethod
    # 输入: pcd(np.ndarray), target_n(int)；输出: 重采样点云
    def _resample_pcd_random(pcd: np.ndarray, target_n: int):
        return pcd_pipeline.resample_pcd_random(pcd, target_n)

    @staticmethod
    # 输入: xyz(np.ndarray), k(int), use_cuda(bool), random_start(bool)；输出: FPS 采样索引
    def _fps_indices_torch(xyz: np.ndarray, k: int, use_cuda: bool = True, random_start: bool = True):
        return pcd_pipeline.fps_indices_torch(xyz, k, use_cuda=use_cuda, random_start=random_start)

    # 输入: pcd(np.ndarray), target_n(int)；输出: 重采样点云
    def _resample_pcd(self, pcd: np.ndarray, target_n: int):
        return pcd_pipeline.resample_pcd(
            pcd,
            target_n,
            mode=str(getattr(self, 'pcd_sampling', 'fps')).lower(),
            fps_use_cuda=bool(getattr(self, 'pcd_fps_use_cuda', True)),
            fps_random_start=bool(getattr(self, 'pcd_fps_random_start', True)),
        )

    # 输入: pcd(np.ndarray), frame_idx(int)；输出: 裁剪并重采样后的点云
    def _post_clip_and_resample(self, pcd: np.ndarray, frame_idx: int):
        if not getattr(self, 'enable_visibility_clipping', False):
            return pcd
        return pcd_pipeline.post_clip_and_resample(
            pcd,
            frame_idx,
            clip_func=lambda p, fi: self._clip_pcd_by_visibility(p, fi, mode='frustum'),
            pcd_crop=bool(getattr(self, 'pcd_crop', False)),
            pcd_crop_bbox=getattr(self, 'pcd_crop_bbox', None),
            target_n=int(getattr(self, '_pcd_num', 2048)),
            sampling_mode=str(getattr(self, 'pcd_sampling', 'fps')).lower(),
            fps_use_cuda=bool(getattr(self, 'pcd_fps_use_cuda', True)),
            fps_random_start=bool(getattr(self, 'pcd_fps_random_start', True)),
        )
    
    def generate_trans_vectors(self, trans_range, n_demos, mode="random"):
        """
        生成平移向量数组。

        Args:
            trans_range: (2, 3) [[x_min, y_min, z_min], [x_max, y_max, z_max]]
            n_demos: int 生成的数量
            mode: str "random" 或 "grid"

        Returns:
            np.ndarray: (n_demos, 3) 平移向量

        Raises:
            ValueError: 如果 grid 模式下 n_demos 不是完全平方数
        """
        x_min, x_max, y_min, y_max = trans_range[0][0], trans_range[1][0], trans_range[0][1], trans_range[1][1]

        if mode == "grid":
            n_side = int(np.sqrt(n_demos))
            if n_side ** 2 != n_demos:
                raise ValueError("grid 模式下 n_demos 必须是完全平方数")
            x_values = [x_min + i / (n_side - 1) * (x_max - x_min) for i in range(n_side)]
            y_values = [y_min + i / (n_side - 1) * (y_max - y_min) for i in range(n_side)]
            xyz = [(x, y, 0) for x in x_values for y in y_values]
            return np.array(xyz)
        elif mode == "random":
            xyz = [(np.random.random() * (x_max - x_min) + x_min,
                    np.random.random() * (y_max - y_min) + y_min,
                    0) for _ in range(n_demos)]
            return np.array(xyz)
        else:
            raise NotImplementedError(f"不支持的 mode: {mode}")
        
    # 输入: offsets, trans_range, n_demos(int), mode(str)；输出: 平移向量数组 (n_total, 3)
    def generate_offset_trans_vectors(self, offsets, trans_range, n_demos, mode="grid"):
        """
        For each point (translation vector) generate n_demos in trans_range.
        points_pos: (2, n_points)
            [[x1, x2, ..., xn], [y1, y2, ..., yn]]
        # NOTE: Small-range offsets are used in the experiments in our paper. However, we later found it is 
            in many times unnecessary, if we add random jitter augmentations to the point clouds when training the policy.
        """
        trans_vectors = []

        for x_offset, y_offset in zip(offsets[0], offsets[1]):
            trans_range_offset = copy.deepcopy(trans_range)
            trans_range_offset[0][0] += x_offset
            trans_range_offset[1][0] += x_offset
            trans_range_offset[0][1] += y_offset
            trans_range_offset[1][1] += y_offset
            trans_vector = self.generate_trans_vectors(trans_range_offset, n_demos, mode)
            trans_vectors.append(trans_vector)

        return np.concatenate(trans_vectors, axis=0)
    
    # 输入: pcd, demo_idx(int), object_or_target(str), frame_idx(int), cam_name(str|None)；输出: 目标点云
    def get_objects_pcd_from_sam_mask(self, pcd, demo_idx, object_or_target="object", frame_idx: int = 0, cam_name: str = None):
        return demo_helpers.get_objects_pcd_from_sam_mask(
            self, pcd, demo_idx, object_or_target=object_or_target, frame_idx=frame_idx, cam_name=cam_name
        )
    
    # 输入: None；输出: None（生成 demo）
    def generate_demo(self):
        if self.task_n_object == 1:
            self.one_stage_augment(self.n_gen_per_source, self.render_video, self.gen_mode)
        elif self.task_n_object == 2:
            self.two_stage_augment(self.n_gen_per_source, self.render_video, self.gen_mode)
        else:
            raise NotImplementedError
        
    # 输入: pcds, demo_idx(int), ee_poses, distance_mode(str), thresholds；输出: 解析结果
    def parse_frames_two_stage(self, pcds, demo_idx, ee_poses, distance_mode="ee2pcd", threshold_1=0.8375, threshold_2=0.3, threshold_3=0.8376):
        return demo_helpers.parse_frames_two_stage(
            self,
            pcds,
            demo_idx,
            ee_poses,
            distance_mode=distance_mode,
            threshold_1=threshold_1,
            threshold_2=threshold_2,
            threshold_3=threshold_3,
        )

    # 输入: n_demos(int), render_video(bool), gen_mode(str)；输出: 生成结果
    def two_stage_augment(self, n_demos, render_video=False, gen_mode='random'):
        return augment_two_stage.two_stage_augment(self, n_demos, render_video=render_video, gen_mode=gen_mode)
        
    # 输入: pcds, demo_idx(int), ee_poses, distance_mode(str), threshold_1(float)；输出: 解析结果
    def parse_frames_one_stage(self, pcds, demo_idx, ee_poses, distance_mode="pcd2pcd", threshold_1=0.23):
        return demo_helpers.parse_frames_one_stage(
            self,
            pcds,
            demo_idx,
            ee_poses,
            distance_mode=distance_mode,
            threshold_1=threshold_1,
        )

    # 输入: n_demos(int), render_video(bool), gen_mode(str)；输出: 生成结果
    def one_stage_augment(self, n_demos, render_video=False, gen_mode='random'):
        return augment_one_stage.one_stage_augment(self, n_demos, render_video=render_video, gen_mode=gen_mode)

    # 输入: episode, aug_setting, episode_id, obj_trans, tar_trans；输出: None/调试输出
    def _examine_episode(self, episode, aug_setting, episode_id, obj_trans, tar_trans):
        return debug_utils.examine_episode(self, episode, aug_setting, episode_id, obj_trans, tar_trans)

    # 输入: demo_trajectory；输出: None/调试输出
    def _examine_actions(self, demo_trajectory):
        return debug_utils.examine_actions(self, demo_trajectory)

    # 输入: generated_episodes, save_dir(str)；输出: None/保存结果
    def save_episodes(self, generated_episodes, save_dir):
        return hdf5_io.save_episodes(self, generated_episodes, save_dir)

    @staticmethod
    # 输入: point_clouds, output_file(str), fps(int)；输出: None/视频文件
    def point_cloud_to_video(point_clouds, output_file, fps=15, *args, **kwargs):
        return pcd_utils.point_cloud_to_video(point_clouds, output_file, fps=fps, *args, **kwargs)

    @staticmethod
    # 输入: pcd, bbox_list；输出: 分割后的点云列表
    def pcd_divide(pcd, bbox_list):
        return pcd_utils.pcd_divide(pcd, bbox_list)

    @staticmethod
    # 输入: pcd, trans_vec；输出: 平移后的点云
    def pcd_translate(pcd, trans_vec):
        return pcd_utils.pcd_translate(pcd, trans_vec)

    @staticmethod
    # 输入: source_demo, trans_vec, start_frame, state_xyz_start, arm_split_*；输出: 平移后的 demo
    def translate_all_frames(
        source_demo,
        trans_vec,
        start_frame=0,
        *,
        state_xyz_start: int = 0,
        arm_split_enabled: bool = False,
        arm_split_axis: str = 'x',
        arm_split_value: float = -0.05,
        arm_split_left_is_less: bool = True,
    ):
        return pcd_utils.translate_all_frames(
            source_demo,
            trans_vec,
            start_frame=start_frame,
            state_xyz_start=state_xyz_start,
            arm_split_enabled=arm_split_enabled,
            arm_split_axis=arm_split_axis,
            arm_split_value=arm_split_value,
            arm_split_left_is_less=arm_split_left_is_less,
        )

    @staticmethod
    # 输入: pcd1, pcd2；输出: Chamfer 距离
    def chamfer_distance(pcd1, pcd2):
        return pcd_utils.chamfer_distance(pcd1, pcd2)
    
    @staticmethod
    # 输入: target_point, point_cloud；输出: 平均距离
    def average_distance_to_point_cloud(target_point, point_cloud):
        return pcd_utils.average_distance_to_point_cloud(target_point, point_cloud)
    
    @staticmethod
    # 输入: pcd, relax(bool)；输出: bbox
    def pcd_bbox(pcd, relax=False):
        return pcd_utils.pcd_bbox(pcd, relax=relax)
