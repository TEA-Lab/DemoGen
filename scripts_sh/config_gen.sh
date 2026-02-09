#!/usr/bin/env bash
# DemoGen 统一配置脚本（按需修改）

# 任务配置
export DEMOGEN_TASK="beat_block_hammer_loop_1"
export DEMOGEN_TASK_NAME="beat_block_hammer_loop"
export DEMOGEN_TASK_CONFIG="loop1-8-all"

# 选择源 episode（空格分隔）
# 示例：单源 -> 0
export DEMOGEN_EPISODE_IDXS="8 16 24 40"

# 生成数量：总数（仅在未显式指定每源数量时使用）
export DEMOGEN_TOTAL_GEN="400"
# 每个源生成数量（优先级高于 TOTAL_GEN）
export DEMOGEN_N_GEN_PER_SOURCE="100"

# 生成设置
export DEMOGEN_RANGE="train"
export DEMOGEN_MODE="random"
export DEMOGEN_RENDER="False"

# joint_action 合成后端（none | ik）
export DEMOGEN_JOINT_ACTION_BACKEND="ik"
export DEMOGEN_JA_PRESERVE_IF_ENDPOSE_SAME="1"
export DEMOGEN_ENDPOSE_SAME_EPS="1e-6"

# 路径
export DEMOGEN_ROBOTWIN_ROOT="/home/liaohaoran/code/RoboTwin"
export DEMOGEN_DATA_ROOT="/home/liaohaoran/code/DemoGen/data"
# Hardcode mask root to ensure correct path resolution
export DEMOGEN_MASK_ROOT="/home/liaohaoran/code/DemoGen/data/sam_mask/beat_block_hammer_loop_1"

# 精简输出
export DEMOGEN_QUIET="1"
