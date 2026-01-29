#!/usr/bin/env bash
# DemoGen 统一配置脚本（按需修改）

# 任务配置
export DEMOGEN_TASK="beat_block_hammer_loop_1"
export DEMOGEN_TASK_NAME="beat_block_hammer_loop"
export DEMOGEN_TASK_CONFIG="loop1-8-all"

# 选择源 episode（空格分隔）
# 示例：单源 -> 0
export DEMOGEN_EPISODE_IDXS="0"

# 生成数量：总数（单源即为该源生成数量）
export DEMOGEN_TOTAL_GEN="100"

# 生成设置
export DEMOGEN_RANGE="test"
export DEMOGEN_MODE="random"
export DEMOGEN_RENDER="False"

# joint_action 合成后端（none | ik）
export DEMOGEN_JOINT_ACTION_BACKEND="ik"
export DEMOGEN_JA_PRESERVE_IF_ENDPOSE_SAME="1"
export DEMOGEN_ENDPOSE_SAME_EPS="1e-6"

# 路径
export DEMOGEN_ROBOTWIN_ROOT="/home/liaohaoran/code/RoboTwin"
export DEMOGEN_DATA_ROOT="/home/liaohaoran/code/DemoGen/data"

# 精简输出
export DEMOGEN_QUIET="1"
