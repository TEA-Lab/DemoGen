#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEMO_GEN_DIR="${ROOT_DIR}/demo_generation"

TASK="beat_block_hammer_loop_1"
GEN_RANGE="test"
GEN_MODE="random"

usage() {
  cat <<'EOF'
Usage:
  bbhl_demogen.sh <n_gen>
  bbhl_demogen.sh <n_gen> <render_video>

Args:
  n_gen          生成的合成数据数量（正整数）
  render_video   是否可视化视频: true|false|1|0|yes|no (可选)

Examples:
  bbhl_demogen.sh 100
  bbhl_demogen.sh 100 true
EOF
}

if [[ $# -eq 0 || $# -gt 2 ]]; then
  usage
  exit 1
fi

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

N_GEN="$1"
if ! [[ "$N_GEN" =~ ^[0-9]+$ ]] || [[ "$N_GEN" -le 0 ]]; then
  echo "[ERROR] n_gen 必须是正整数: $N_GEN"
  exit 1
fi

RENDER="False"
if [[ $# -eq 2 ]]; then
  case "$2" in
    true|True|1|yes|y)
      RENDER="True"
      ;;
    false|False|0|no|n)
      RENDER="False"
      ;;
    *)
      echo "[ERROR] render_video 必须是 true/false/1/0/yes/no"
      exit 1
      ;;
  esac
fi

echo "[BBHL] n_gen=${N_GEN}, render_video=${RENDER}"
DATA_ROOT="${ROOT_DIR}/data"
OUTPUT_BASE="${DATA_ROOT}/datasets/generated/${TASK}_${GEN_RANGE}_${N_GEN}"
EPISODE_DIR="${OUTPUT_BASE}_episodes"
VIS_DIR="${EPISODE_DIR}/visualizations"

if [[ -d "${EPISODE_DIR}" ]]; then
  echo "[清理] 删除旧合成数据目录: ${EPISODE_DIR}"
  rm -rf "${EPISODE_DIR}"
fi

if [[ -d "${VIS_DIR}" ]]; then
  echo "[清理] 删除旧可视化目录: ${VIS_DIR}"
  rm -rf "${VIS_DIR}"
fi

if [[ -f "${OUTPUT_BASE}.hdf5" ]]; then
  echo "[清理] 删除旧合成数据文件: ${OUTPUT_BASE}.hdf5"
  rm -f "${OUTPUT_BASE}.hdf5"
fi

cd "${DEMO_GEN_DIR}"

bash gen_demo.sh "${TASK}" "${GEN_RANGE}" "${GEN_MODE}" "${N_GEN}" "${RENDER}"
