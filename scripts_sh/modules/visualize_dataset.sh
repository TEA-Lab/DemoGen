#!/usr/bin/env bash
# Visualize generated dataset after generation finishes.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/../common.sh"

step "生成后可视化（随机抽样最多 20 条）"

usage() {
  cat >&2 <<'EOF'
Usage:
  bash visualize_dataset.sh --demogen_task <hydra_config_base> [--dataset_dir /abs/path/to/_episodes] \
    [--max_samples 20] [--seed 0]
EOF
}

DEMOGEN_TASK=""
DATASET_DIR=""
MAX_SAMPLES="20"
SEED=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --demogen_task) DEMOGEN_TASK="$2"; shift 2;;
    --dataset_dir) DATASET_DIR="$2"; shift 2;;
    --max_samples) MAX_SAMPLES="$2"; shift 2;;
    --seed) SEED="$2"; shift 2;;
    -h|--help) usage; exit 0;;
    *) die "Unknown arg: $1 (use -h)";;
  esac
done

[[ -n "${DEMOGEN_TASK}" ]] || { usage; die "--demogen_task is required"; }

CFG_LINES="$(query_demogen_cfg "${DEMOGEN_TASK}")"
# shellcheck disable=SC1090
source <(echo "${CFG_LINES}")

GEN_ROOT="${DEMOGEN_DATA_ROOT}/datasets/generated"

if [[ -z "${DATASET_DIR}" ]]; then
  # Pick latest dataset for this source_name
  latest_dir=$(ls -td "${GEN_ROOT}/${source_name}"*_episodes 2>/dev/null | head -n 1 || true)
  if [[ -z "${latest_dir}" ]]; then
    die "未找到生成数据目录：${GEN_ROOT}/${source_name}*_episodes"
  fi
  DATASET_DIR="${latest_dir}"
fi

[[ -d "${DATASET_DIR}" ]] || die "dataset_dir 不存在：${DATASET_DIR}"

export AUTO_VIS_DATASET="${DATASET_DIR}"
export AUTO_VIS_MAX_SAMPLES="${MAX_SAMPLES}"
if [[ -n "${SEED}" ]]; then
  export AUTO_VIS_SEED="${SEED}"
fi

log "可视化数据集：" "${DATASET_DIR}"
log "抽样数量：" "${AUTO_VIS_MAX_SAMPLES}"
if [[ -n "${AUTO_VIS_SEED:-}" ]]; then
  log "随机种子：" "${AUTO_VIS_SEED}"
fi

run_in_demogen_env python3 "${DEMOGEN_REPO_ROOT}/demo-generation/tools/auto_visualize_dataset.py"

ok "可视化完成：${DATASET_DIR}/visualizations"
