#!/usr/bin/env bash
# Batch run generation for episodes whose masks are ready.
set -euo pipefail

MODULE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${MODULE_DIR}/../common.sh"

step "脚本说明：批量执行生成（仅对 mask 已就绪的 episode 运行 DemoGen）"

usage() {
  cat >&2 <<'EOF'
Usage:
  bash batch_gen.sh \
    --demogen_task <hydra_config_base> \
    --task_name <robotwin_task> --task_config <robotwin_cfg> \
    --start <int> --end <int> \
    [--n_gen <int>] \
    [--skip_missing_masks] \
    [--no_mask_check]

By default, if any episode is missing masks, the script will stop with error.
With --skip_missing_masks, it will skip those episodes.

Positional style (RoboTwin-like):
  bash batch_gen.sh <demogen_task> <task_name> <task_config> <start> <end> [skip_missing_masks]
EOF
}

DEMOGEN_TASK=""
TASK_NAME=""
TASK_CONFIG=""
START=""
END=""
N_GEN=""
SKIP="0"
NO_CHECK="0"

# Positional style: <demogen_task> <task_name> <task_config> <start> <end> [skip_missing_masks]
if [[ $# -gt 0 ]] && [[ "${1}" != -* ]]; then
  DEMOGEN_TASK="$1"; shift || true
  TASK_NAME="${1:-}"; shift || true
  TASK_CONFIG="${1:-}"; shift || true
  START="${1:-}"; shift || true
  END="${1:-}"; shift || true
  if [[ "${1:-}" == "skip_missing_masks" ]]; then
    SKIP="1"; shift || true
  fi
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --demogen_task) DEMOGEN_TASK="$2"; shift 2;;
    --task_name) TASK_NAME="$2"; shift 2;;
    --task_config) TASK_CONFIG="$2"; shift 2;;
    --start) START="$2"; shift 2;;
    --end) END="$2"; shift 2;;
    --n_gen) N_GEN="$2"; shift 2;;
    --skip_missing_masks) SKIP="1"; shift 1;;
    --no_mask_check) NO_CHECK="1"; shift 1;;
    -h|--help) usage; exit 0;;
    *) echo "Unknown arg: $1" >&2; usage; exit 2;;
  esac
done

[[ -n "${DEMOGEN_TASK}" && -n "${TASK_NAME}" && -n "${TASK_CONFIG}" && -n "${START}" && -n "${END}" ]] || { usage; exit 2; }

for ((i=START; i<=END; i++)); do
  step "[batch_gen] 正在处理 episode_idx=${i}"

  if [[ "${NO_CHECK}" = "1" ]]; then
    log "[batch_gen] 跳过 mask 检查（--no_mask_check）"
    GEN_ARGS=(
      --demogen_task "${DEMOGEN_TASK}"
      --task_name "${TASK_NAME}"
      --task_config "${TASK_CONFIG}"
      --episode_idx "${i}"
      --stage gen
    )
    if [[ -n "${N_GEN}" ]]; then GEN_ARGS+=(--n_gen "${N_GEN}"); fi
    bash "${MODULE_DIR}/../demogen.sh" "${GEN_ARGS[@]}"
    continue
  fi

  if bash "${MODULE_DIR}/wait_mask.sh" --demogen_task "${DEMOGEN_TASK}" --mask_idx "${i}" --check_only >/dev/null 2>&1; then
    GEN_ARGS=(
      --demogen_task "${DEMOGEN_TASK}"
      --task_name "${TASK_NAME}"
      --task_config "${TASK_CONFIG}"
      --episode_idx "${i}"
      --stage gen
    )
    if [[ -n "${N_GEN}" ]]; then GEN_ARGS+=(--n_gen "${N_GEN}"); fi
    bash "${MODULE_DIR}/../demogen.sh" "${GEN_ARGS[@]}"
  else
    if [[ "${SKIP}" = "1" ]]; then
      warn "[batch_gen] 跳过 episode_idx=${i}（mask 缺失）"
      continue
    fi
    warn "[batch_gen] episode_idx=${i} 的 mask 缺失，详细路径如下："
    bash "${MODULE_DIR}/wait_mask.sh" --demogen_task "${DEMOGEN_TASK}" --mask_idx "${i}" --check_only || true
    err "[batch_gen] episode_idx=${i} 的 mask 缺失（可用 --skip_missing_masks 跳过）"
    exit 3
  fi
done

if [[ "${DEMOGEN_AUTO_VIS:-}" == "1" || "${DEMOGEN_AUTO_VIS:-}" == "true" || "${DEMOGEN_AUTO_VIS:-}" == "True" ]]; then
  step "[batch_gen] 生成完成，开始随机抽样可视化"
  bash "${MODULE_DIR}/visualize_dataset.sh" --demogen_task "${DEMOGEN_TASK}" --max_samples "${DEMOGEN_VIS_MAX_SAMPLES:-20}"
fi
