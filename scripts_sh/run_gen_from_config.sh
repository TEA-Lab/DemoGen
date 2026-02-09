#!/usr/bin/env bash
# Run DemoGen generation from a config script.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CONFIG_SH="${DEMOGEN_CONFIG_SH:-${SCRIPT_DIR}/config_gen.sh}"
if [[ ! -f "${CONFIG_SH}" ]]; then
  echo "[ERROR] config script not found: ${CONFIG_SH}" >&2
  exit 2
fi

# shellcheck source=/dev/null
source "${CONFIG_SH}"

: "${DEMOGEN_TASK:?missing DEMOGEN_TASK}"
: "${DEMOGEN_TASK_NAME:?missing DEMOGEN_TASK_NAME}"
: "${DEMOGEN_TASK_CONFIG:?missing DEMOGEN_TASK_CONFIG}"
: "${DEMOGEN_EPISODE_IDXS:?missing DEMOGEN_EPISODE_IDXS}"

IFS=' ' read -r -a EP_LIST <<< "${DEMOGEN_EPISODE_IDXS}"
NUM_SRC=${#EP_LIST[@]}
if [[ ${NUM_SRC} -le 0 ]]; then
  echo "[ERROR] empty DEMOGEN_EPISODE_IDXS" >&2
  exit 2
fi

TOTAL_GEN="${DEMOGEN_TOTAL_GEN:-1}"
if [[ -n "${DEMOGEN_N_GEN_PER_SOURCE:-}" ]]; then
  PER_GEN="${DEMOGEN_N_GEN_PER_SOURCE}"
else
  PER_GEN=$(( (TOTAL_GEN + NUM_SRC - 1) / NUM_SRC ))
fi

for EP in "${EP_LIST[@]}"; do
  MASK_IDX="${EP}"
  ARGS=(
    --demogen_task "${DEMOGEN_TASK}"
    --mask_idx "${MASK_IDX}"
    --task_name "${DEMOGEN_TASK_NAME}"
    --task_config "${DEMOGEN_TASK_CONFIG}"
    --episode_idx "${EP}"
    --range "${DEMOGEN_RANGE:-test}"
    --mode "${DEMOGEN_MODE:-random}"
    --n_gen "${PER_GEN}"
    --render_video "${DEMOGEN_RENDER:-False}"
  )

  bash "${SCRIPT_DIR}/modules/gen.sh" "${ARGS[@]}"
done
