#!/usr/bin/env bash
# Batch generate masks using LangSAM for a range of episodes.
set -euo pipefail

MODULE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${MODULE_DIR}/../common.sh"

step "批量生成 LangSAM mask（按 episode 顺序命名）"

usage() {
  cat >&2 <<'EOF'
Usage:
  bash batch_mask.sh \
    --demogen_task <hydra_config_base> \
    --task_name <robotwin_task> --task_config <robotwin_cfg> \
    --start <int> --end <int> \
    [--skip_existing] [--force] [--color_order rgb|bgr] [--pick largest|rightmost|leftmost] \
    [--only both|object|target] \
    [--export_only] [--predict_only] \
    [--reuse_hammer_from <idx>] \
    [--batch_block]
EOF
}

DEMOGEN_TASK=""
TASK_NAME=""
TASK_CONFIG=""
START=""
END=""
SKIP_EXISTING="1"
COLOR_ORDER="rgb"
PICK=""
ONLY="both"
EXPORT_ONLY="0"
PREDICT_ONLY="0"
REUSE_HAMMER_FROM=""
BATCH_BLOCK="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --demogen_task) DEMOGEN_TASK="$2"; shift 2;;
    --task_name) TASK_NAME="$2"; shift 2;;
    --task_config) TASK_CONFIG="$2"; shift 2;;
    --start) START="$2"; shift 2;;
    --end) END="$2"; shift 2;;
    --skip_existing) SKIP_EXISTING="1"; shift 1;;
    --force) SKIP_EXISTING="0"; shift 1;;
    --color_order) COLOR_ORDER="$2"; shift 2;;
    --pick) PICK="$2"; shift 2;;
    --only) ONLY="$2"; shift 2;;
    --export_only) EXPORT_ONLY="1"; shift 1;;
    --predict_only) PREDICT_ONLY="1"; shift 1;;
    --reuse_hammer_from) REUSE_HAMMER_FROM="$2"; shift 2;;
    --batch_block) BATCH_BLOCK="1"; shift 1;;
    -h|--help) usage; exit 0;;
    *) die "Unknown arg: $1 (use -h)";;
  esac
done

[[ -n "${DEMOGEN_TASK}" && -n "${TASK_NAME}" && -n "${TASK_CONFIG}" && -n "${START}" && -n "${END}" ]] || { usage; exit 2; }

# Default color order is RGB for all tasks unless explicitly overridden

CFG_LINES="$(query_demogen_cfg "${DEMOGEN_TASK}")"
# shellcheck disable=SC1090
source <(echo "${CFG_LINES}")

LIST_FILE=""
if [[ "${BATCH_BLOCK}" = "1" ]]; then
  LIST_FILE="$(mktemp)"
fi

for ((i=START; i<=END; i++)); do
  step "[batch_mask] episode_idx=${i}"
  MASK_DIR="${DEMOGEN_DATA_ROOT}/sam_mask/${source_name}/${i}"
  OBJ_MASK="${MASK_DIR}/${mask_object}.jpg"
  TAR_MASK="${MASK_DIR}/${mask_target}.jpg"
  EXT="${DEMOGEN_EXPORT_FORMAT:-jpg}"
  IMAGE_PATH="${MASK_DIR}/vis_all/$(printf '%06d' 0).${EXT}"

  NEED_OBJ="1"
  NEED_TAR="1"
  if [[ "${SKIP_EXISTING}" = "1" ]] && [[ -s "${OBJ_MASK}" ]]; then NEED_OBJ="0"; fi
  if [[ "${SKIP_EXISTING}" = "1" ]] && [[ -s "${TAR_MASK}" ]]; then NEED_TAR="0"; fi

  if [[ "${ONLY}" = "both" ]]; then
    if [[ "${NEED_OBJ}" = "0" && "${NEED_TAR}" = "0" ]]; then
      warn "[batch_mask] 已存在，跳过：${MASK_DIR}"
      continue
    fi
  elif [[ "${ONLY}" = "object" ]]; then
    if [[ "${NEED_OBJ}" = "0" ]]; then
      warn "[batch_mask] object 已存在，跳过：${MASK_DIR}"
      continue
    fi
  else
    if [[ "${NEED_TAR}" = "0" ]]; then
      warn "[batch_mask] target 已存在，跳过：${MASK_DIR}"
      continue
    fi
  fi

  if [[ -n "${COLOR_ORDER}" ]]; then
    export DEMOGEN_RGB_ORDER="${COLOR_ORDER}"
  fi

  if [[ "${PREDICT_ONLY}" != "1" ]]; then
    bash "${MODULE_DIR}/export_frame.sh" \
      --demogen_task "${DEMOGEN_TASK}" \
      --task_name "${TASK_NAME}" --task_config "${TASK_CONFIG}" --episode_idx "${i}" \
      --mask_idx "${i}" --frame 0
  fi

  if [[ "${EXPORT_ONLY}" = "1" ]]; then
    continue
  fi

  if [[ "${BATCH_BLOCK}" = "1" ]]; then
    if [[ "${NEED_TAR}" = "1" ]]; then
      printf "%s\t-\t%s\n" "${IMAGE_PATH}" "${TAR_MASK}" >> "${LIST_FILE}"
    fi
    continue
  fi

  bash "${MODULE_DIR}/langsam_mask.sh" \
    --demogen_task "${DEMOGEN_TASK}" \
    --mask_idx "${i}" --frame 0 \
    ${PICK:+--pick "${PICK}"} \
    --only "${ONLY}"

done

if [[ "${BATCH_BLOCK}" = "1" ]]; then
  if [[ -s "${LIST_FILE}" ]]; then
    run_in_demogen_env python3 "${DEMOGEN_TOOLS_ROOT}/langsam_mask_batch.py" \
      --list "${LIST_FILE}" \
      --target_prompt "${mask_target_prompt}" \
      --only target \
      ${PICK:+--pick "${PICK}"}
  fi
  rm -f "${LIST_FILE}" || true
fi

if [[ -n "${REUSE_HAMMER_FROM}" ]]; then
  SRC_DIR="${DEMOGEN_DATA_ROOT}/sam_mask/${source_name}/${REUSE_HAMMER_FROM}"
  SRC_OBJ="${SRC_DIR}/${mask_object}.jpg"
  if [[ ! -s "${SRC_OBJ}" ]]; then
    warn "[batch_mask] 参考 hammer 不存在，尝试生成：${REUSE_HAMMER_FROM}"
    bash "${MODULE_DIR}/langsam_mask.sh" \
      --demogen_task "${DEMOGEN_TASK}" \
      --mask_idx "${REUSE_HAMMER_FROM}" --frame 0 \
      ${PICK:+--pick "${PICK}"} \
      --only object
  fi
  for ((i=START; i<=END; i++)); do
    DST_DIR="${DEMOGEN_DATA_ROOT}/sam_mask/${source_name}/${i}"
    DST_OBJ="${DST_DIR}/${mask_object}.jpg"
    if [[ "${SKIP_EXISTING}" = "1" ]] && [[ -s "${DST_OBJ}" ]]; then
      continue
    fi
    mkdir -p "${DST_DIR}"
    cp -f "${SRC_OBJ}" "${DST_OBJ}"
  done
fi

ok "批量 mask 生成完成。"
