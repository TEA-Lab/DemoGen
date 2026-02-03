#!/usr/bin/env bash
# DemoGen main entry (RoboTwin-style).
#
# Flag style:
#   bash demogen.sh --demogen_task <cfg> --task_name <task> --task_config <cfg> --episode_idx <N> --stage gen
#
# Positional style (recommended; minimize "--"):
#   bash demogen.sh <demogen_task> <task_name> <task_config> <episode_idx> [stage] [range] [mode] [n_gen] [render_video] [mask_idx]
#   bash demogen.sh <demogen_task> </abs/episode0.hdf5> [mask_idx] [stage] [range] [mode] [n_gen] [render_video]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=colors.sh
source "${SCRIPT_DIR}/colors.sh"

step "DemoGen 启动"

usage() {
  cat >&2 <<'EOF'
Usage:
  # Flag style
  bash demogen.sh \
    --demogen_task <hydra_config_base> \
    [--source_h5 /abs/episode0.hdf5 | --task_name <robotwin_task> --task_config <robotwin_cfg> --episode_idx <N>] \
    [--mask_idx <N>] \
    [--stage extract|wait_mask|gen|all] \
    [--camera head_camera] [--frame 0] \
    [--range <name>] [--mode random|grid] [--n_gen <int>] [--render_video True|False]

  # Positional style (RoboTwin-like)
  bash demogen.sh <demogen_task> <task_name> <task_config> <episode_idx> [stage] [range] [mode] [n_gen] [render_video] [mask_idx]
  bash demogen.sh <demogen_task> </abs/episode0.hdf5> [mask_idx] [stage] [range] [mode] [n_gen] [render_video]

Stages:
  extract   Export first frame into DemoGen sam_mask folder (DEFAULT).
  mask      Run LangSAM to auto-generate object/target masks.
  wait_mask Block until required mask jpgs exist.
  gen       Run DemoGen (requires masks ready).
  all       extract -> wait_mask -> gen
  auto      extract -> mask -> wait_mask -> gen (one-click, no manual mask)
  viz       Visualize latest generated dataset (randomly sample up to 20 episodes).
EOF
}

DEMOGEN_TASK=""
SOURCE_H5=""
TASK_NAME=""
TASK_CONFIG=""
EPISODE_IDX="0"
MASK_IDX=""
STAGE="extract"
CAMERA="head_camera"
FRAME_IDX="0"

OVR_RANGE=""
OVR_MODE=""
OVR_NGEN=""
OVR_RENDER=""

is_h5_path() {
  local p="$1"
  [[ -n "${p}" ]] || return 1
  [[ "${p}" == *.h5 || "${p}" == *.hdf5 ]] || return 1
  [[ -f "${p}" ]] || return 1
  return 0
}

# Positional parse
if [[ $# -gt 0 ]] && [[ "${1}" != -* ]]; then
  DEMOGEN_TASK="$1"; shift || true
  if [[ $# -gt 0 ]] && is_h5_path "$1"; then
    SOURCE_H5="$1"; shift || true
    if [[ $# -gt 0 ]] && [[ "${1}" =~ ^[0-9]+$ ]]; then
      MASK_IDX="$1"; shift || true
    fi
    STAGE="${1:-extract}"; shift || true
    OVR_RANGE="${1:-}"; shift || true
    OVR_MODE="${1:-}"; shift || true
    OVR_NGEN="${1:-}"; shift || true
    OVR_RENDER="${1:-}"; shift || true
  else
    TASK_NAME="${1:-}"; shift || true
    TASK_CONFIG="${1:-}"; shift || true
    EPISODE_IDX="${1:-0}"; shift || true
    STAGE="${1:-extract}"; shift || true
    OVR_RANGE="${1:-}"; shift || true
    OVR_MODE="${1:-}"; shift || true
    OVR_NGEN="${1:-}"; shift || true
    OVR_RENDER="${1:-}"; shift || true
    MASK_IDX="${1:-}"
  fi
fi

# Flag parse
while [[ $# -gt 0 ]]; do
  case "$1" in
    --demogen_task) DEMOGEN_TASK="$2"; shift 2;;
    --source_h5) SOURCE_H5="$2"; shift 2;;
    --task_name) TASK_NAME="$2"; shift 2;;
    --task_config) TASK_CONFIG="$2"; shift 2;;
    --episode_idx) EPISODE_IDX="$2"; shift 2;;
    --mask_idx) MASK_IDX="$2"; shift 2;;
    --stage) STAGE="$2"; shift 2;;
    --camera) CAMERA="$2"; shift 2;;
    --frame) FRAME_IDX="$2"; shift 2;;
    --range) OVR_RANGE="$2"; shift 2;;
    --mode) OVR_MODE="$2"; shift 2;;
    --n_gen) OVR_NGEN="$2"; shift 2;;
    --render_video) OVR_RENDER="$2"; shift 2;;
    -h|--help) usage; exit 0;;
    *) echo "Unknown arg: $1" >&2; usage; exit 2;;
  esac
done

[[ -n "${DEMOGEN_TASK}" ]] || { usage; echo "demogen_task is required" >&2; exit 2; }

if [[ -z "${MASK_IDX}" ]]; then
  MASK_IDX="${EPISODE_IDX}"
fi

COMMON_SRC_ARGS=(
  --demogen_task "${DEMOGEN_TASK}"
  --mask_idx "${MASK_IDX}"
  --source_h5 "${SOURCE_H5}"
  --task_name "${TASK_NAME}"
  --task_config "${TASK_CONFIG}"
  --episode_idx "${EPISODE_IDX}"
)

case "${STAGE}" in
  extract)
    bash "${SCRIPT_DIR}/modules/export_frame.sh" \
      --demogen_task "${DEMOGEN_TASK}" \
      --source_h5 "${SOURCE_H5}" \
      --task_name "${TASK_NAME}" --task_config "${TASK_CONFIG}" --episode_idx "${EPISODE_IDX}" \
      --mask_idx "${MASK_IDX}" \
      --camera "${CAMERA}" --frame "${FRAME_IDX}"
    ;;
  wait_mask)
    bash "${SCRIPT_DIR}/modules/wait_mask.sh" --demogen_task "${DEMOGEN_TASK}" --mask_idx "${MASK_IDX}"
    ;;
  mask)
    bash "${SCRIPT_DIR}/modules/langsam_mask.sh" --demogen_task "${DEMOGEN_TASK}" --mask_idx "${MASK_IDX}" --frame "${FRAME_IDX}"
    ;;
  gen)
    GEN_ARGS=("${COMMON_SRC_ARGS[@]}")
    if [[ -n "${OVR_RANGE}" ]]; then GEN_ARGS+=(--range "${OVR_RANGE}"); fi
    if [[ -n "${OVR_MODE}" ]]; then GEN_ARGS+=(--mode "${OVR_MODE}"); fi
    if [[ -n "${OVR_NGEN}" ]]; then GEN_ARGS+=(--n_gen "${OVR_NGEN}"); fi
    if [[ -n "${OVR_RENDER}" ]]; then GEN_ARGS+=(--render_video "${OVR_RENDER}"); fi
    bash "${SCRIPT_DIR}/modules/gen.sh" "${GEN_ARGS[@]}"
    if [[ "${DEMOGEN_AUTO_VIS:-}" == "1" || "${DEMOGEN_AUTO_VIS:-}" == "true" || "${DEMOGEN_AUTO_VIS:-}" == "True" ]]; then
      bash "${SCRIPT_DIR}/modules/visualize_dataset.sh" --demogen_task "${DEMOGEN_TASK}" --max_samples "${DEMOGEN_VIS_MAX_SAMPLES:-20}"
    fi
    ;;
  viz)
    bash "${SCRIPT_DIR}/modules/visualize_dataset.sh" --demogen_task "${DEMOGEN_TASK}" --max_samples "${DEMOGEN_VIS_MAX_SAMPLES:-20}"
    ;;
  all)
    bash "${SCRIPT_DIR}/modules/export_frame.sh" \
      --demogen_task "${DEMOGEN_TASK}" \
      --source_h5 "${SOURCE_H5}" \
      --task_name "${TASK_NAME}" --task_config "${TASK_CONFIG}" --episode_idx "${EPISODE_IDX}" \
      --mask_idx "${MASK_IDX}" \
      --camera "${CAMERA}" --frame "${FRAME_IDX}"
    if [[ "${DEMOGEN_AUTO_MASK:-}" == "1" || "${DEMOGEN_AUTO_MASK:-}" == "true" || "${DEMOGEN_AUTO_MASK:-}" == "True" ]]; then
      bash "${SCRIPT_DIR}/modules/langsam_mask.sh" --demogen_task "${DEMOGEN_TASK}" --mask_idx "${MASK_IDX}" --frame "${FRAME_IDX}"
    fi
    bash "${SCRIPT_DIR}/modules/wait_mask.sh" --demogen_task "${DEMOGEN_TASK}" --mask_idx "${MASK_IDX}"
    GEN_ARGS=("${COMMON_SRC_ARGS[@]}")
    if [[ -n "${OVR_RANGE}" ]]; then GEN_ARGS+=(--range "${OVR_RANGE}"); fi
    if [[ -n "${OVR_MODE}" ]]; then GEN_ARGS+=(--mode "${OVR_MODE}"); fi
    if [[ -n "${OVR_NGEN}" ]]; then GEN_ARGS+=(--n_gen "${OVR_NGEN}"); fi
    if [[ -n "${OVR_RENDER}" ]]; then GEN_ARGS+=(--render_video "${OVR_RENDER}"); fi
    bash "${SCRIPT_DIR}/modules/gen.sh" "${GEN_ARGS[@]}"
    if [[ "${DEMOGEN_AUTO_VIS:-}" == "1" || "${DEMOGEN_AUTO_VIS:-}" == "true" || "${DEMOGEN_AUTO_VIS:-}" == "True" ]]; then
      bash "${SCRIPT_DIR}/modules/visualize_dataset.sh" --demogen_task "${DEMOGEN_TASK}" --max_samples "${DEMOGEN_VIS_MAX_SAMPLES:-20}"
    fi
    ;;
  auto)
    bash "${SCRIPT_DIR}/modules/export_frame.sh" \
      --demogen_task "${DEMOGEN_TASK}" \
      --source_h5 "${SOURCE_H5}" \
      --task_name "${TASK_NAME}" --task_config "${TASK_CONFIG}" --episode_idx "${EPISODE_IDX}" \
      --mask_idx "${MASK_IDX}" \
      --camera "${CAMERA}" --frame "${FRAME_IDX}"
    bash "${SCRIPT_DIR}/modules/langsam_mask.sh" --demogen_task "${DEMOGEN_TASK}" --mask_idx "${MASK_IDX}" --frame "${FRAME_IDX}"
    bash "${SCRIPT_DIR}/modules/wait_mask.sh" --demogen_task "${DEMOGEN_TASK}" --mask_idx "${MASK_IDX}"
    GEN_ARGS=("${COMMON_SRC_ARGS[@]}")
    if [[ -n "${OVR_RANGE}" ]]; then GEN_ARGS+=(--range "${OVR_RANGE}"); fi
    if [[ -n "${OVR_MODE}" ]]; then GEN_ARGS+=(--mode "${OVR_MODE}"); fi
    if [[ -n "${OVR_NGEN}" ]]; then GEN_ARGS+=(--n_gen "${OVR_NGEN}"); fi
    if [[ -n "${OVR_RENDER}" ]]; then GEN_ARGS+=(--render_video "${OVR_RENDER}"); fi
    bash "${SCRIPT_DIR}/modules/gen.sh" "${GEN_ARGS[@]}"
    if [[ "${DEMOGEN_AUTO_VIS:-}" == "1" || "${DEMOGEN_AUTO_VIS:-}" == "true" || "${DEMOGEN_AUTO_VIS:-}" == "True" ]]; then
      bash "${SCRIPT_DIR}/modules/visualize_dataset.sh" --demogen_task "${DEMOGEN_TASK}" --max_samples "${DEMOGEN_VIS_MAX_SAMPLES:-20}"
    fi
    ;;
  *)
    echo "Unknown stage: ${STAGE}" >&2
    usage
    exit 2
    ;;
esac
