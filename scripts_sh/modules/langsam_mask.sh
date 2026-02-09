#!/usr/bin/env bash
# Generate SAM masks using LangSAM from exported RGB frame.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/../common.sh"

step "LangSAM：自动生成 object/target mask"

usage() {
  cat >&2 <<'EOF'
Usage:
  bash langsam_mask.sh --demogen_task <hydra_config_base> --mask_idx <N> \
    [--frame 0] [--image /abs/000000.jpg] \
    [--object_prompt "..."] [--target_prompt "..."] \
    [--device cpu|cuda] [--sam_type <name>] [--pick largest|rightmost|leftmost] \
    [--only both|object|target]
EOF
}

DEMOGEN_TASK=""
MASK_IDX=""
FRAME_IDX="0"
IMAGE_PATH=""
OBJ_PROMPT=""
TAR_PROMPT=""
DEVICE=""
SAM_TYPE=""
PICK=""
ONLY="both"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --demogen_task) DEMOGEN_TASK="$2"; shift 2;;
    --mask_idx) MASK_IDX="$2"; shift 2;;
    --frame) FRAME_IDX="$2"; shift 2;;
    --image) IMAGE_PATH="$2"; shift 2;;
    --object_prompt) OBJ_PROMPT="$2"; shift 2;;
    --target_prompt) TAR_PROMPT="$2"; shift 2;;
    --device) DEVICE="$2"; shift 2;;
    --sam_type) SAM_TYPE="$2"; shift 2;;
    --pick) PICK="$2"; shift 2;;
    --only) ONLY="$2"; shift 2;;
    -h|--help) usage; exit 0;;
    *) die "Unknown arg: $1 (use -h)";;
  esac
done

[[ -n "${DEMOGEN_TASK}" ]] || { usage; die "--demogen_task is required"; }
[[ -n "${MASK_IDX}" ]] || { usage; die "--mask_idx is required"; }

CFG_LINES="$(query_demogen_cfg "${DEMOGEN_TASK}")"
# shellcheck disable=SC1090
source <(echo "${CFG_LINES}")

if [[ -n "${DEMOGEN_MASK_ROOT:-}" ]]; then
  MASK_DIR="${DEMOGEN_MASK_ROOT}/${MASK_IDX}"
else
  MASK_DIR="${DEMOGEN_DATA_ROOT}/sam_mask/${source_name}/${MASK_IDX}"
fi

if [[ -z "${IMAGE_PATH}" ]]; then
  EXT="${DEMOGEN_EXPORT_FORMAT:-jpg}"
  IMAGE_PATH="${MASK_DIR}/vis_all/$(printf '%06d' "${FRAME_IDX}").${EXT}"
fi

OBJ_MASK="${MASK_DIR}/${mask_object}.jpg"
TAR_MASK="${MASK_DIR}/${mask_target}.jpg"

if [[ -z "${OBJ_PROMPT}" ]]; then OBJ_PROMPT="${mask_object_prompt}"; fi
if [[ -z "${TAR_PROMPT}" ]]; then TAR_PROMPT="${mask_target_prompt}"; fi

[[ -f "${IMAGE_PATH}" ]] || die "Input image not found: ${IMAGE_PATH}"

detail "Image" "${IMAGE_PATH}"
detail "Object prompt" "${OBJ_PROMPT}"
detail "Target prompt" "${TAR_PROMPT}"
detail "Output object mask" "${OBJ_MASK}"
detail "Output target mask" "${TAR_MASK}"

EXTRA_ARGS=()
if [[ -n "${DEVICE}" ]]; then EXTRA_ARGS+=("--device" "${DEVICE}"); fi
if [[ -n "${SAM_TYPE}" ]]; then EXTRA_ARGS+=("--sam_type" "${SAM_TYPE}"); fi
if [[ -n "${PICK}" ]]; then EXTRA_ARGS+=("--pick" "${PICK}"); fi
if [[ -n "${ONLY}" ]]; then EXTRA_ARGS+=("--only" "${ONLY}"); fi

run_in_demogen_env python3 "${DEMOGEN_TOOLS_ROOT}/langsam_mask.py" \
  --image "${IMAGE_PATH}" \
  --object_prompt "${OBJ_PROMPT}" \
  --target_prompt "${TAR_PROMPT}" \
  --out_object "${OBJ_MASK}" \
  --out_target "${TAR_MASK}" \
  "${EXTRA_ARGS[@]}"

ok "LangSAM mask 生成完成。"
