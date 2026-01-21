#!/usr/bin/env bash
# Export RGB frame(s) from a source episode*.hdf5 into DemoGen sam_mask folder.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

step "脚本说明：导出源 episode 的 RGB 帧，生成 SAM mask 的输入目录与 TODO 文件"

usage() {
  cat >&2 <<'EOF'
Usage:
  bash export_frame.sh \
    --demogen_task <hydra_config_base> \
    [--source_h5 /abs/episode0.hdf5 | --task_name <robotwin_task> --task_config <robotwin_cfg> --episode_idx <N>] \
    [--mask_idx <N>] \
    [--camera head_camera] [--frame 0] [--all]
EOF
}

DEMOGEN_TASK=""
SOURCE_H5=""
TASK_NAME=""
TASK_CONFIG=""
EPISODE_IDX="0"
MASK_IDX=""
CAMERA="head_camera"
FRAME_IDX="0"
EXPORT_ALL="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --demogen_task) DEMOGEN_TASK="$2"; shift 2;;
    --source_h5) SOURCE_H5="$2"; shift 2;;
    --task_name) TASK_NAME="$2"; shift 2;;
    --task_config) TASK_CONFIG="$2"; shift 2;;
    --episode_idx) EPISODE_IDX="$2"; shift 2;;
    --mask_idx) MASK_IDX="$2"; shift 2;;
    --camera) CAMERA="$2"; shift 2;;
    --frame) FRAME_IDX="$2"; shift 2;;
    --all) EXPORT_ALL="1"; shift 1;;
    -h|--help) usage; exit 0;;
    *) die "Unknown arg: $1 (use -h)";;
  esac
done

[[ -n "${DEMOGEN_TASK}" ]] || { usage; die "--demogen_task is required"; }

if [[ -z "${MASK_IDX}" ]]; then
  MASK_IDX="${EPISODE_IDX}"
fi

SOURCE_H5="$(resolve_source_h5 "${SOURCE_H5}" "${TASK_NAME}" "${TASK_CONFIG}" "${EPISODE_IDX}")"

CFG_LINES="$(query_demogen_cfg "${DEMOGEN_TASK}")"
# shellcheck disable=SC1090
source <(echo "${CFG_LINES}")

MASK_DIR="${DEMOGEN_DATA_ROOT}/sam_mask/${source_name}/${MASK_IDX}"
VIS_DIR="${MASK_DIR}/vis_all"
mkdir -p "${VIS_DIR}"

detail "源 HDF5：" "${SOURCE_H5}"
step "正在导出 RGB 到：" "${VIS_DIR}"
detail "参数：" "camera=${CAMERA}," "frame=${FRAME_IDX}," "all=${EXPORT_ALL}"

if [[ "${EXPORT_ALL}" = "1" ]]; then
  run_in_demogen_env python3 "${DEMOGEN_PY_ROOT}/tools/h5_export_rgb.py" \
    --h5 "${SOURCE_H5}" --out_dir "${VIS_DIR}" --camera "${CAMERA}" --all >/dev/null
else
  run_in_demogen_env python3 "${DEMOGEN_PY_ROOT}/tools/h5_export_rgb.py" \
    --h5 "${SOURCE_H5}" --out_dir "${VIS_DIR}" --camera "${CAMERA}" --frame "${FRAME_IDX}" >/dev/null
fi

FIRST_JPG="${VIS_DIR}/$(printf '%06d' "${FRAME_IDX}").jpg"
[[ -f "${FIRST_JPG}" ]] || die "Expected exported frame not found: ${FIRST_JPG}"

log "已准备 SAM 输入图片：" "${FIRST_JPG}"
step "下一步（手动 mask 步骤）：请把 mask 放到："
detail "  ${MASK_DIR}/${mask_object}.jpg"
detail "  ${MASK_DIR}/${mask_target}.jpg"

cat >"${MASK_DIR}/MASK_TODO.txt" <<EOF
# DemoGen mask TODO
source_h5=${SOURCE_H5}
demogen_task=${DEMOGEN_TASK}
source_name=${source_name}
mask_idx=${MASK_IDX}
mask_object=${mask_object}
mask_target=${mask_target}
image=${FIRST_JPG}

# Place masks at:
${MASK_DIR}/${mask_object}.jpg
${MASK_DIR}/${mask_target}.jpg
EOF

log "已写入：" "${MASK_DIR}/MASK_TODO.txt"
