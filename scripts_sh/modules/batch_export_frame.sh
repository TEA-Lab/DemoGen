#!/usr/bin/env bash
# Batch export first frames for a range of episodes.
# RoboTwin-style positional:
#   bash batch_export_frame.sh <demogen_task> <task_name> <task_config> <start> <end> [camera] [frame]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}" )" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/../common.sh"

step "脚本说明：批量导出多个 episode 的首帧 RGB（用于后续手工制作 mask）"

usage() {
  cat >&2 <<'EOF'
Usage:
  bash batch_export_frame.sh \
    --demogen_task <hydra_config_base> \
    --task_name <robotwin_task> --task_config <robotwin_cfg> \
    --start <int> --end <int> \
    [--camera head_camera] [--frame 0]

Positional style:
  bash batch_export_frame.sh <demogen_task> <task_name> <task_config> <start> <end> [camera] [frame]
EOF
}

DEMOGEN_TASK=""
TASK_NAME=""
TASK_CONFIG=""
START=""
END=""
CAMERA="head_camera"
FRAME_IDX="0"

# Positional
if [[ $# -gt 0 ]] && [[ "${1}" != -* ]]; then
  DEMOGEN_TASK="$1"; shift || true
  TASK_NAME="${1:-}"; shift || true
  TASK_CONFIG="${1:-}"; shift || true
  START="${1:-}"; shift || true
  END="${1:-}"; shift || true
  CAMERA="${1:-${CAMERA}}"; shift || true
  FRAME_IDX="${1:-${FRAME_IDX}}"; shift || true
fi

# Flags
while [[ $# -gt 0 ]]; do
  case "$1" in
    --demogen_task) DEMOGEN_TASK="$2"; shift 2;;
    --task_name) TASK_NAME="$2"; shift 2;;
    --task_config) TASK_CONFIG="$2"; shift 2;;
    --start) START="$2"; shift 2;;
    --end) END="$2"; shift 2;;
    --camera) CAMERA="$2"; shift 2;;
    --frame) FRAME_IDX="$2"; shift 2;;
    -h|--help) usage; exit 0;;
    *) die "Unknown arg: $1";;
  esac
done

[[ -n "${DEMOGEN_TASK}" && -n "${TASK_NAME}" && -n "${TASK_CONFIG}" && -n "${START}" && -n "${END}" ]] || { usage; exit 2; }

for ((i=START; i<=END; i++)); do
  step "[batch_export_frame] 正在处理 episode_idx=${i}"
  bash "${SCRIPT_DIR}/demogen.sh" \
    --demogen_task "${DEMOGEN_TASK}" \
    --task_name "${TASK_NAME}" \
    --task_config "${TASK_CONFIG}" \
    --episode_idx "${i}" \
    --stage extract \
    --camera "${CAMERA}" --frame "${FRAME_IDX}"
done
