#!/usr/bin/env bash
# Batch generate for an explicit list of episode ids.
#
# Example:
#   EP_LIST="0 3 4 ..." bash batch_gen_list.sh \
#     --demogen_task beat_block_hammer_loop_1_uniform50_1to4 \
#     --source_dir /abs/path/to/source_episode_dir \
#     --mask_source_name beat_block_hammer_loop_1 \
#     --n_gen 4
#
# Or:
#   bash batch_gen_list.sh --demogen_task ... --source_dir ... --episodes_file /abs/ids.txt
#
set -euo pipefail

MODULE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${MODULE_DIR}/../common.sh"

step "按指定 episode 列表批量生成"

usage() {
  cat >&2 <<'EOF'
Usage:
  bash batch_gen_list.sh \
    --demogen_task <hydra_config_base> \
    --source_dir </abs/dir/contains/episode*.hdf5> \
    [--episodes "0 3 4 ..."] [--episodes_file /abs/ids.txt] \
    [--n_gen 4] \
    [--range <name>] [--mode random|grid] [--render_video True|False]

Notes:
- mask_idx 默认等于 episode_id。
- source_h5 会从 --source_dir/episode{ID}.hdf5 拼出来。
EOF
}

DEMOGEN_TASK=""
SOURCE_DIR=""
EPISODES=""
EPISODES_FILE=""
N_GEN=""
OVR_RANGE=""
OVR_MODE=""
OVR_RENDER=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --demogen_task) DEMOGEN_TASK="$2"; shift 2;;
    --source_dir) SOURCE_DIR="$2"; shift 2;;
    --episodes) EPISODES="$2"; shift 2;;
    --episodes_file) EPISODES_FILE="$2"; shift 2;;
    --n_gen) N_GEN="$2"; shift 2;;
    --range) OVR_RANGE="$2"; shift 2;;
    --mode) OVR_MODE="$2"; shift 2;;
    --render_video) OVR_RENDER="$2"; shift 2;;
    -h|--help) usage; exit 0;;
    *) echo "Unknown arg: $1" >&2; usage; exit 2;;
  esac
done

[[ -n "${DEMOGEN_TASK}" && -n "${SOURCE_DIR}" ]] || { usage; exit 2; }

if [[ -z "${EPISODES}" ]]; then
  if [[ -z "${EPISODES_FILE}" ]]; then
    die "Need --episodes or --episodes_file"
  fi
  [[ -f "${EPISODES_FILE}" ]] || die "episodes_file not found: ${EPISODES_FILE}"
  EPISODES="$(tr '\n' ' ' < "${EPISODES_FILE}")"
fi

# normalize spaces
EPISODES="${EPISODES//,/ }"

count=0
for eid in ${EPISODES}; do
  [[ "${eid}" =~ ^[0-9]+$ ]] || die "Invalid episode id: ${eid}"
  SRC_H5="${SOURCE_DIR}/episode${eid}.hdf5"
  [[ -f "${SRC_H5}" ]] || die "Missing source: ${SRC_H5}"

  step "[batch_gen_list] episode_id=${eid}"
  GEN_ARGS=(
    --demogen_task "${DEMOGEN_TASK}"
    --source_h5 "${SRC_H5}"
    --mask_idx "${eid}"
    --stage gen
  )
  if [[ -n "${OVR_RANGE}" ]]; then GEN_ARGS+=(--range "${OVR_RANGE}"); fi
  if [[ -n "${OVR_MODE}" ]]; then GEN_ARGS+=(--mode "${OVR_MODE}"); fi
  if [[ -n "${N_GEN}" ]]; then GEN_ARGS+=(--n_gen "${N_GEN}"); fi
  if [[ -n "${OVR_RENDER}" ]]; then GEN_ARGS+=(--render_video "${OVR_RENDER}"); fi

  bash "${MODULE_DIR}/../demogen.sh" "${GEN_ARGS[@]}"
  count=$((count+1))
done

ok "完成：处理了 ${count} 条源 episode"
