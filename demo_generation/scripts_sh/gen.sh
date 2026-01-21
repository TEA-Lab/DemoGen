#!/usr/bin/env bash
# Run DemoGen (hydra) in a non-interactive, path-resolved way.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

step "脚本说明：运行 DemoGen（Hydra 配置），基于已就绪的 mask 生成合成数据"

usage() {
  cat >&2 <<'EOF'
Usage:
  # Flag style
  bash gen.sh \
    --demogen_task <hydra_config_base> \
    --mask_idx <N> \
    [--source_h5 /abs/episode0.hdf5 | --task_name <robotwin_task> --task_config <robotwin_cfg> --episode_idx <N>] \
    [--range <name>] [--mode random|grid] [--n_gen <int>] [--render_video True|False]

  # Positional style (RoboTwin-like)
  bash gen.sh <demogen_task> <mask_idx> <task_name> <task_config> <episode_idx> [range] [mode] [n_gen] [render_video]
EOF
}

DEMOGEN_TASK=""
MASK_IDX=""
SOURCE_H5=""
TASK_NAME=""
TASK_CONFIG=""
EPISODE_IDX="0"

OVR_RANGE=""
OVR_MODE=""
OVR_NGEN=""
OVR_RENDER=""

# Positional style
if [[ $# -gt 0 ]] && [[ "${1}" != -* ]]; then
  DEMOGEN_TASK="$1"; shift || true
  MASK_IDX="${1:-}"; shift || true
  TASK_NAME="${1:-}"; shift || true
  TASK_CONFIG="${1:-}"; shift || true
  EPISODE_IDX="${1:-0}"; shift || true
  OVR_RANGE="${1:-}"; shift || true
  OVR_MODE="${1:-}"; shift || true
  OVR_NGEN="${1:-}"; shift || true
  OVR_RENDER="${1:-}"; shift || true
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    --demogen_task) DEMOGEN_TASK="$2"; shift 2;;
    --mask_idx) MASK_IDX="$2"; shift 2;;
    --source_h5) SOURCE_H5="$2"; shift 2;;
    --task_name) TASK_NAME="$2"; shift 2;;
    --task_config) TASK_CONFIG="$2"; shift 2;;
    --episode_idx) EPISODE_IDX="$2"; shift 2;;
    --range) OVR_RANGE="$2"; shift 2;;
    --mode) OVR_MODE="$2"; shift 2;;
    --n_gen) OVR_NGEN="$2"; shift 2;;
    --render_video) OVR_RENDER="$2"; shift 2;;
    -h|--help) usage; exit 0;;
    *) die "Unknown arg: $1 (use -h)";;
  esac
done

[[ -n "${DEMOGEN_TASK}" ]] || { usage; die "--demogen_task is required"; }
[[ -n "${MASK_IDX}" ]] || { usage; die "--mask_idx is required"; }

SOURCE_H5="$(resolve_source_h5 "${SOURCE_H5}" "${TASK_NAME}" "${TASK_CONFIG}" "${EPISODE_IDX}")"

# Ensure masks exist (fast check)
if ! bash "${SCRIPT_DIR}/wait_mask.sh" --demogen_task "${DEMOGEN_TASK}" --mask_idx "${MASK_IDX}" --check_only >/dev/null 2>&1; then
  die "Masks not ready yet. Put mask JPGs first."
fi

log "开始运行 DemoGen..."
detail "  demogen_task：" "${DEMOGEN_TASK}"
detail "  source_h5：" "${SOURCE_H5}"
detail "  mask_idx：" "${MASK_IDX}"
detail "  data_root：" "${DEMOGEN_DATA_ROOT}"

cd "${DEMOGEN_PY_ROOT}"

OVERRIDES=(
  "data_root=${DEMOGEN_DATA_ROOT}"
  "source_path=${SOURCE_H5}"
  "+mask_demo_ids=[${MASK_IDX}]"
)

if [[ -n "${OVR_RANGE}" ]]; then OVERRIDES+=("generation.range_name=${OVR_RANGE}"); fi
if [[ -n "${OVR_MODE}" ]]; then OVERRIDES+=("generation.mode=${OVR_MODE}"); fi
if [[ -n "${OVR_NGEN}" ]]; then OVERRIDES+=("generation.n_gen_per_source=${OVR_NGEN}"); fi
if [[ -n "${OVR_RENDER}" ]]; then OVERRIDES+=("generation.render_video=${OVR_RENDER}"); fi

run_in_demogen_env python -W ignore gen_demo.py --config-name="${DEMOGEN_TASK}.yaml" "${OVERRIDES[@]}"

ok "完成。输出目录：" "${DEMOGEN_DATA_ROOT}/datasets/generated/"
