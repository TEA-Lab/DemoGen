#!/usr/bin/env bash
# Wait (or check) for required SAM mask JPGs to exist.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/../common.sh"

step "脚本说明：检查/等待 SAM mask JPG 是否就绪（可用 --check_only 只检查不等待）"

usage() {
  cat >&2 <<'EOF'
Usage:
  bash wait_mask.sh --demogen_task <hydra_config_base> --mask_idx <N> [--timeout_sec 0] [--check_only]
EOF
}

DEMOGEN_TASK=""
MASK_IDX=""
TIMEOUT_SEC="0"
CHECK_ONLY="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --demogen_task) DEMOGEN_TASK="$2"; shift 2;;
    --mask_idx) MASK_IDX="$2"; shift 2;;
    --timeout_sec) TIMEOUT_SEC="$2"; shift 2;;
    --check_only) CHECK_ONLY="1"; shift 1;;
    -h|--help) usage; exit 0;;
    *) die "Unknown arg: $1 (use -h)";;
  esac
done

[[ -n "${DEMOGEN_TASK}" ]] || { usage; die "--demogen_task is required"; }
[[ -n "${MASK_IDX}" ]] || { usage; die "--mask_idx is required"; }

CFG_LINES="$(query_demogen_cfg "${DEMOGEN_TASK}")"
# shellcheck disable=SC1090
source <(echo "${CFG_LINES}")

# Allow hardcoded mask root override, e.g.
#   DEMOGEN_MASK_ROOT=/abs/path/to/sam_mask/<source_name>
if [[ -n "${DEMOGEN_MASK_ROOT:-}" ]]; then
  MASK_DIR="${DEMOGEN_MASK_ROOT}/${MASK_IDX}"
else
  MASK_DIR="${DEMOGEN_DATA_ROOT}/sam_mask/${source_name}/${MASK_IDX}"
fi
OBJ_MASK="${MASK_DIR}/${mask_object}.jpg"
TAR_MASK="${MASK_DIR}/${mask_target}.jpg"

is_ready() { [[ -s "${OBJ_MASK}" && -s "${TAR_MASK}" ]]; }

if [[ "${CHECK_ONLY}" = "1" ]]; then
  if is_ready; then
    ok "Mask 已就绪：" "${OBJ_MASK}" "和" "${TAR_MASK}"
    exit 0
  fi
  warn "Mask 尚未就绪，期望文件："
  warn "  ${OBJ_MASK}"
  warn "  ${TAR_MASK}"
  exit 2
fi

step "正在等待 mask 生成/上传，目录：" "${MASK_DIR}"
detail "  物体(object)：" "${OBJ_MASK}"
detail "  目标(target)：" "${TAR_MASK}"

start_ts=$(date +%s)
while true; do
  if is_ready; then
    ok "Mask 已就绪。"
    exit 0
  fi

  if [[ "${TIMEOUT_SEC}" != "0" ]]; then
    now_ts=$(date +%s)
    elapsed=$((now_ts - start_ts))
    if (( elapsed >= TIMEOUT_SEC )); then
      die "Timeout after ${TIMEOUT_SEC}s waiting for masks"
    fi
  fi

  sleep 2
  now_ts=$(date +%s)
  if (( (now_ts - start_ts) % 30 == 0 )); then
    detail "仍在等待..."
  fi
done
