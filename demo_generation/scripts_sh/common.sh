#!/usr/bin/env bash
# Common helpers (RoboTwin-style) for DemoGen pipeline scripts.
set -euo pipefail

# Resolve important roots
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=colors.sh
source "${SCRIPT_DIR}/colors.sh"
DEMOGEN_REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEMOGEN_PY_ROOT="${DEMOGEN_REPO_ROOT}/demo_generation"
DEMOGEN_DATA_ROOT_DEFAULT="${DEMOGEN_REPO_ROOT}/data"

# Defaults (override via env)
DEMOGEN_CONDA_ENV="${DEMOGEN_CONDA_ENV:-demogen}"
DEMOGEN_DATA_ROOT="${DEMOGEN_DATA_ROOT:-${DEMOGEN_DATA_ROOT_DEFAULT}}"

# Try to locate RoboTwin as sibling repo by default
if [[ -z "${ROBOTWIN_ROOT:-}" ]]; then
  if [[ -d "${DEMOGEN_REPO_ROOT}/../RoboTwin" ]]; then
    ROBOTWIN_ROOT="$(cd "${DEMOGEN_REPO_ROOT}/../RoboTwin" && pwd)"
  else
    ROBOTWIN_ROOT=""
  fi
fi

log() { info "$@"; }

die() {
  err "$@"
  exit 1
}

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || die "缺少必需命令：" "$1"
}

# Run a command inside the DemoGen conda env when possible.
run_in_demogen_env() {
  if command -v conda >/dev/null 2>&1; then
    conda run -n "${DEMOGEN_CONDA_ENV}" --no-capture-output "$@"
  else
    "$@"
  fi
}

# Resolve source hdf5 path.
# Priority:
#   1) explicit --source_h5
#   2) ROBOTWIN_ROOT/data/<task_name>/<task_config>/data/episode<idx>.hdf5
resolve_source_h5() {
  local source_h5="$1"
  local task_name="$2"
  local task_config="$3"
  local episode_idx="$4"

  if [[ -n "${source_h5}" ]]; then
    [[ -f "${source_h5}" ]] || die "找不到 source_h5：" "${source_h5}"
    echo "${source_h5}"
    return
  fi

  [[ -n "${ROBOTWIN_ROOT}" ]] || die "未设置 ROBOTWIN_ROOT，且未提供 --source_h5"
  local cand="${ROBOTWIN_ROOT}/data/${task_name}/${task_config}/data/episode${episode_idx}.hdf5"
  [[ -f "${cand}" ]] || die "无法推断 source_h5，尝试路径：" "${cand}" "（请设置 --source_h5 或 ROBOTWIN_ROOT）"
  echo "${cand}"
}

# Query a hydra config for source_name + mask_names.
# Prints shell-friendly lines:
#   source_name=...
#   mask_object=...
#   mask_target=...
query_demogen_cfg() {
  local demogen_task="$1"
  run_in_demogen_env python3 "${DEMOGEN_PY_ROOT}/tools/demogen_cfg_info.py" --config-name "${demogen_task}"
}
