#!/usr/bin/env bash
# Write loop_times.txt from a generated *_episodes folder.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=common.sh
source "${SCRIPT_DIR}/common.sh"

step "脚本说明：从生成的 *_episodes 目录写出 loop_times.txt（与 RoboTwin 约定一致）"

usage() {
  cat >&2 <<'EOF'
Usage:
  bash write_loop_times.sh --episodes_dir </abs/..._episodes> [--out </abs/loop_times.txt>]

Default out:
  <episodes_dir>/../loop_times.txt
EOF
}

EP_DIR=""
OUT_PATH=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --episodes_dir) EP_DIR="$2"; shift 2;;
    --out) OUT_PATH="$2"; shift 2;;
    -h|--help) usage; exit 0;;
    *) die "Unknown arg: $1";;
  esac
done

[[ -n "${EP_DIR}" ]] || { usage; die "--episodes_dir is required"; }
[[ -d "${EP_DIR}" ]] || die "episodes_dir not found: ${EP_DIR}"

if [[ -z "${OUT_PATH}" ]]; then
  OUT_PATH="$(cd "${EP_DIR}/.." && pwd)/loop_times.txt"
fi

run_in_demogen_env python3 "${DEMOGEN_PY_ROOT}/tools/write_loop_times.py" --episodes_dir "${EP_DIR}" --out "${OUT_PATH}" >/dev/null
ok "已写入：" "${OUT_PATH}"
