#!/usr/bin/env bash
# DEPRECATED: kept for backward compatibility.
# New name (RoboTwin-style): write_loop_times.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# shellcheck source=colors.sh
source "${SCRIPT_DIR}/../colors.sh"
step "脚本说明：兼容入口（DEPRECATED），转发到：write_loop_times.sh"

exec bash "${SCRIPT_DIR}/write_loop_times.sh" "$@"
