#!/usr/bin/env bash
# DEPRECATED: kept for backward compatibility.
# New name (RoboTwin-style): batch_export_frame.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# shellcheck source=colors.sh
source "${SCRIPT_DIR}/../colors.sh"
step "脚本说明：兼容入口（DEPRECATED），转发到：batch_export_frame.sh"

exec bash "${SCRIPT_DIR}/batch_export_frame.sh" "$@"
