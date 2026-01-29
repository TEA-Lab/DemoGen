#!/usr/bin/env bash
# DEPRECATED: kept for backward compatibility.
# New name (RoboTwin-style): demogen.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# shellcheck source=colors.sh
source "${SCRIPT_DIR}/colors.sh"
step "脚本说明：兼容入口（DEPRECATED），转发到：demogen.sh"

exec bash "${SCRIPT_DIR}/demogen.sh" "$@"
