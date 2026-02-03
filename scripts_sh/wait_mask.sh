#!/usr/bin/env bash
# Wrapper to the module wait_mask.sh (kept for compatibility)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${SCRIPT_DIR}/modules/wait_mask.sh" "$@"
