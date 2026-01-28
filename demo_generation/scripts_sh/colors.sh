#!/usr/bin/env bash
# Lightweight color helpers (no external deps).
# Usage:
#   source colors.sh
#   info "msg"; warn "msg"; err "msg"

set -euo pipefail

# Only enable colors when stderr is a TTY and NO_COLOR is not set.
if [[ -t 2 ]] && [[ -z "${NO_COLOR:-}" ]]; then
  _C_RESET=$'\033[0m'
  _C_BOLD=$'\033[1m'
  _C_DIM=$'\033[2m'
  _C_RED=$'\033[31m'
  _C_GREEN=$'\033[32m'
  _C_YELLOW=$'\033[33m'
  _C_BLUE=$'\033[34m'
  _C_CYAN=$'\033[36m'
else
  _C_RESET=""; _C_BOLD=""; _C_DIM=""; _C_RED=""; _C_GREEN=""; _C_YELLOW=""; _C_BLUE=""; _C_CYAN=""
fi

# Colorize message but keep absolute paths (tokens starting with '/') uncolored.
_color_msg_keep_paths() {
  local color="$1"; shift
  local out=""
  local tok
  for tok in "$@"; do
    if [[ "${tok}" == /* ]]; then
      out+="${_C_RESET}${tok}${color} "
    else
      out+="${tok} "
    fi
  done
  # Trim trailing space
  printf '%s' "${out% }"
}

# "Primary" message: action/step (brighter). Paths stay uncolored.
step() {
  local msg
  msg="$(_color_msg_keep_paths "${_C_CYAN}${_C_BOLD}" "$@")"
  echo "${_C_BLUE}[INFO]${_C_RESET} ${_C_CYAN}${_C_BOLD}${msg}${_C_RESET}" >&2
}

# "Secondary" message: details (dimmer). Paths stay uncolored.
detail() {
  local msg
  msg="$(_color_msg_keep_paths "${_C_DIM}" "$@")"
  echo "${_C_BLUE}[INFO]${_C_RESET} ${_C_DIM}${msg}${_C_RESET}" >&2
}

info() {
  local msg
  msg="$(_color_msg_keep_paths "${_C_BLUE}" "$@")"
  echo "${_C_BLUE}[INFO]${_C_RESET} ${_C_BLUE}${msg}${_C_RESET}" >&2
}

warn() {
  local msg
  msg="$(_color_msg_keep_paths "${_C_YELLOW}" "$@")"
  echo "${_C_YELLOW}[WARN]${_C_RESET} ${_C_YELLOW}${msg}${_C_RESET}" >&2
}

err() {
  local msg
  msg="$(_color_msg_keep_paths "${_C_RED}" "$@")"
  echo "${_C_RED}[ERROR]${_C_RESET} ${_C_RED}${msg}${_C_RESET}" >&2
}

ok() {
  local msg
  msg="$(_color_msg_keep_paths "${_C_GREEN}" "$@")"
  echo "${_C_GREEN}[OK]${_C_RESET} ${_C_GREEN}${msg}${_C_RESET}" >&2
}

# Quiet mode: suppress non-critical logs
if [[ "${DEMOGEN_QUIET:-}" == "1" || "${DEMOGEN_QUIET:-}" == "true" || "${DEMOGEN_QUIET:-}" == "True" ]]; then
  step() { :; }
  detail() { :; }
  info() { :; }
  ok() { :; }
fi
