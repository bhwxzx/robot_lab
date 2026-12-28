#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/lib/lw_train_args.sh"

lw_parse_train_args BeyondMimic "--type leg|wheel" "$@"
(( ${#lw_extra[@]} == 0 )) || lw_usage_error "Unknown option ${lw_extra[0]}"
lw_exec_train "RobotLab-Isaac-BeyondMimic-Flat-LW-${lw_type}-v0" \
    "LW_${lw_type}_beyondmimic"
