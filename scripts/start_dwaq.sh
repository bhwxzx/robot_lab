#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/lib/lw_train_args.sh"

lw_parse_train_args Dwaq "--type leg|wheel --terrain Flat|Rough" "$@"
(( ${#lw_extra[@]} == 0 )) || lw_usage_error "Unknown option ${lw_extra[0]}"
lw_exec_train "RobotLab-Isaac-Velocity-${lw_terrain}-LW-${lw_type}-Dwaq-v0" \
    "LW_${lw_type}_locomotion_dwaq"
