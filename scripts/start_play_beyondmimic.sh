#!/usr/bin/env bash
set -euo pipefail

mode=leg
play_args=()
while (( $# )); do
    case $1 in
        --type)
            (( $# > 1 )) || { echo "Missing value for --type" >&2; exit 2; }
            shift; mode=$1 ;;
        --type=*) mode=${1#*=} ;;
        --task|--task=*) echo "Select the task with --type leg or wheel" >&2; exit 2 ;;
        -h|--help) echo "LW BeyondMimic: --type leg|wheel"; play_args+=("--help") ;;
        --) ;; # Accept the legacy separator.
        *) play_args+=("$1") ;;
    esac
    shift
done
[[ $mode == leg || $mode == wheel ]] || { echo "Expected --type leg or wheel" >&2; exit 2; }

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec python scripts/reinforcement_learning/rsl_rl/play.py \
    "--task=RobotLab-Isaac-BeyondMimic-Flat-LW-$mode-v0" "${play_args[@]}"
