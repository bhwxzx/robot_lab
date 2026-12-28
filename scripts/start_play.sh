#!/usr/bin/env bash
set -euo pipefail

terrain=Flat
mode=leg
method=Dwaq
play_args=()
while (( $# )); do
    option=${1%%=*}
    case $option in
        --type|--terrain|--method)
            if [[ $1 == *=* ]]; then value=${1#*=}; else shift; value=${1:-}; fi
            case "$option=$value" in
                --type=leg|--type=wheel) mode=$value ;;
                --terrain=Flat|--terrain=Rough) terrain=$value ;;
                --method=normal-ppo|--method=Dwaq|--method=Roa|--method=teacher|--method=student|\
                --method=Amp|--method=CommandAmp|--method=Amp-Dwaq|--method=Amp-Roa) method=$value ;;
                *) echo "Invalid or missing $option: $value" >&2; exit 2 ;;
            esac ;;
        --task) echo "Select the task with --type, --terrain and --method" >&2; exit 2 ;;
        -h|--help)
            echo "LW Velocity: --type leg|wheel --terrain Flat|Rough --method NAME"
            echo "Methods: normal-ppo Dwaq Roa teacher student Amp CommandAmp Amp-Dwaq Amp-Roa"
            play_args+=("--help") ;;
        --) ;; # Accept the legacy separator while keeping the task under launcher control.
        *) play_args+=("$1") ;;
    esac
    shift
done
if [[ $mode == wheel && ! $method =~ ^(Dwaq|Roa|teacher|student)$ ]] ||
   [[ $method =~ ^(teacher|student)$ && $terrain != Rough ]] ||
   [[ $method == CommandAmp && $terrain != Flat ]]; then
    echo "Unsupported LW velocity task: $mode $terrain $method" >&2
    exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec python scripts/reinforcement_learning/rsl_rl/play.py \
    "--task=RobotLab-Isaac-Velocity-$terrain-LW-$mode-$method-v0" "${play_args[@]}"
