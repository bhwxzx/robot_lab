#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/lib/lw_train_args.sh"

kind=Amp
project=LW_leg_locomotion_amp
case ${1:-} in
    --command-amp) kind=CommandAmp; project=LW_leg_locomotion_command_amp; shift ;;
    --amp-dwaq) kind=Amp-Dwaq; project=LW_leg_locomotion_amp_dwaq; shift ;;
    --amp-roa) kind=Amp-Roa; project=LW_leg_locomotion_amp_roa; shift ;;
esac

terrain_help="--terrain Flat|Rough"
velocity_help=" --velocity on|off"
if [[ $kind == CommandAmp ]]; then terrain_help="--terrain Flat"; fi
if [[ $kind == Amp-Dwaq ]]; then velocity_help=""; fi
lw_parse_train_args "$kind" "$terrain_help$velocity_help --rsi-probability P --rsi-path DIR" "$@"
if [[ $kind == CommandAmp && $lw_terrain != Flat ]]; then
    lw_usage_error "CommandAmp requires Flat terrain"
fi

set -- "${lw_extra[@]}"
train_args=()
declare -A amp_seen=()
while (( $# )); do
    option=${1%%=*}
    case "$option" in
        --velocity|--rsi-probability|--rsi-path) ;;
        --rsi-*) lw_usage_error "Unknown RSI option: $1" ;;
        *) train_args+=("$1"); shift; continue ;;
    esac
    [[ ! -v amp_seen[$option] ]] || lw_usage_error "Duplicate option $option"
    amp_seen[$option]=1
    if [[ $1 == *=* ]]; then value=${1#*=}; else shift; value=${1:-}; fi
    [[ -n $value && $value != --* ]] || lw_usage_error "Missing value for $option"
    shift
    case "$option" in
        --velocity)
            [[ $kind != Amp-Dwaq ]] || lw_usage_error "AMP-DWAQ always estimates velocity through its VAE"
            case "$value" in
                on|true) train_args+=(agent.use_velocity_estimation=true) ;;
                off|false) train_args+=(agent.use_velocity_estimation=false) ;;
                *) lw_usage_error "Expected --velocity on or off" ;;
            esac ;;
        --rsi-probability) train_args+=("agent.amp_rsi_probability=$value") ;;
        --rsi-path) train_args+=("agent.amp_rsi_path=\"$value\"") ;;
    esac
done
lw_exec_train "RobotLab-Isaac-Velocity-$lw_terrain-LW-leg-$kind-v0" "$project" "${train_args[@]}"
