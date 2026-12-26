#!/usr/bin/env bash
set -euo pipefail

terrain=Flat
kind=Amp
project=LW_leg_locomotion_amp
case ${1:-} in
    --command-amp) kind=CommandAmp; project=LW_leg_locomotion_command_amp; shift ;;
    --amp-dwaq) kind=Amp-Dwaq; project=LW_leg_locomotion_amp_dwaq; shift ;;
    --amp-roa) kind=Amp-Roa; project=LW_leg_locomotion_amp_roa; shift ;;
esac

train_args=()
while (( $# )); do
    case "$1" in
        --terrain|--physics|--velocity|--rsi-probability|--rsi-path)
            option=$1
            value=${2:?"Missing value for $1"}
            shift ;;
        --terrain=*|--physics=*|--velocity=*|--rsi-probability=*|--rsi-path=*)
            option=${1%%=*}
            value=${1#*=} ;;
        --rsi-*) echo "Unknown RSI option: $1" >&2; exit 2 ;;
        *) train_args+=("$1"); shift; continue ;;
    esac
    case "$option" in
        --terrain) terrain=$value ;;
        --physics)
            case "$value" in
                ovphysx|newton_mjwarp) train_args+=("physics=$value") ;;
                *) echo "Expected --physics ovphysx or newton_mjwarp" >&2; exit 2 ;;
            esac ;;
        --velocity)
            if [[ $kind == Amp-Dwaq ]]; then
                echo "AMP-DWAQ always estimates velocity through its VAE" >&2
                exit 2
            fi
            case "$value" in
                on|true) train_args+=(agent.use_velocity_estimation=true) ;;
                off|false) train_args+=(agent.use_velocity_estimation=false) ;;
                *) echo "Expected --velocity on or off" >&2; exit 2 ;;
            esac ;;
        --rsi-*)
            case "$option" in
                --rsi-probability) train_args+=("agent.amp_rsi_probability=$value") ;;
                --rsi-path) train_args+=("agent.amp_rsi_path=\"$value\"") ;;
            esac ;;
    esac
    shift
done

if [[ $terrain != Flat && ( $kind == CommandAmp || $terrain != Rough ) ]]; then
    printf 'Unsupported LW Leg %s terrain %s\n' "$kind" "$terrain" >&2
    exit 2
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec python scripts/reinforcement_learning/rsl_rl/train.py \
    --task="RobotLab-Isaac-Velocity-$terrain-LW-leg-$kind-v0" \
    --log_project_name="$project" \
    --logger=wandb \
    --num_envs=4096 \
    --headless \
    "${train_args[@]}"
