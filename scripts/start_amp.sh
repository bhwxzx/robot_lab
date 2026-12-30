#!/usr/bin/env bash
# 训练 LW 腿式 AMP 速度策略。
#
# 示例（仓库根目录，isaaclab-3.1 环境）
#   bash scripts/start_amp.sh --terrain Rough --velocity on
#   bash scripts/start_amp.sh --terrain Flat --rsi-probability 0 --tensorboard
#   bash scripts/start_amp.sh --amp-roa --velocity off --resume
#
# 可选参数
#   --command-amp | --amp-dwaq | --amp-roa    可选变体，若使用必须放在首位，默认普通 AMP
#   --terrain NAME           Flat（默认）或 Rough，CommandAMP 仅支持 Flat
#   --velocity on|off        速度估计，默认 on，也接受 true|false，AMP-DWAQ 不接受此项
#   --rsi-probability P      参考状态初始化概率，范围 [0, 1]，默认 0.5，设为 0 可关闭
#   --rsi-path DIR           RSI 数据包目录，默认使用项目自带数据，建议传绝对路径
#   --resume                 从当前任务和 agent 的最新匹配运行续训
#   --load_run RUN           指定运行名或正则表达式，自动启用续训
#   --checkpoint REF         文件、目录、latest 或 best，优先于 --load_run
#   --no-resume_optimizer_state  不恢复优化器，使用本次配置的学习率
#   --num_envs N             并行环境数，正整数，默认 4096
#   --physics NAME           ovphysx（默认）或 newton_mjwarp
#   --logger NAME            tensorboard（默认）或 wandb
#   --tensorboard            启动本机面板，默认只记录日志
#   --open-tensorboard       启动面板并打开浏览器
#   --tb-port PORT           面板端口 1～65535，默认 6006，需启用面板
#   -h, --help               显示帮助并退出
# 其他训练参数会转交 train.py。任务、日志项目名和无窗口模式由脚本设置。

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
lw_parse_ppo_train_args "$kind" "$terrain_help$velocity_help --rsi-probability P --rsi-path DIR" "$@"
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
