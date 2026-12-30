#!/usr/bin/env bash
# 回放 LW 速度策略。示例需有对应任务的检查点。
#
# 示例（仓库根目录，isaaclab-3.1 环境）
#   bash scripts/start_play.sh --type wheel --terrain Flat --method Dwaq --max_steps 500
#   bash scripts/start_play.sh --type leg --terrain Rough --method Dwaq --checkpoint "logs/rsl_rl/LW_leg_rough_dwaq/run 1/"
#   bash scripts/start_play.sh --type leg --terrain Rough --method Roa --keyboard --checkpoint latest --max_steps 500
#   bash scripts/start_play.sh --type leg --terrain Flat --method Dwaq --keyboard --train_env_cfg --checkpoint latest
#   bash scripts/start_play.sh --type wheel --terrain Flat --method Dwaq --keyboard --free-camera
#
# 键盘控制
#   W/S 前进或后退，Q/E 左转或右转，可组合使用。同一轴的相反按键互相抵消。
#   A/D 左右横移，默认 Play 的横向速度范围为零。Leg Dwaq 在 Flat 和 Rough 的训练配置中支持横移。
#   松开全部按键或窗口失去焦点后，下一控制步速度指令归零。按住按键重置时保留指令。
#   默认镜头从环境 0 的 robot 后方 3 米、上方 0.5 米跟随位置和航向，重置后立即对准。
#   切换到场景传感器时暂停跟随，切回观察视角后重新对准。
#   两种镜头模式下 WASD 和 Q/E 都只控制机器人，退出键盘回放后恢复镜头按键。
#
# 可选参数
#   --type MODE              leg（默认）或 wheel
#   --terrain NAME           Flat（默认）或 Rough
#   --method NAME            Dwaq（默认）、Roa、teacher、student，两种模式均可，后两项仅支持 Rough
#                            leg 还支持 normal-ppo、Amp、Amp-Dwaq、Amp-Roa 和仅限 Flat 的 CommandAmp
#   --num_envs N             并行环境数，正整数，默认 500
#   --keyboard               在可见窗口中控制单个环境，自动设为 1 个环境
#   --free-camera            配合 --keyboard 关闭自动跟随，用鼠标控制镜头
#   --train_env_cfg          使用训练环境配置，包括训练时的随机扰动，默认使用 Play 配置
#   --evaluate               统计各环境首个回合，不能与 --max_steps 或 --keyboard 同用
#   --checkpoint SELECTOR    本地文件、运行目录、latest 或 best。相对路径以仓库根目录为准。
#                            传入目录时只在该目录内按编号选择最新的匹配 .pt 文件。
#                            未指定来源时默认 latest，按 run.json 匹配训练任务和 Agent。
#   --load_run RUN           按运行名或正则表达式查找。显式 --checkpoint 优先。
#   --physics NAME           ovphysx（默认）或 newton_mjwarp
#   --viz NAME               newton（默认）、newton_rtx 或 none
#   --headless               等价于 --viz none，不能与 --viz 同用
#   --max_steps N            正整数，限制回放控制步数
#   --video [SOURCE]         录像，省略来源时使用 viz
#   --video_length N         录像步数，录像时若同时指定 --max_steps，两者须一致
#   --export_dir [DIR]       导出 JIT 和 ONNX，需新目录，省略路径时用检查点旁的 exported
#   -h, --help               查看全部回放选项。脚本自动选择任务，不接受 --task。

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
            echo "Use --checkpoint FILE|DIR|latest|best (default latest) or --load_run PATTERN"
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
