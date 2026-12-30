#!/usr/bin/env bash
# 回放 LW BeyondMimic 策略。示例需有对应转换方向的检查点。
#
# 示例（仓库根目录，isaaclab-3.1 环境）
#   bash scripts/start_play_beyondmimic.sh --type leg --checkpoint latest --show-reference --max_steps 500
#   bash scripts/start_play_beyondmimic.sh --type wheel --checkpoint latest --motion-mode randomized_phase --max_steps 500
#
# 可选参数
#   --type MODE              leg（默认，腿转轮）或 wheel（轮转腿）
#   --motion-mode MODE       nominal_start（默认）、randomized_start 或 randomized_phase
#   --train_env_cfg          使用训练环境配置，此时仅允许 randomized_phase
#   --show-reference         显示参考动作的坐标系标记
#   --num_envs 1             仅支持单环境，不支持 --keyboard
#   --evaluate               统计首个回合，不能与 --max_steps 同用
#   --checkpoint SELECTOR    本地文件、运行目录、latest 或 best，省略时按策略配置查找
#   --load_run RUN           指定搜索检查点的训练运行
#   --physics NAME           ovphysx（默认）或 newton_mjwarp
#   --viz NAME               newton（默认）、newton_rtx 或 none
#   --headless               等价于 --viz none，不能与 --viz 同用
#   --max_steps N            正整数，限制回放控制步数
#   --video [SOURCE]         录像，省略来源时使用 viz
#   --video_length N         录像步数，录像时若同时指定 --max_steps，两者须一致
#   --export_dir [DIR]       导出 JIT 和 ONNX，需新目录，省略路径时用检查点旁的 exported
#   -h, --help               查看全部回放选项。脚本自动选择任务，不接受 --task。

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
