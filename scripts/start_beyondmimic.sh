#!/usr/bin/env bash
# 训练 LW BeyondMimic 动作跟踪，固定使用 Flat 地形。
#
# 示例（仓库根目录，isaaclab-3.1 环境）
#   bash scripts/start_beyondmimic.sh --type leg
#   bash scripts/start_beyondmimic.sh --type wheel --num_envs 2048 --tensorboard
#
# 可选参数
#   --type MODE              leg（默认，腿转轮）或 wheel（轮转腿）
#   --num_envs N             并行环境数，正整数，默认 4096
#   --physics NAME           ovphysx（默认）或 newton_mjwarp
#   --logger NAME            tensorboard（默认）或 wandb
#   --tensorboard            启动本机面板，默认只记录日志
#   --open-tensorboard       启动面板并打开浏览器
#   --tb-port PORT           面板端口 1～65535，默认 6006，需启用面板
#   -h, --help               显示帮助并退出

set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/lib/lw_train_args.sh"

lw_parse_train_args BeyondMimic "--type leg|wheel" "$@"
(( ${#lw_extra[@]} == 0 )) || lw_usage_error "Unknown option ${lw_extra[0]}"
lw_exec_train "RobotLab-Isaac-BeyondMimic-Flat-LW-${lw_type}-v0" \
    "LW_${lw_type}_beyondmimic"
