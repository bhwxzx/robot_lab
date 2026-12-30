#!/usr/bin/env bash
# 训练 LW 腿式 CommandAMP 策略。参考动作重置时匹配当前速度指令。
#
# 示例（仓库根目录，isaaclab-3.1 环境）
#   bash scripts/start_command_amp.sh --terrain Flat --velocity on
#   bash scripts/start_command_amp.sh --rsi-probability 0 --num_envs 2048
#
# 可选参数
#   --terrain NAME           仅支持 Flat（默认）
#   --velocity on|off        速度估计，默认 on，也接受 true|false
#   --rsi-probability P      参考状态初始化概率，范围 [0, 1]，默认 0.5，设为 0 可关闭
#   --rsi-path DIR           RSI 数据包目录，默认使用项目自带数据，建议传绝对路径
#   --num_envs N             并行环境数，正整数，默认 4096
#   --physics NAME           ovphysx（默认）或 newton_mjwarp
#   --logger NAME            tensorboard（默认）或 wandb
#   --tensorboard            启动本机面板，默认只记录日志
#   --open-tensorboard       启动面板并打开浏览器
#   --tb-port PORT           面板端口 1～65535，默认 6006，需启用面板
#   -h, --help               显示帮助并退出
# 其他训练参数会转交 train.py。任务、日志项目名和无窗口模式由脚本设置。

set -euo pipefail

# Match the current velocity on reference resets. Use --rsi-probability 0 to disable RSI.
exec bash "$(dirname -- "${BASH_SOURCE[0]}")/start_amp.sh" --command-amp "$@"
