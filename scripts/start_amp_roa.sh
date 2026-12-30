#!/usr/bin/env bash
# 训练 LW 腿式 AMP-ROA 策略。
#
# 示例（仓库根目录，isaaclab-3.1 环境）
#   bash scripts/start_amp_roa.sh --terrain Rough --velocity on
#   bash scripts/start_amp_roa.sh --velocity off --rsi-probability 0 --physics newton_mjwarp
#
# 可选参数
#   --terrain NAME           Flat（默认）或 Rough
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

exec bash "$(dirname -- "${BASH_SOURCE[0]}")/start_amp.sh" --amp-roa "$@"
