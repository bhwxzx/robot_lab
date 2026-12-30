#!/usr/bin/env bash
# 训练 LW DWAQ 速度策略。
#
# 示例（仓库根目录，isaaclab-3.1 环境）
#   bash scripts/start_dwaq.sh
#   bash scripts/start_dwaq.sh --type wheel --terrain Flat --physics newton_mjwarp --num_envs 2048
#   bash scripts/start_dwaq.sh --type leg --resume --checkpoint /path/to/model_20000.pt --max_iterations 10000
#   bash scripts/start_dwaq.sh --type wheel --resume --no-resume_optimizer_state
#
# 可选参数
#   --type MODE              leg（默认）或 wheel
#   --terrain NAME           Rough（默认）或 Flat
#   --num_envs N             并行环境数，正整数，默认 4096
#   --max_iterations N       本次训练的迭代次数，正整数，省略时沿用任务配置
#   --seed N                 非负随机种子，-1 随机生成，省略时沿用任务配置
#   --resume                 续训，未指定来源时使用 latest，按运行清单匹配任务和 Agent
#   --checkpoint SOURCE      指定文件、运行目录、latest 或 best，优先于 --load_run
#                            相对路径以仓库根目录为准
#   --load_run RUN           按实验下的运行名或正则表达式查找，自动启用续训
#   --no-resume_optimizer_state  续训时使用新优化器和配置的学习率，默认恢复优化器
#   --physics NAME           ovphysx（默认）或 newton_mjwarp
#   --logger NAME            tensorboard（默认）或 wandb
#   --tensorboard            启动本机面板，默认只记录日志
#   --open-tensorboard       启动面板并打开浏览器
#   --tb-port PORT           面板端口 1～65535，默认 6006，需启用面板
#   -h, --help               显示帮助并退出

set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/lib/lw_train_args.sh"

lw_parse_ppo_train_args Dwaq "--type leg|wheel --terrain Flat|Rough" "$@"
lw_exec_train "RobotLab-Isaac-Velocity-${lw_terrain}-LW-${lw_type}-Dwaq-v0" \
    "LW_${lw_type}_locomotion_dwaq"
