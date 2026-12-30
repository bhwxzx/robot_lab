#!/usr/bin/env bash
# 用零动作或随机动作测试环境，无需训练或加载策略。
#
# 示例（在仓库根目录使用 isaaclab-3.1 环境）
#   bash scripts/start_test_agent.sh --agent zero --num_envs 16 --max_steps 200
#   bash scripts/start_test_agent.sh --agent random --physics newton_mjwarp --viz none --num_envs 32 --max_steps 1000
#   bash scripts/start_test_agent.sh --task RobotLab-Isaac-Velocity-Rough-LW-wheel-Roa-v0 --max_steps 100
#
# 可选参数（支持 --参数 值 和 --参数=值）
# 以下四项须写全参数名，每项最多指定一次。例如请用 --max_steps，不能缩写为 --max_step。
#   --agent zero|random    默认 zero，每步使用零动作。random 从动作空间采样。
#   --task ID              默认 RobotLab-Isaac-Velocity-Flat-LW-wheel-Dwaq-v0
#   --num_envs N           正整数，默认 500 个并行环境
#   --max_steps N          正整数，按控制步计。普通测试不指定时持续运行，按 Ctrl+C 停止。
#
# 其他常用选项
#   --physics NAME         ovphysx（LW 默认）或 newton_mjwarp
#   --viz NAME             none（无窗口）、newton、newton_rtx 等，默认沿用任务配置
#   --device DEVICE        仿真设备，例如 cuda:0
#   -h, --help             显示本说明并退出
# 其他参数原样传给对应的 Isaac Lab 测试入口。可用 python -B scripts/tools/zero_agent.py --help 查看。

set -euo pipefail

usage_error() {
    printf 'start_test_agent.sh: %s\n' "$1" >&2
    exit 2
}

# Isaac Lab 的参数解析器会接受缩写并采用最后一个值，转发前先拦截这四项的缩写。
is_test_agent_option() {
    local option
    [[ $1 == --?* ]] || return 1
    for option in --agent --task --num_envs --max_steps; do
        [[ $option == "$1"* ]] || continue
        [[ $1 == "$option" ]] || usage_error "Use the full option name $option instead of $1"
        return 0
    done
    return 1
}

agent=zero
task=RobotLab-Isaac-Velocity-Flat-LW-wheel-Dwaq-v0
num_envs=500
agent_args=()
declare -A seen=()
while (( $# )); do
    key=${1%%=*}
    if [[ $key == -h || $key == --help ]]; then
        sed -n -E '2,/^$/s/^# ?//p' "${BASH_SOURCE[0]}"
        exit 0
    fi
    if ! is_test_agent_option "$key"; then
        agent_args+=("$1")
        shift
        continue
    fi
    [[ ! -v seen[$key] ]] || usage_error "Duplicate option $key"
    seen[$key]=1
    if [[ $1 == *=* ]]; then
        value=${1#*=}
    else
        shift
        value=${1:-}
    fi
    [[ -n $value && $value != -* ]] || usage_error "Missing value for $key"
    shift
    case "$key" in
        --agent)
            [[ $value == zero || $value == random ]] || usage_error "Expected --agent zero or random"
            agent=$value ;;
        --task) task=$value ;;
        --num_envs|--max_steps)
            [[ $value =~ ^[1-9][0-9]*$ ]] || usage_error "Expected a positive integer for $key"
            if [[ $key == --num_envs ]]; then
                num_envs=$value
            else
                agent_args+=("--max_steps=$value")
            fi ;;
    esac
done

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
exec python -B "scripts/tools/${agent}_agent.py" "--task=$task" "--num_envs=$num_envs" "${agent_args[@]}"
