# LW 训练入口共用的 Bash 函数库。用 source 加载，参数传给函数。
#
# 示例（仓库根目录，仅读取和解析参数）
#   source scripts/lib/lw_train_args.sh
#   lw_parse_train_args Dwaq '--type leg|wheel --terrain Flat|Rough' --type wheel --num_envs 1024
#   lw_parse_ppo_train_args Roa '--type leg|wheel --terrain Flat|Rough' --type wheel --resume --max_iterations 1000
#   printf '%s\n' "${lw_common[@]}"
#
# 调用方式
#   lw_parse_train_args PROFILE HELP [选项...]  前两项必填，分别为训练类型和专用选项说明
#   lw_parse_ppo_train_args PROFILE HELP [...]  普通 PPO、DWAQ、ROA 和 AMP 系列共用，传参方式同上
#     --resume 未指定来源时用 latest。--checkpoint 文件、目录、latest 或 best 优先于 --load_run 运行名。
#     --load_run 自动启用续训。--no-resume_optimizer_state 保留新优化器和配置的学习率。
#     --max_iterations N 指定本次迭代数，--seed N 指定随机种子，-1 表示随机生成。
#   lw_exec_train TASK PROJECT [额外参数...]    前两项必填，调用后用训练进程替换当前 Shell
#   lw_extra 保留未由公共解析器处理的参数，调用方应检查或转发。
#
# 公共可选参数
#   --type MODE              leg（默认）或 wheel，仅 Dwaq、Roa、Distil、BeyondMimic 支持
#   --terrain NAME           Flat 或 Rough，Dwaq 和 Roa 默认 Rough，其他默认 Flat
#                            Distil 和 BeyondMimic 由入口固定地形，不接受此选项
#   --num_envs N             并行环境数，正整数，默认 4096，Distil 采用任务配置
#   --physics NAME           ovphysx（默认）或 newton_mjwarp，也可写 physics=NAME
#   --logger NAME            tensorboard（默认）或 wandb
#   --tensorboard            启动本机面板，默认只记录日志
#   --open-tensorboard       启动面板并打开浏览器
#   --tb-port PORT           面板端口 1～65535，默认 6006，需启用面板
#   -h, --help               显示帮助并退出

# Shared options for the LW training launchers. Source this file from Bash.
lw_usage_error() {
    printf '%s: %s\n' "${BASH_SOURCE[-1]##*/}" "$*" >&2
    exit 2
}

# Keep algorithm-specific flags in lw_extra, with their original argument boundaries.
lw_parse_train_args() {
    local profile=$1 specific=$2 key value
    shift 2
    local -A seen=()
    lw_physics=ovphysx
    lw_logger=tensorboard
    lw_count=4096
    lw_type=leg
    lw_terrain=Flat
    lw_extra=()
    lw_dashboard=()
    lw_port=
    case "$profile" in
        Dwaq|Roa) lw_terrain=Rough ;;
        Distil) lw_count= ;; # Use the registered task's own environment count.
    esac

    while (( $# )); do
        key=${1%%=*}
        case "$key" in
            -h|--help)
                printf '%s\n' "LW $profile training  $specific" \
                    "  --physics ovphysx|newton_mjwarp  (default ovphysx)" \
                    "  --logger tensorboard|wandb       (default tensorboard)" \
                    "  --num_envs N                     (default ${lw_count:-task setting})" \
                    "  --tensorboard | --open-tensorboard  [--tb-port PORT] (default 6006)" \
                    "  The dashboard is optional and listens only on 127.0.0.1."
                exit 0 ;;
            --tensorboard|--open-tensorboard)
                [[ $1 == "$key" ]] || lw_usage_error "$key takes no value"
                lw_dashboard+=("$key"); shift; continue ;;
            --physics|--logger|--num_envs|--tb-port|--terrain|--type) ;;
            physics) [[ $1 == physics=* ]] || lw_usage_error "Expected physics=VALUE"; key=--physics ;;
            --task|--headless|--log_project_name|--viz|--visualizer|agent.logger|env.scene.num_envs)
                lw_usage_error "Use launcher options instead of $key" ;;
            *) lw_extra+=("$1"); shift; continue ;;
        esac
        [[ ! -v seen[$key] ]] || lw_usage_error "Duplicate option $key"
        seen[$key]=1
        if [[ $1 == *=* ]]; then
            value=${1#*=}
        else
            shift
            value=${1:-}
        fi
        [[ -n $value && $value != --* ]] || lw_usage_error "Missing value for $key"
        shift
        case "$key" in
            --physics) lw_physics=$value ;;
            --logger) lw_logger=$value ;;
            --num_envs) lw_count=$value ;;
            --tb-port) lw_port=$value ;;
            --terrain)
                [[ $profile != Distil && $profile != BeyondMimic ]] || lw_usage_error "Unsupported $key"
                lw_terrain=$value ;;
            --type)
                case "$profile" in
                    Dwaq|Roa|Distil|BeyondMimic) lw_type=$value ;;
                    *) lw_usage_error "Unsupported $key" ;;
                esac ;;
        esac
    done

    [[ $lw_type == leg || $lw_type == wheel ]] || lw_usage_error "Expected --type leg or wheel"
    [[ $lw_terrain == Flat || $lw_terrain == Rough ]] || lw_usage_error "Expected --terrain Flat or Rough"
    [[ $lw_physics == ovphysx || $lw_physics == newton_mjwarp ]] || lw_usage_error "Invalid --physics"
    [[ $lw_logger == tensorboard || $lw_logger == wandb ]] || lw_usage_error "Invalid --logger"
    [[ -z $lw_count || $lw_count =~ ^[1-9][0-9]*$ ]] || lw_usage_error "Invalid --num_envs"
    if [[ -n $lw_port ]]; then
        (( ${#lw_dashboard[@]} )) || lw_usage_error "--tb-port requires --tensorboard or --open-tensorboard"
        [[ $lw_port =~ ^[1-9][0-9]{0,4}$ && $lw_port -le 65535 ]] || lw_usage_error "Invalid --tb-port"
        lw_dashboard+=("--tb-port=$lw_port")
    fi
    lw_common=("--logger=$lw_logger")
    if [[ -n $lw_count ]]; then lw_common+=("--num_envs=$lw_count"); fi
    lw_common+=(--headless "physics=$lw_physics")
}

# AMP also accepts variant-specific flags and native overrides after the common options.
lw_parse_ppo_train_args() {
    local profile=$1 specific=$2 key value custom_search=false
    shift 2
    lw_parse_train_args "$profile" "$specific
  --resume                         Resume from latest unless a source is specified
  --checkpoint FILE|DIR|latest|best  Explicit checkpoint, takes precedence over --load_run
  --load_run RUN                   Resume from a run name or pattern
  --no-resume_optimizer_state      Keep fresh optimizers and configured learning rates
  --max_iterations N               Positive iteration count for this invocation
  --seed N                         Nonnegative seed or -1 for a random seed" "$@"

    local -A seen=()
    set -- "${lw_extra[@]}"
    lw_extra=()
    while (( $# )); do
        key=${1%%=*}
        case "$key" in
            --resume|--no-resume_optimizer_state|--checkpoint|--load_run) ;;
            *)
                if [[ $profile == *Amp* ]]; then
                    if [[ $key == agent.load_run || $key == agent.load_checkpoint ]]; then custom_search=true; fi
                    lw_extra+=("$1"); shift; continue
                fi
                [[ $key == --max_iterations || $key == --seed ]] || lw_usage_error "Unknown option $1" ;;
        esac
        [[ ! -v seen[$key] ]] || lw_usage_error "Duplicate option $key"
        seen[$key]=1
        if [[ $key == --resume || $key == --no-resume_optimizer_state ]]; then
            [[ $1 == "$key" ]] || lw_usage_error "$key takes no value"
            lw_common+=("$key")
            shift
            continue
        fi
        if [[ $1 == *=* ]]; then value=${1#*=}; else shift; value=${1:-}; fi
        [[ -n $value && $value != --* ]] || lw_usage_error "Missing value for $key"
        shift
        case "$key" in
            --max_iterations) [[ $value =~ ^[1-9][0-9]*$ ]] || lw_usage_error "Invalid $key" ;;
            --seed) [[ $value == -1 || $value =~ ^[0-9]+$ ]] || lw_usage_error "Invalid $key" ;;
        esac
        lw_common+=("$key=$value")
    done

    # Native load_run alone only sets a search pattern. Bare resume would also match legacy runs.
    if [[ -v seen[--load_run] && ! -v seen[--resume] ]]; then
        lw_common+=(--resume)
    elif [[ -v seen[--resume] && ! -v seen[--checkpoint] && ! -v seen[--load_run] && $custom_search == false ]]; then
        lw_common+=(--checkpoint=latest)
    fi
}

lw_exec_train() {
    local task=$1 project=$2
    shift 2
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
    exec python scripts/reinforcement_learning/rsl_rl/train.py \
        "--task=$task" "--log_project_name=$project" \
        "${lw_common[@]}" "${lw_dashboard[@]}" "$@"
}
