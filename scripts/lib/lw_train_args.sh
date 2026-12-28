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

lw_exec_train() {
    local task=$1 project=$2
    shift 2
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
    exec python scripts/reinforcement_learning/rsl_rl/train.py \
        "--task=$task" "--log_project_name=$project" \
        "${lw_common[@]}" "${lw_dashboard[@]}" "$@"
}
