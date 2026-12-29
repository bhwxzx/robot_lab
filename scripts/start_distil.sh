#!/usr/bin/env bash
# Run in the isaaclab-3.1 environment. Each stage gets a fresh simulator process.
set -euo pipefail

source "$(dirname -- "${BASH_SOURCE[0]}")/lib/lw_train_args.sh"
lw_parse_train_args Distil "--type leg|wheel --stage all|teacher|student [--resume] [--checkpoint FILE]
  all       Verify the teacher's final checkpoint before starting a new student.
  teacher   Run only PPO. With --resume, teacher and all require a PPO checkpoint.
  student   Supply a teacher checkpoint to start or --resume with a student checkpoint." "$@"

mode=$lw_type
stage=all
checkpoint=
resume=false
set -- "${lw_extra[@]}"
declare -A stage_seen=()
while (( $# )); do
    key=${1%%=*}
    case "$key" in
        --resume) [[ $1 == --resume ]] || lw_usage_error "Unexpected value for --resume"
                  resume=true; shift; continue ;;
        --stage|--checkpoint) ;;
        *) lw_usage_error "Unknown option $1" ;;
    esac
    [[ ! -v stage_seen[$key] ]] || lw_usage_error "Duplicate option $key"
    stage_seen[$key]=1
    if [[ $1 == *=* ]]; then value=${1#*=}; else shift; value=${1:-}; fi
    [[ -n $value && $value != --* ]] || lw_usage_error "Missing value for $key"
    shift
    if [[ $key == --stage ]]; then stage=$value; else checkpoint=$value; fi
done
[[ $stage == all || $stage == teacher || $stage == student ]] || lw_usage_error "Invalid --stage"
if [[ $stage == student || $resume == true ]]; then
    [[ -f $checkpoint ]] || lw_usage_error "An explicit local --checkpoint FILE is required"
    checkpoint=$(realpath -e -- "$checkpoint")
elif [[ -n $checkpoint ]]; then
    lw_usage_error "Use --resume for a PPO checkpoint or --stage student to distil it"
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."
run_id=$(date +%Y-%m-%d_%H-%M-%S_%6N)
teacher_dir="$PWD/logs/rsl_rl/LW_${mode}_rough_teacher/$run_id"
student_dir="$PWD/logs/rsl_rl/LW_${mode}_rough_student/$run_id"
[[ ! -e $teacher_dir && ! -e $student_dir ]] || lw_usage_error "Run directory already exists"
task="RobotLab-Isaac-Velocity-Rough-LW-$mode"
common=(--run_timestamp "$run_id" "${lw_common[@]}")
train=scripts/reinforcement_learning/rsl_rl/train.py
# A KeyboardInterrupt can be suppressed by Isaac Lab. Never continue to the next stage on a signal.
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

if [[ $stage == all && ${#lw_dashboard[@]} -gt 0 ]]; then
    # Each train.py process checks its backend. Only the shared dashboard starts before train.py.
    python -B -m robot_lab.rl.rsl_rl_runtime
    # Keep one dashboard alive across both simulator processes. Closing the pipe
    # releases only our worker, including on interrupts and failed handoffs.
    exec {dashboard_fd}> >(export CUDA_VISIBLE_DEVICES=""; exec python -B scripts/reinforcement_learning/rsl_rl/tensorboard_utils.py \
        "${lw_dashboard[@]}" "${teacher_dir%/*}" "${student_dir%/*}" >&2)
    dashboard_pid=$!
    trap 'exec {dashboard_fd}>&-; wait "$dashboard_pid" || true' EXIT
else
    common+=("${lw_dashboard[@]}")
fi

if [[ $stage != student ]]; then
    teacher_task="$task-teacher-v0"
    start=0
    args=()
    if [[ $resume == true ]]; then
        start=$(python - "$checkpoint" "$teacher_task" <<'PY'
import sys
from pathlib import Path
from scripts.reinforcement_learning.rsl_rl.train import check_lw_checkpoint
print(check_lw_checkpoint(Path(sys.argv[1]), sys.argv[2], resume=True))
PY
)
        args+=(--resume --checkpoint "$checkpoint")
    fi
    printf 'Teacher run %s\n' "$teacher_dir"
    python "$train" --task "$teacher_task" --log_project_name "LW_${mode}_locomotion_teacher" \
        "${common[@]}" "${args[@]}"
    checkpoint=$(python - "$teacher_dir" "$teacher_task" "$start" <<'PY'
import sys
from pathlib import Path
from scripts.reinforcement_learning.rsl_rl.train import completed_teacher_checkpoint
print(completed_teacher_checkpoint(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])))
PY
)
    printf 'Verified Teacher checkpoint %s\n' "$checkpoint"
    if [[ $stage == teacher ]]; then exit 0; fi
    resume=false
fi

args=(--checkpoint "$checkpoint")
if [[ $resume == true ]]; then args+=(--resume); fi
printf 'Student run %s from %s\n' "$student_dir" "$checkpoint"
python "$train" --task "$task-student-v0" --log_project_name "LW_${mode}_locomotion_student" \
    "${common[@]}" "${args[@]}"
