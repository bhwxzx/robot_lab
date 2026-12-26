#!/usr/bin/env bash
# Run in the isaaclab-3.1 environment. Each stage gets a fresh simulator process.
set -euo pipefail

usage() {
    cat <<'USAGE'
Usage: bash scripts/start_distil.sh [--type leg|wheel] [--physics ovphysx|newton_mjwarp]
       [--stage all|teacher|student] [--resume] [--checkpoint FILE]
       [--num_envs N] [--logger wandb|tensorboard]

Defaults are leg, ovphysx, all, wandb and the task's environment count.
all       Train a teacher, verify its final checkpoint, then distil a new student.
teacher   Run only PPO. With --resume, both teacher and all require a PPO checkpoint.
student   Supply a teacher checkpoint to start or --resume with a student checkpoint.
USAGE
}

fail() { printf 'start_distil.sh: %s\n' "$*" >&2; exit 2; }

mode=leg
physics=ovphysx
stage=all
checkpoint=
resume=false
logger=wandb
num_envs=
while (( $# )); do
    case $1 in
        -h|--help) usage; exit 0 ;;
        --resume) resume=true; shift; continue ;;
        --*=*) key=${1%%=*}; value=${1#*=}; shift ;;
        --type|--physics|--stage|--checkpoint|--num_envs|--logger)
            (( $# >= 2 )) || fail "Missing value for $1"
            key=$1; value=$2; shift 2 ;;
        *) fail "Unknown option $1" ;;
    esac
    [[ -n $value ]] || fail "Missing value for $key"
    case $key in
        --type) mode=$value ;;
        --physics) physics=$value ;;
        --stage) stage=$value ;;
        --checkpoint) checkpoint=$value ;;
        --num_envs) num_envs=$value ;;
        --logger) logger=$value ;;
        *) fail "Unknown option $key" ;;
    esac
done
[[ $mode == leg || $mode == wheel ]] || fail "Invalid --type"
[[ $physics == ovphysx || $physics == newton_mjwarp ]] || fail "Invalid --physics"
[[ $stage == all || $stage == teacher || $stage == student ]] || fail "Invalid --stage"
[[ $logger == wandb || $logger == tensorboard ]] || fail "Invalid --logger"
[[ -z $num_envs || $num_envs =~ ^[1-9][0-9]*$ ]] || fail "Invalid --num_envs"
if [[ $stage == student || $resume == true ]]; then
    [[ -f $checkpoint ]] || fail "An explicit local --checkpoint FILE is required"
    checkpoint=$(realpath -e -- "$checkpoint")
elif [[ -n $checkpoint ]]; then
    fail "Use --resume for a PPO checkpoint or --stage student to distil it"
fi

cd "$(dirname "${BASH_SOURCE[0]}")/.."
run_id=$(date +%Y-%m-%d_%H-%M-%S_%6N)
teacher_dir="$PWD/logs/rsl_rl/LW_${mode}_rough_teacher/$run_id"
student_dir="$PWD/logs/rsl_rl/LW_${mode}_rough_student/$run_id"
[[ ! -e $teacher_dir && ! -e $student_dir ]] || fail "Run directory already exists"
task="RobotLab-Isaac-Velocity-Rough-LW-$mode"
common=(--run_timestamp "$run_id" --headless --logger "$logger" "physics=$physics")
if [[ -n $num_envs ]]; then common+=(--num_envs "$num_envs"); fi
train=scripts/reinforcement_learning/rsl_rl/train.py
# A KeyboardInterrupt can be suppressed by Isaac Lab. Never continue to the next stage on a signal.
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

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
