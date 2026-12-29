#!/usr/bin/env python3
"""Evaluate an LW native, JIT or ONNX policy against a source-bound scenario."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

# Evidence checks and rollout callbacks import sibling modules lazily. Use the
# same module names under python -m as when executing this script directly.
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
if __package__ and str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import cli_args
import policy_evaluation_evidence as evidence
import policy_evaluation_telemetry as telemetry
from evaluation import native

# The evidence module resolves the matching skill scripts from this checkout.
from algorithm_profiles import lw_classes, require_lw_runtime


def _parse_arguments(argv: list[str]):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--task", required=True, help="Exact registered training task")
    parser.add_argument(
        "--agent",
        default="rsl_rl_cfg_entry_point",
        help="Agent configuration entry point",
    )
    parser.add_argument("--checkpoint", required=True, help="Checkpoint bound to the selected run")
    parser.add_argument("--artifact_kind", choices=("native", "jit", "onnx"), required=True)
    parser.add_argument("--artifact_path", required=True)
    parser.add_argument("--artifact_sha256", required=True)
    parser.add_argument("--candidate_id", required=True)
    parser.add_argument("--checkpoint_sha256", required=True)
    parser.add_argument("--scenario_id", required=True)
    parser.add_argument("--scenario_overrides_json", default="{}")
    parser.add_argument("--command_schedule_json", default="[]")
    parser.add_argument("--duration_steps", type=int, required=True)
    parser.add_argument("--executor_run_id")
    parser.add_argument("--evaluation_id", required=True)
    parser.add_argument("--result_path", required=True)
    parser.add_argument("--run_id", required=True)
    parser.add_argument("--run_identity_path", required=True)
    parser.add_argument("--run_identity_file_sha256", required=True)
    parser.add_argument("--video_path")
    parser.add_argument("--no_video", action="store_true")
    parser.add_argument("--allow_training_overlap", action="store_true")
    parser.add_argument("--follow_robot_camera", action="store_true")
    parser.add_argument(
        "--follow_camera_offset_json",
        default=None,
        help="World-frame camera eye offset from the selected robot",
    )
    parser.add_argument("--batch_id")
    parser.add_argument("--effective_config_reference_json")
    parser.add_argument("--scenario_evidence_reference_json")
    parser.add_argument("--export_receipt_reference_json", help="LW export receipt path and SHA-256 as JSON")
    parser.add_argument("--telemetry_path", required=True)
    parser.add_argument("--telemetry_env_index", type=int, default=0)
    parser.add_argument("--telemetry_stride", type=int, default=1)
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--require_idle_gpu", action="store_true")
    cli_args.add_lw_native_args(parser)
    cli_args.check_lw_selectors(parser, argv)
    return parser.parse_known_args(argv)


def _assert_gpu_idle(device: str) -> None:
    if not device.startswith("cuda:"):
        return
    gpu_index = device.split(":", 1)[1]
    check = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            gpu_index,
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if check.returncode != 0:
        raise RuntimeError(
            f"cannot verify that GPU {gpu_index} is idle: {check.stderr.strip()}"
        )
    active_pids = [
        line.strip()
        for line in check.stdout.splitlines()
        if line.strip() and line.strip().isdigit()
    ]
    if active_pids:
        raise RuntimeError(
            f"GPU {gpu_index} is not idle; active compute PID(s): "
            f"{', '.join(active_pids)}"
        )


def _preflight(args: argparse.Namespace, overrides: list[str]) -> evidence.EvaluationPlan:
    # Reject unknown task variants without importing the simulator or opening evidence files.
    lw_classes(args.task)
    native.check_request(args, overrides)
    require_lw_runtime()
    if args.executor_run_id is not None and args.executor_run_id != args.run_id:
        raise ValueError("--executor_run_id must exactly match the approved --run_id")
    if args.allow_training_overlap and (args.num_envs > 4 or args.duration_steps > 2000):
        raise ValueError("training-overlap evaluation permits at most 4 environments and 2000 steps")
    if not 0 <= args.telemetry_env_index < args.num_envs:
        raise ValueError("--telemetry_env_index must select an existing environment")

    def optional_json(value):
        return json.loads(value) if value is not None else None

    scenario_contract = evidence.build_scenario_contract(
        scenario_id=args.scenario_id,
        scenario_overrides_json=args.scenario_overrides_json,
        command_schedule_json=args.command_schedule_json,
        duration_steps=args.duration_steps,
        num_envs=args.num_envs,
        seed=args.seed,
    )
    if cli_args.is_lw_motion(args.task):
        telemetry.check_motion_scenario(scenario_contract)
    return evidence.preflight_evaluation(
        repo_root=REPO_ROOT,
        task=args.task,
        run_id=args.run_id,
        evaluation_id=args.evaluation_id,
        result_path=Path(args.result_path),
        telemetry_path=Path(args.telemetry_path),
        video_path=Path(args.video_path) if args.video_path else None,
        checkpoint_path=Path(args.checkpoint),
        checkpoint_sha256=args.checkpoint_sha256,
        artifact_kind=args.artifact_kind,
        artifact_path=Path(args.artifact_path),
        artifact_sha256=args.artifact_sha256,
        run_identity_path=Path(args.run_identity_path),
        run_identity_file_sha256=args.run_identity_file_sha256,
        scenario_contract=scenario_contract,
        batch_id=args.batch_id,
        effective_config=optional_json(args.effective_config_reference_json),
        scenario_evidence=optional_json(args.scenario_evidence_reference_json),
        export_receipt=optional_json(args.export_receipt_reference_json),
    )


def main(argv: list[str]) -> int:
    # Preserve the command exactly as supplied, before any launcher can rewrite sys.argv.
    original_argv = (sys.argv[0], *argv)
    args, overrides = _parse_arguments(argv)
    with ExitStack() as resources:
        try:
            plan = _preflight(args, overrides)
            if args.require_idle_gpu:
                _assert_gpu_idle(args.device)
            # Gym registration imports the physics libraries. Keep it after the idle check,
            # but before claiming a single-use batch attempt or opening a simulator.
            cli_args.validate_lw_task(args.task, args.agent)
            publisher = resources.enter_context(evidence.EvaluationPublisher(plan))
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2
        native.evaluate_native(args, overrides, plan, publisher, original_argv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
