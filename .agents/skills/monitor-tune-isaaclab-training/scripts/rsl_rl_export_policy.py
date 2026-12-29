#!/usr/bin/env python3
"""Export an approved LW checkpoint to JIT and ONNX and verify open-loop parity."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "scripts/reinforcement_learning/rsl_rl"))

import cli_args  # noqa: E402
from algorithm_profiles import lw_classes, require_lw_runtime  # noqa: E402
from capture_effective_training_config import lw_replay_options  # noqa: E402
from evidence_provenance import read_reference  # noqa: E402
from onnx_export_contract import available_onnx_export_profiles  # noqa: E402
from policy_export_evidence import ExportPublisher, preflight_export  # noqa: E402


def _parse_arguments(argv: list[str]):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--task", required=True)
    parser.add_argument("--agent", help="Recorded RSL-RL agent entry (inferred from the selection if omitted)")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--run_id", required=True)
    parser.add_argument("--checkpoint_id", required=True)
    parser.add_argument("--checkpoint_sha256", required=True)
    parser.add_argument("--export_run_id", required=True)
    parser.add_argument("--selection_receipt_path", required=True)
    parser.add_argument("--selection_receipt_sha256", required=True)
    parser.add_argument("--jit_path", required=True)
    parser.add_argument("--onnx_path", required=True)
    parser.add_argument("--result_path", required=True)
    parser.add_argument("--max_abs_action_error", type=float, required=True)
    parser.add_argument("--minimum_parity_samples", type=int, required=True)
    parser.add_argument("--history_contract", required=True)
    parser.add_argument("--normalization_contract", required=True)
    parser.add_argument("--reset_contract", required=True)
    parser.add_argument(
        "--onnx_export_profile",
        required=True,
        choices=available_onnx_export_profiles(),
    )
    parser.add_argument("--parity_steps", type=int, required=True)
    parser.add_argument("--reset_step", type=int, required=True)
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--require_idle_gpu", action="store_true")
    cli_args.add_lw_native_args(parser)
    cli_args.check_lw_selectors(parser, argv)
    args, overrides = parser.parse_known_args(argv)
    if not re.fullmatch(r"cpu|cuda(?::[0-9]+)?", args.device):
        parser.error("expected cpu, cuda or cuda:<index>")
    if any(not item.startswith(("agent.", "env.", "physics=")) or "=" not in item for item in overrides):
        parser.error("only recorded LW configuration overrides are supported")
    return args, overrides


def _assert_gpu_idle(device: str) -> None:
    if device == "cpu":
        return
    gpu_index = device.split(":", 1)[1] if ":" in device else "0"
    result = subprocess.run(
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
    if result.returncode != 0:
        raise RuntimeError(f"cannot verify that GPU {gpu_index} is idle: {result.stderr.strip()}")
    active = [
        line.strip() for line in result.stdout.splitlines()
        if line.strip().isdigit()
    ]
    if active:
        raise RuntimeError(
            "policy export GPU is not idle; active PID(s): "
            + ", ".join(active)
        )


def _preflight(args: argparse.Namespace, overrides: list[str]):
    lw_classes(args.task)
    require_lw_runtime()
    if args.require_idle_gpu:
        _assert_gpu_idle(args.device)
    plan = preflight_export(
        task=args.task,
        run_id=args.run_id,
        checkpoint_id=args.checkpoint_id,
        checkpoint_path=Path(args.checkpoint),
        checkpoint_sha256=args.checkpoint_sha256,
        export_id=args.export_run_id,
        selection_receipt_path=Path(args.selection_receipt_path),
        selection_receipt_sha256=args.selection_receipt_sha256,
        jit_path=Path(args.jit_path),
        onnx_path=Path(args.onnx_path),
        receipt_path=Path(args.result_path),
        history_contract=args.history_contract,
        normalization_contract=args.normalization_contract,
        reset_contract=args.reset_contract,
        onnx_export_profile=args.onnx_export_profile,
        parity_steps=args.parity_steps,
        reset_step=args.reset_step,
        minimum_parity_samples=args.minimum_parity_samples,
        max_abs_action_error=args.max_abs_action_error,
        num_envs=args.num_envs,
        seed=args.seed,
    )
    if plan.repo_root != REPO_ROOT:
        raise ValueError("LW export requires the recorded repository")

    # Check the selected entry before claiming an attempt. CommandAMP has two
    # registered architectures, so an omitted --agent must use the saved one.
    selection = plan.selection_receipt
    config = read_reference({key: selection["effective_config"][key] for key in ("path", "sha256")})
    entry, physics, tokens = lw_replay_options(selection["run_identity"]["document"], config)
    if (args.agent not in (None, entry) or args.physics not in (None, physics)
            or (overrides and overrides != tokens)):
        raise ValueError("export settings must reproduce the selected training configuration")
    cli_args.validate_lw_task(plan.task, entry)
    return plan


def main(argv: list[str]) -> int:
    args, overrides = _parse_arguments(argv)
    try:
        plan = _preflight(args, overrides)
        import warp as wp

        wp.config.enable_backward = False
        from evaluation.export import export_selected

        with ExportPublisher(plan) as publisher:
            export_selected(args, overrides, plan, publisher)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(f"[INFO] Export receipt: {plan.paths['receipt']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
