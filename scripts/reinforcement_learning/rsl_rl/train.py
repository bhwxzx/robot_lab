# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train a registered LW task through the native Isaac Lab 3.1 RSL-RL backend."""

import argparse
import json
import signal
import sys
from pathlib import Path

import warp as wp

wp.config.enable_backward = False

from isaaclab_rl.entrypoints import run_train_cli  # noqa: E402
from robot_lab.rl.rsl_rl_runtime import check_rsl_rl_installation  # noqa: E402

if __package__:
    from . import cli_args, tensorboard_utils
else:
    import cli_args
    import tensorboard_utils


def _check_lw_models(task: str, data: dict, required: tuple[str, ...]) -> None:
    """Check every tensor against the official model schema without allocating model weights."""
    import torch
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

    if "-LW-leg-" in task:
        from robot_lab.tasks.manager_based.locomotion.velocity.config.LW.LW_Leg.agents import rsl_rl_distil_cfg as cfg
    else:
        from robot_lab.tasks.manager_based.locomotion.velocity.config.LW.LW_Wheel.agents import rsl_rl_distil_cfg as cfg

    agent = cfg.LWRoughPPORunnerCfg() if "actor" in required else cfg.LWRoughDistillationRunnerCfg()
    for name in required:
        state = data.get(f"{name}_state_dict")
        if not state:
            raise ValueError(f"Missing LW {name} weights. Check --resume and --checkpoint.")
        inputs = cfg.STUDENT_OBS_DIM if name == "student" else cfg.TEACHER_OBS_DIM
        outputs = 1 if name == "critic" else cfg.ACTION_DIM
        model_cfg = getattr(agent, name).to_dict()
        model_cfg.pop("class_name")
        with torch.device("meta"):
            obs = TensorDict({"x": torch.empty(1, inputs)}, batch_size=[1])
            model = MLPModel(obs, {name: ["x"]}, name, outputs, **model_cfg)
        try:
            model.load_state_dict(state, strict=True, assign=True)
        except RuntimeError as error:
            raise ValueError(f"Incompatible {name} weights for {task}: {error}") from error
        if any(not torch.isfinite(t).all() for t in state.values()):
            raise ValueError(f"Nonfinite weights in {name}")


def check_lw_checkpoint(
    path: Path, task: str, *, resume: bool, resume_optimizer_state: bool = True, expected_iteration: int | None = None
) -> int:
    """Check a local LW checkpoint before launching the next simulator process."""
    check_rsl_rl_installation()
    import torch

    student = task.endswith("-student-v0")
    source = task if resume else task.removesuffix("-student-v0") + "-teacher-v0"
    manifest = path.parent / "run.json"
    if manifest.is_file() and json.loads(manifest.read_text())["task"] != source:
        raise ValueError(f"Expected a checkpoint from {source}, got {path}")
    data = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or "model_state_dict" in data:
        raise ValueError("Expected an RSL-RL 6.x checkpoint. Convert legacy weights separately.")
    if student and resume:
        required = ("teacher", "student")
    elif resume:
        required = ("actor", "critic")
    else:
        required = ("actor",)
    if ("actor_state_dict" in data) == ("student_state_dict" in data):
        raise ValueError("Expected an unambiguous PPO or distillation checkpoint.")
    if resume and resume_optimizer_state and "optimizer_state_dict" not in data:
        raise ValueError("Checkpoint is missing the requested optimizer state.")
    _check_lw_models(task, data, required)
    iteration = data.get("iter")
    if not isinstance(iteration, int) or iteration < 0 or "infos" not in data:
        raise ValueError(f"Invalid RSL-RL checkpoint metadata in {path}")
    if expected_iteration is not None and iteration != expected_iteration:
        raise ValueError(f"Expected iteration {expected_iteration} in {path}, got {iteration}")
    return iteration


def completed_teacher_checkpoint(directory: Path, task: str, start_iteration: int) -> Path:
    """Use the exact run and effective iteration budget, even after a PPO resume."""
    check_rsl_rl_installation()
    import yaml

    manifest = json.loads((directory / "run.json").read_text())
    if manifest["task"] != task or manifest["library"] != "rsl_rl":
        raise ValueError(f"Unexpected Teacher run in {directory}")
    cfg = yaml.load((directory / "params" / "agent.yaml").read_text(), Loader=yaml.BaseLoader)
    iterations = int(cfg["max_iterations"])
    if iterations <= 0:
        raise ValueError("Teacher training requires a positive iteration budget.")
    final_iteration = start_iteration + iterations - 1
    checkpoint = directory / f"model_{final_iteration}.pt"
    check_lw_checkpoint(checkpoint, task, resume=True, expected_iteration=final_iteration)
    return checkpoint


def check_wandb() -> None:
    """Check the SDK used by the installed writer without logging in or starting a run."""
    from rsl_rl.utils import wandb_log_writer

    # A local wandb/ log directory may import as an empty namespace package.
    if not callable(getattr(wandb_log_writer.wandb, "init", None)):
        raise ModuleNotFoundError("W&B SDK unavailable for --logger wandb. Use --logger tensorboard.")


def main(argv: list[str]) -> int:
    help_requested = "--help" in argv or "-h" in argv
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    cli_args.check_lw_selectors(parser, argv, "--rl_library")
    parser.add_argument("--task", required=not help_requested)
    parser.add_argument("--agent", default="rsl_rl_cfg_entry_point")
    parser.add_argument("--rl_library", choices=("rsl_rl",), default="rsl_rl")
    tensorboard_utils.add_dashboard_args(parser)
    options, argv = parser.parse_known_args(argv)
    enabled = not help_requested and tensorboard_utils.dashboard_enabled(parser, options)
    try:
        check_rsl_rl_installation()
        if options.task is not None:
            cli_args.validate_lw_task(options.task, options.agent)
    except ValueError as error:
        parser.error(str(error))

    # Dispatch the same selectors used for preflight, AMP configuration and the dashboard.
    backend = ["--rl_library", options.rl_library]
    if help_requested:
        print("LW training accepts --headless, --resume, --load_run RUN, "
              "--tensorboard, --open-tensorboard and --tb-port PORT.")
        task_args = [f"--task={options.task}"] if options.task else []
        return run_train_cli([*backend, "--help", *task_args])
    argv = cli_args.native_argv([f"--task={options.task}", f"--agent={options.agent}", *argv])
    # Inspect native flags without consuming them or reordering Hydra overrides.
    probe = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    probe.add_argument("--checkpoint")
    probe.add_argument("--logger")
    native, remaining = probe.parse_known_args(argv)
    logger = native.logger
    if logger is None:
        for arg in remaining:
            if arg.startswith("agent.logger="):
                logger = arg.split("=", 1)[1].strip("\"'")
    if logger == "wandb":
        check_wandb()
    lw = options.task.startswith("RobotLab-Isaac-Velocity-Rough-LW-")
    if lw and options.task.endswith("-student-v0") and native.checkpoint:
        checkpoint = Path(native.checkpoint)
        if checkpoint.is_file():
            args, agent = cli_args.resolve_train_agent(argv)
            check_lw_checkpoint(
                checkpoint, options.task, resume=agent.resume, resume_optimizer_state=args.resume_optimizer_state
            )
            if not agent.resume and not args.resume_optimizer_state:
                # Only the default RSL-RL load path recognizes a PPO actor as a Teacher.
                # It already leaves the new Student's optimizer and iteration untouched.
                argv = [arg for arg in argv if arg != "--no-resume_optimizer_state"]
    # The native training backend suppresses KeyboardInterrupt inside learn(). Report interruption
    # even if the final model already exists, so a shell pipeline cannot start the next stage.
    interrupted = False

    def on_interrupt(signum, frame):
        nonlocal interrupted
        interrupted = True
        raise KeyboardInterrupt

    previous = None
    if lw and options.task.endswith(("-teacher-v0", "-student-v0")):
        previous = signal.signal(signal.SIGINT, on_interrupt)
    try:
        launch_args = cli_args.amp_train_argv(options.task, argv)
        with tensorboard_utils.training_dashboard(enabled, options, launch_args):
            result = run_train_cli([*backend, *launch_args])
        return 130 if interrupted else result
    except KeyError as error:
        if error.args == ("actor_state_dict",):
            raise ValueError("Expected an RSL-RL 6.x checkpoint. Convert legacy weights separately.") from error
        if error.args in (("student_state_dict",), ("teacher_state_dict",)):
            raise ValueError("Check the distillation checkpoint type and --resume selection.") from error
        raise
    finally:
        if previous is not None:
            signal.signal(signal.SIGINT, previous)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
