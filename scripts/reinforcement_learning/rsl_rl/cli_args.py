# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import argparse
import json
import random
import sys
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg


def is_lw_velocity(task: str) -> bool:
    return task.startswith("RobotLab-Isaac-Velocity-") and "-LW-" in task


def is_lw_motion(task: str) -> bool:
    return task in {
        "RobotLab-Isaac-BeyondMimic-Flat-LW-leg-v0",
        "RobotLab-Isaac-BeyondMimic-Flat-LW-wheel-v0",
    }


def lw_evaluation_args(parser, argv, *, include_motion=False):
    """Register native options for velocity clients and opt-in motion evaluation."""
    probe = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    probe.add_argument("--task", default="")
    task = probe.parse_known_args(argv)[0].task
    if include_motion and task.startswith("RobotLab-Isaac-BeyondMimic-Flat-LW-") and not is_lw_motion(task):
        parser.error("expected an exact registered LW BeyondMimic training ID")
    if not (is_lw_velocity(task) or (include_motion and is_lw_motion(task))):
        return False
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--physics", choices=("ovphysx", "newton_mjwarp"))
    return True


def check_lw_replay_args(args):
    """Disallow training options consumed by the shared legacy parser."""
    if any(getattr(args, key, None) for key in ("resume", "load_run", "logger", "log_project_name",
                                               "experiment_name", "run_name")):
        raise ValueError("LW inference requires the selected checkpoint and saved run configuration")


def native_argv(argv: list[str]) -> list[str]:
    """Translate flags used by the project launch scripts to Isaac Lab 3.1 options."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--load_run")
    parser.add_argument("--use_pretrained_checkpoint", action="store_true")
    args, remaining = parser.parse_known_args(argv)
    if args.headless:
        if any(arg.split("=", 1)[0] in ("--viz", "--visualizer") for arg in remaining):
            parser.error("Choose either --headless or an explicit --viz")
        remaining.append("--viz=none")
    if args.resume:
        remaining.append("agent.resume=true")
    if args.load_run:
        remaining.append(f"agent.load_run={json.dumps(args.load_run)}")
    if args.use_pretrained_checkpoint:
        remaining.append("--checkpoint=pretrained")
    return remaining


def amp_train_argv(task: str, argv: list[str]) -> list[str]:
    """Resolve the LW AMP experiment before the backend looks up a resume directory."""
    if task.split(":")[-1] not in {
        "RobotLab-Isaac-Velocity-Flat-LW-leg-Amp-v0",
        "RobotLab-Isaac-Velocity-Rough-LW-leg-Amp-v0",
        "RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0",
        "RobotLab-Isaac-Velocity-Flat-LW-leg-Amp-Dwaq-v0",
        "RobotLab-Isaac-Velocity-Rough-LW-leg-Amp-Dwaq-v0",
        "RobotLab-Isaac-Velocity-Flat-LW-leg-Amp-Roa-v0",
        "RobotLab-Isaac-Velocity-Rough-LW-leg-Amp-Roa-v0",
    } or any(option in argv for option in ("-h", "--help")):
        return argv

    from isaaclab_rl.entrypoints.backends import train_rsl_rl
    from isaaclab_tasks.utils import resolve_task_config

    import robot_lab.tasks  # noqa: F401

    # Read the same preset and Hydra arguments as Isaac Lab, without launching simulation.
    # External task registration, if requested, belongs to the actual launcher only.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--external_callback")
    _, probe = parser.parse_known_args(argv)
    original = sys.argv
    try:
        args = train_rsl_rl._parse_args(probe)
        _, agent = resolve_task_config(args.task, args.agent)
    finally:
        sys.argv = original
    from robot_lab.rl.amp_rsi_data import rsi_settings

    # The native launcher re-resolves the task. Carry the final settings into that environment
    # as a Python literal (Isaac Lab's preset parser uses literal_eval for env.* options).
    if any(arg.startswith(("env.amp_rsi=", "env.amp_rsi.")) for arg in argv):
        raise ValueError("Use agent.amp_rsi_* overrides to configure reference resets")
    settings = rsi_settings(agent.to_dict())
    if settings is not None:
        from pathlib import Path

        if not (Path(settings["package"]) / "manifest.json").is_file():
            raise FileNotFoundError(
                f"Missing AMP RSI package at {settings['package']}. Set agent.amp_rsi_path or agent.amp_rsi_probability=0."
            )
        argv = [*argv, f"env.amp_rsi={settings!r}"]
    if not hasattr(agent, "resolve_amp_policy"):
        return argv
    previous = agent.experiment_name
    if hasattr(agent.actor, "use_velocity_estimation"):
        # The native launcher resolves the preset again when it saves the effective configuration.
        if agent.actor.use_velocity_estimation != agent.use_velocity_estimation:
            value = str(agent.use_velocity_estimation).lower()
            argv = [*argv, f"agent.actor.use_velocity_estimation={value}"]
    agent.resolve_amp_policy()
    if args.experiment_name is None and agent.experiment_name != previous:
        return [*argv, f"--experiment_name={agent.experiment_name}"]
    return argv


def add_rsl_rl_args(parser: argparse.ArgumentParser):
    """Add RSL-RL arguments to the parser.

    Args:
        parser: The parser to add the arguments to.
    """
    # create a new argument group
    arg_group = parser.add_argument_group("rsl_rl", description="Arguments for RSL-RL agent.")
    # -- experiment arguments
    arg_group.add_argument(
        "--experiment_name", type=str, default=None, help="Name of the experiment folder where logs will be stored."
    )
    arg_group.add_argument("--run_name", type=str, default=None, help="Run name suffix to the log directory.")
    # -- load arguments
    arg_group.add_argument("--resume", action="store_true", default=False, help="Whether to resume from a checkpoint.")
    arg_group.add_argument("--load_run", type=str, default=None, help="Name of the run folder to resume from.")
    arg_group.add_argument("--checkpoint", type=str, default=None, help="Checkpoint file to resume from.")
    # -- logger arguments
    arg_group.add_argument(
        "--logger", type=str, default=None, choices={"wandb", "tensorboard", "neptune"}, help="Logger module to use."
    )
    arg_group.add_argument(
        "--log_project_name", type=str, default=None, help="Name of the logging project when using wandb or neptune."
    )


def parse_rsl_rl_cfg(task_name: str, args_cli: argparse.Namespace) -> RslRlBaseRunnerCfg:
    """Parse configuration for RSL-RL agent based on inputs.

    Args:
        task_name: The name of the environment.
        args_cli: The command line arguments.

    Returns:
        The parsed configuration for RSL-RL agent based on inputs.
    """
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    # load the default configuration
    rslrl_cfg: RslRlBaseRunnerCfg = load_cfg_from_registry(task_name, "rsl_rl_cfg_entry_point")
    rslrl_cfg = update_rsl_rl_cfg(rslrl_cfg, args_cli)
    return rslrl_cfg


def update_rsl_rl_cfg(agent_cfg: RslRlBaseRunnerCfg, args_cli: argparse.Namespace):
    """Update configuration for RSL-RL agent based on inputs.

    Args:
        agent_cfg: The configuration for RSL-RL agent.
        args_cli: The command line arguments.

    Returns:
        The updated configuration for RSL-RL agent based on inputs.
    """
    # Hydra writes overrides after the config object's __post_init__ has run.
    if hasattr(agent_cfg, "resolve_amp_policy"):
        agent_cfg.resolve_amp_policy()
    # override the default configuration with CLI arguments
    if hasattr(args_cli, "seed") and args_cli.seed is not None:
        # randomly sample a seed if seed = -1
        if args_cli.seed == -1:
            args_cli.seed = random.randint(0, 10000)
        agent_cfg.seed = args_cli.seed
    if args_cli.resume is not None:
        agent_cfg.resume = args_cli.resume
    if args_cli.load_run is not None:
        agent_cfg.load_run = args_cli.load_run
    if args_cli.checkpoint is not None:
        agent_cfg.load_checkpoint = args_cli.checkpoint
    if args_cli.run_name is not None:
        agent_cfg.run_name = args_cli.run_name
    if args_cli.logger is not None:
        agent_cfg.logger = args_cli.logger
    # set the project name for wandb and neptune
    if agent_cfg.logger in {"wandb", "neptune"} and args_cli.log_project_name:
        agent_cfg.wandb_project = args_cli.log_project_name
        agent_cfg.neptune_project = args_cli.log_project_name

    return agent_cfg
