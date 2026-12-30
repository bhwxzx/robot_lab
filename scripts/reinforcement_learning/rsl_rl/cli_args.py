# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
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


def check_lw_selectors(parser: argparse.ArgumentParser, argv: list[str], *extra_keys: str) -> None:
    """Reject ambiguous selectors before upstream parsers expand prefixes or keep the last value."""
    options = [arg.partition("=")[0] for arg in argv if arg.startswith("--") and arg != "--"]
    for key in ("--task", "--agent", *extra_keys):
        if any(key.startswith(option) and option != key for option in options):
            parser.error(f"Use the full option name {key}")
        if options.count(key) > 1:
            parser.error(f"Specify {key} only once")


def validate_lw_task(task: str, agent: str, *, allow_play: bool = False) -> None:
    """Check the exact Gym ID and its RSL-RL entry without constructing a configuration."""
    import gymnasium as gym
    import robot_lab.tasks  # noqa: F401

    spec = gym.registry.get(task)
    if (spec is None or not (is_lw_velocity(task) or is_lw_motion(task))
            or (not allow_play and "-Play-" in task)
            or not str(spec.kwargs.get("env_cfg_entry_point", "")).startswith("robot_lab.tasks.")):
        raise ValueError(f"Expected a registered LW {'playback' if allow_play else 'training'} task, got {task}")
    if agent not in ("rsl_rl_cfg_entry_point", "rsl_rl_velocity_cfg_entry_point") or agent not in spec.kwargs:
        raise ValueError(f"Unregistered RSL-RL agent {agent} for {task}")


def add_lw_native_args(parser: argparse.ArgumentParser) -> None:
    """Expose native options even when --help is used without a task."""
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--physics", choices=("ovphysx", "newton_mjwarp"))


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


def resolve_train_agent(argv: list[str]) -> tuple[argparse.Namespace, RslRlBaseRunnerCfg]:
    """Resolve native training flags and Hydra overrides without launching simulation."""
    from isaaclab_rl.entrypoints.backends import train_rsl_rl
    from isaaclab_tasks.utils import resolve_task_config

    import robot_lab.tasks  # noqa: F401

    # External task registration, if requested, belongs to the actual launcher only.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--external_callback")
    _, probe = parser.parse_known_args(argv)
    original = sys.argv
    try:
        args = train_rsl_rl._parse_args(probe)
        _, agent = resolve_task_config(args.task, args.agent)
        return args, agent
    finally:
        sys.argv = original


def _check_resume(path: Path, args: argparse.Namespace, agent: RslRlBaseRunnerCfg) -> None:
    """Reject legacy runs and incompatible local policy checkpoints before starting the backend."""
    import torch
    import yaml
    from robot_lab.rl.rsl_rl_runtime import check_rsl_rl_installation

    if __package__:
        from .evaluation.policy import check_policy_architecture, check_velocity_agent
    else:
        from evaluation.policy import check_policy_architecture, check_velocity_agent

    check_rsl_rl_installation()
    manifest = path.parent / "run.json"
    if manifest.exists() or manifest.is_symlink():
        run = json.loads(manifest.read_text(encoding="utf-8"))
        if (not isinstance(run, dict) or run.get("version") != 1 or run.get("library") != "rsl_rl"
                or run.get("task") != args.task or not isinstance(run.get("metadata"), dict)
                or run["metadata"].get("agent") != args.agent):
            raise ValueError(f"Checkpoint run does not match {args.task} / {args.agent}: {manifest}")
    snapshot = path.parent / "params/agent.yaml"
    if snapshot.exists() or snapshot.is_symlink():
        try:
            check_velocity_agent(yaml.compose(snapshot.read_text(encoding="utf-8")), agent)
        except (OSError, ValueError, yaml.YAMLError) as error:
            raise ValueError(f"Incompatible checkpoint {snapshot}: {error}") from error

    # The runner loads the tensors on its own device. Only inspect the saved structure here.
    try:
        data = torch.load(path, map_location="meta", weights_only=True)
    except (EOFError, OSError, RuntimeError, pickle.UnpicklingError) as error:
        raise ValueError(f"Cannot read RSL-RL checkpoint {path}: {error}") from error
    if (not isinstance(data, dict) or "model_state_dict" in data or "student_state_dict" in data
            or any(not isinstance(data.get(key), dict) or not data[key]
                   for key in ("actor_state_dict", "critic_state_dict"))):
        raise ValueError(f"Expected an RSL-RL 6.x actor/critic checkpoint: {path}")
    if type(data.get("iter")) is not int or data["iter"] < 0 or "infos" not in data:
        raise ValueError(f"Invalid RSL-RL checkpoint metadata: {path}")
    check_policy_architecture(data, args.task, agent, "actor")
    optimizers = ["optimizer_state_dict"]
    if "Dwaq" in agent.algorithm.class_name:
        optimizers.append("vae_optimizer_state_dict")
    if "Roa" in agent.algorithm.class_name:
        optimizers.append("hist_encoder_optimizer_state_dict")
    if hasattr(agent, "amp_history_length"):
        if "amp_data" not in data or "amp_discriminator_state_dict" not in data:
            raise ValueError(f"Incomplete AMP checkpoint: {path}")
        optimizers.append("amp_optimizer_state_dict")
    if args.resume_optimizer_state:
        for key in optimizers:
            if not isinstance(data.get(key), dict):
                raise ValueError(f"Checkpoint is missing the requested optimizer state {key}: {path}")


def _resume_argv(argv: list[str], args: argparse.Namespace, agent: RslRlBaseRunnerCfg) -> list[str]:
    """Use the native selector once, then pass the exact checked file to the training backend."""
    from isaaclab.utils.assets import _is_remote_path
    from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl
    from isaaclab_rl.entrypoints.common import CHECKPOINT_SELECTORS

    overrides = {arg.partition("=")[0] for arg in argv if arg.startswith("agent.")}
    if args.checkpoint is None:
        if "agent.load_run" in overrides and "agent.resume" not in overrides:
            agent.resume = True
            argv = [*argv, "agent.resume=true"]
        if not agent.resume:
            return argv
        if not overrides.intersection(("agent.load_run", "agent.load_checkpoint")):
            args.checkpoint = "latest"
    elif args.checkpoint not in CHECKPOINT_SELECTORS:
        if _is_remote_path(args.checkpoint):
            # W&B and other remote references belong to the native resolver.
            return argv
        if not args.checkpoint or not Path(args.checkpoint).exists():
            raise FileNotFoundError(f"Local checkpoint does not exist: {args.checkpoint!r}")

    experiment = args.experiment_name if args.experiment_name is not None else agent.experiment_name
    root = Path("logs/rsl_rl", experiment).resolve()
    path = Path(cli_args_rsl_rl.resolve_rsl_rl_training_checkpoint(args, agent, str(root))).resolve()
    _check_resume(path, args, agent)
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--checkpoint")
    _, remaining = parser.parse_known_args(argv)
    return [*remaining, f"--checkpoint={path}"]


def _configure_amp(argv: list[str], args: argparse.Namespace, agent: RslRlBaseRunnerCfg) -> list[str]:
    from robot_lab.rl.amp_rsi_data import rsi_settings

    # The native launcher re-resolves the task. Carry the final settings into that environment
    # as a Python literal (Isaac Lab's preset parser uses literal_eval for env.* options).
    if any(arg.startswith(("env.amp_rsi=", "env.amp_rsi.")) for arg in argv):
        raise ValueError("Use agent.amp_rsi_* overrides to configure reference resets")
    settings = rsi_settings(agent.to_dict())
    if settings is not None:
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


def amp_train_argv(task: str, argv: list[str]) -> list[str]:
    """Resolve the AMP experiment before applying the shared LW policy resume checks."""
    name = task.split(":")[-1]
    if (not is_lw_velocity(name) or name.endswith(("-teacher-v0", "-student-v0"))
            or any(option in argv for option in ("-h", "--help"))):
        return argv
    args, agent = resolve_train_agent(argv)
    if hasattr(agent, "amp_history_length"):
        argv = _configure_amp(argv, args, agent)
    return _resume_argv(argv, args, agent)
