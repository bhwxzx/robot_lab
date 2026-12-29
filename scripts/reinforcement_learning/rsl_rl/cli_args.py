# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import argparse
import json
import sys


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
