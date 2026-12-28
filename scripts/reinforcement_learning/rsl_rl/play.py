# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play RSL-RL 6.x policies. Export is opt-in and always targets a new directory."""

import argparse
import sys
from contextlib import ExitStack
from copy import copy
from datetime import datetime
from pathlib import Path

import warp as wp

wp.config.enable_backward = False

import gymnasium as gym
import torch
from isaaclab.app import launch_simulation
from isaaclab.cli import load_external_tasks
from isaaclab.utils.seed import configure_seed
from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl, play_rsl_rl
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import (
    configure_rsl_rl_env_cfg,
    create_rsl_rl_runner,
    wrap_rsl_rl_env,
)
from isaaclab_rl.entrypoints.common import (
    apply_env_overrides,
    apply_video_recording,
    close_env,
    create_isaaclab_env,
    pre_launch_video_config,
)
from isaaclab_rl.rsl_rl import RslRlDistillationRunnerCfg
from isaaclab_tasks.utils import resolve_task_config
from torch import nn

if __package__:
    from . import cli_args, lw_playback
else:
    import cli_args
    import lw_playback


# Retain the existing standalone ROA wrapper for its geometry and velocity tests.
class ROADeploymentWrapper(nn.Module):
    """将 ROA 模型包装为单 Tensor 输入格式以供部署。"""

    def __init__(self, policy_nn, num_obs):
        super().__init__()
        self.history_encoder = policy_nn.history_encoder
        self.actor = policy_nn.actor
        self.actor_obs_normalizer = policy_nn.actor_obs_normalizer
        self.num_obs = num_obs
        self.use_velocity_estimation = getattr(policy_nn, "use_velocity_estimation", True)

    def forward(self, obs_history_flat: torch.Tensor):
        # 1. 提取当前帧 (无噪声本体观测)
        current_obs = obs_history_flat[:, -self.num_obs:]
        # ROA 逻辑：actor_obs_normalizer 仅对当前帧观测进行归一化
        if self.actor_obs_normalizer is not None:
            current_obs = self.actor_obs_normalizer(current_obs)

        # 2. 从未归一化的历史中提取隐特征和速度特征
        hist_latent, code_vel = self.history_encoder(obs_history_flat)

        # 3. 拼接输入给 actor，顺序需与训练时保持一致 (current_obs, vel, latent)
        if self.use_velocity_estimation:
            actor_input = torch.cat((current_obs, code_vel, hist_latent), dim=-1)
        else:
            actor_input = torch.cat((current_obs, hist_latent), dim=-1)

        return self.actor(actor_input)


def play_task(task: str, train_env_cfg: bool) -> str:
    """Select LW's explicit Play subclass, which also switches off actuator delay."""
    if not task.startswith("RobotLab-Isaac-Velocity-") or "-LW-" not in task:
        return task
    base = task.removesuffix("-v0").removesuffix("-Play")
    candidate = base + ("-v0" if train_env_cfg else "-Play-v0")
    return candidate if candidate in gym.registry else task


def keyboard_commands(cfg, keys: set[str]):
    """Configure a single environment with commands from the active viewer window."""
    cfg.scene.num_envs = 1
    cfg.terminations.time_out = None
    cfg.commands.base_velocity.debug_vis = False
    cfg.viewer.origin_type = "asset_root"
    cfg.viewer.asset_name = "robot"
    cfg.viewer.env_index = 0
    ranges = cfg.commands.base_velocity.ranges

    def commands(env):
        return torch.tensor([[
            (("KeyW" in keys) - ("KeyS" in keys)) * ranges.lin_vel_x[1],
            (("KeyA" in keys) - ("KeyD" in keys)) * ranges.lin_vel_y[1],
            (("KeyQ" in keys) - ("KeyE" in keys)) * ranges.ang_vel_z[1],
        ]], dtype=torch.float, device=env.device)

    cfg.observations.policy.velocity_commands.func = commands
    cfg.observations.policy.velocity_commands.params = {}


def export_policy(runner, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=False)
    runner.export_policy_to_jit(path=str(directory), filename="policy.pt")
    runner.export_policy_to_onnx(path=str(directory), filename="policy.onnx")
    print(f"Exported {directory / 'policy.pt'}")
    print(f"Exported {directory / 'policy.onnx'}")


def _parse_arguments(argv: list[str]):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--export_dir", nargs="?", const=True, metavar="DIR",
                        help="Export JIT and ONNX to a new directory (default: <checkpoint directory>/exported)")
    parser.add_argument("--keyboard", action="store_true", help="W/S, A/D and Q/E in the viewer")
    parser.add_argument("--max_steps", type=int, help="Stop playback after this many control steps")
    parser.add_argument("--motion-mode", choices=("nominal_start", "randomized_start", "randomized_phase"),
                        help="LW BeyondMimic reset and randomization mode (default: nominal_start)")
    parser.add_argument("--show-reference", action="store_true", help="Show native motion reference frame markers")
    if "--help" in argv or "-h" in argv:
        parser.print_help()
        print("LW defaults: --physics ovphysx --viz newton. Aliases: --headless, --load_run RUN,"
              " --use_pretrained_checkpoint")
    argv = list(argv)
    if sum(token.split("=", 1)[0] == "--export_dir" for token in argv) > 1:
        parser.error("Specify --export_dir only once")
    # Keep a following Hydra override (e.g. physics=ovphysx) out of the optional path argument.
    if "--export_dir" in argv:
        i = argv.index("--export_dir")
        if i + 1 < len(argv) and "=" in argv[i + 1] and not argv[i + 1].startswith(("-", "/", ".")):
            argv.append(argv.pop(i))
    options, remaining = parser.parse_known_args(argv)
    if options.export_dir == "":
        parser.error("Use --export_dir without a value or specify a non-empty path")
    if options.max_steps is not None and options.max_steps < 1:
        parser.error("--max_steps must be positive")
    for flag in remaining:
        key = flag.split("=", 1)[0]
        if key in ("--resume", "--run_name", "--logger", "--log_project_name", "--max_iterations", "--distributed"):
            parser.error(f"{key} is for training. Use --load_run or --checkpoint for playback")
    args = play_rsl_rl._parse_args(cli_args.native_argv(remaining))
    if not args.task:
        parser.error("--task is required")
    if sum(flag.split("=", 1)[0] == "--task" for flag in remaining) > 1:
        parser.error("Specify --task only once")
    if args.num_envs is not None and args.num_envs < 1:
        parser.error("--num_envs must be positive")
    if args.video_length is not None and args.video_length < 1:
        parser.error("--video_length must be positive")
    if args.video and options.max_steps is not None:
        if args.video_length not in (None, options.max_steps):
            parser.error("--video_length and --max_steps must agree for video playback")
        args.video_length = options.max_steps
    if args.evaluate and (options.max_steps is not None or options.keyboard):
        parser.error("--evaluate scores complete episodes and cannot use --max_steps or --keyboard")
    motion = cli_args.is_lw_motion(args.task)
    velocity = cli_args.is_lw_velocity(args.task)
    if "-LW-" in args.task and not ((motion or velocity) and args.task in gym.registry):
        parser.error(f"Unregistered LW playback task: {args.task}")
    if not motion and (options.motion_mode or options.show_reference):
        parser.error("--motion-mode and --show-reference require an LW BeyondMimic task")
    if motion and options.keyboard:
        parser.error("--keyboard requires a velocity command")
    if motion and args.train_env_cfg and options.motion_mode not in (None, "randomized_phase"):
        parser.error("--train_env_cfg selects randomized_phase")
    if motion or options.keyboard:
        if args.num_envs not in (None, 1):
            parser.error("LW BeyondMimic and keyboard playback require --num_envs 1")
        args.num_envs = 1
    elif velocity and args.num_envs is None:
        args.num_envs = 500
    # The native parser canonicalizes --physics, --viz and other presets into Hydra overrides.
    overrides = sys.argv[1:]
    if velocity or motion:
        for override in overrides:
            key, _, value = override.partition("=")
            if key in ("physics", "env.sim.physics") and value not in ("ovphysx", "newton_mjwarp"):
                parser.error("LW playback supports ovphysx and newton_mjwarp")
            if key == "visualizer" and value not in ("newton", "newton_rtx", "none"):
                parser.error("Choose --viz newton, newton_rtx or none")
        if not any(o.startswith("visualizer=") for o in overrides):
            overrides.append("visualizer=newton")
    args.task = play_task(args.task, args.train_env_cfg)
    return parser, options, args, overrides


def prepare_playback(argv: list[str]):
    """Resolve the task, presets and playback options without opening a simulator."""
    load_external_tasks()
    parser, options, args, overrides = _parse_arguments(argv)
    motion = cli_args.is_lw_motion(args.task)
    # Generic play mode disables observation noise before randomized_start can preserve it.
    cfg, agent = resolve_task_config(args.task, args.agent, play_mode=not (motion or args.train_env_cfg),
                                     overrides=overrides)
    if args.num_envs is not None:
        cfg.scene.num_envs = args.num_envs
    if options.keyboard and not any(v.backend and not v.headless for v in cfg.sim.visualizer_cfgs):
        parser.error("--keyboard requires a visible viewer, e.g. --viz newton")
    if hasattr(agent, "resolve_amp_policy"):
        agent.resolve_amp_policy()
    if hasattr(cfg, "amp_rsi"):
        cfg.amp_rsi = None
    agent = cli_args_rsl_rl.update_rsl_rl_cfg(agent, args)
    cfg.seed = agent.seed
    if motion:
        options.motion_mode = options.motion_mode or ("randomized_phase" if args.train_env_cfg else "nominal_start")
        lw_playback.prepare_motion(cfg, options.motion_mode, options.show_reference)
    pre_launch_video_config(cfg, args)
    return options, args, cfg, agent


def main(argv: list[str]) -> None:
    options, args, cfg, agent = prepare_playback(argv)
    root = Path("logs/rsl_rl", agent.experiment_name).resolve()
    selector = copy(args)
    if cli_args.is_lw_velocity(args.task):
        selector.task = play_task(args.task, True)
    checkpoint = play_rsl_rl._resolve_checkpoint(selector, agent, cfg, str(root))
    if checkpoint is None:
        return
    path = Path(checkpoint).resolve()
    export_dir = lw_playback.export_directory(options.export_dir, path)
    role = "student" if isinstance(agent, RslRlDistillationRunnerCfg) else "actor"
    state = None
    if cli_args.is_lw_velocity(args.task) or cli_args.is_lw_motion(args.task):
        state = lw_playback.read_checkpoint(path, selector.task, args.agent, cfg, agent, role)
    print(f"Playing {args.task} from {path}")
    with launch_simulation(cfg, args), ExitStack() as cleanup:
        apply_env_overrides(args, cfg)
        keys = set()
        if options.keyboard:
            keyboard_commands(cfg, keys)
        if args.video:
            directory = Path("logs/playback") / agent.experiment_name / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            directory.mkdir(parents=True, exist_ok=False)
            cfg.log_dir = str(directory)
            apply_video_recording(cfg, str(directory), args, subdir="play", checkpoint_path=checkpoint)
        configure_rsl_rl_env_cfg(cfg, agent, inference=not args.train_env_cfg)
        raw = create_isaaclab_env(args.task, cfg, args, convert_marl_to_single_agent=False)
        cleanup.callback(close_env, raw)
        if options.keyboard:
            sources = [v.key_event_source for v in raw.unwrapped.sim.visualizers if v.key_event_source is not None]
            if not sources:
                raise ValueError("--keyboard requires a viewer with keyboard input, e.g. --viz newton")

            def on_key(code, pressed):
                (keys.add if pressed else keys.discard)(code)

            cleanup.enter_context(sources[0].add_key_listener(on_key, keys.clear))
        env = wrap_rsl_rl_env(raw, agent)
        runner = create_rsl_rl_runner(env, agent, inference=True)
        if args.deterministic:
            configure_seed(cfg.seed, torch_deterministic=True)
        if state is None:
            runner.load(checkpoint, load_cfg={role: True}, map_location=agent.device)
        else:
            runner.alg.load(state, load_cfg={role: True}, strict=True)
            del state
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        if export_dir is not None:
            export_policy(runner, export_dir)
        with torch.inference_mode():
            if args.evaluate:
                print(play_rsl_rl.score_policy(env, policy))
            else:
                play_rsl_rl.play_policy(env, policy, args, cfg, max_steps=options.max_steps)


if __name__ == "__main__":
    main(sys.argv[1:])
