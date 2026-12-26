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
    from .cli_args import native_argv
else:
    from cli_args import native_argv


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


def main(argv: list[str]) -> None:
    load_external_tasks()
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--export_dir", type=Path, help="New directory for JIT and ONNX exports")
    parser.add_argument("--keyboard", action="store_true", help="W/S, A/D and Q/E in the viewer")
    parser.add_argument("--max_steps", type=int, help="Stop playback after this many control steps")
    if "--help" in argv or "-h" in argv:
        parser.print_help()
        print("Project aliases: --headless, --load_run RUN, --use_pretrained_checkpoint")
    options, remaining = parser.parse_known_args(argv)
    if options.max_steps is not None and options.max_steps < 1:
        parser.error("--max_steps must be positive")
    # Use the pinned 3.1 parser and checkpoint selectors, but keep playback separate from automatic export.
    args = play_rsl_rl._parse_args(native_argv(remaining))
    if not args.task:
        parser.error("--task is required")
    args.task = play_task(args.task, args.train_env_cfg)
    cfg, agent = resolve_task_config(args.task, args.agent, play_mode=not args.train_env_cfg)
    if hasattr(agent, "resolve_amp_policy"):
        agent.resolve_amp_policy()
    if hasattr(cfg, "amp_rsi"):
        # Play never loads reference data, even with --train_env_cfg or a training override.
        cfg.amp_rsi = None
    agent = cli_args_rsl_rl.update_rsl_rl_cfg(agent, args)
    cfg.seed = agent.seed
    pre_launch_video_config(cfg, args)
    root = Path("logs/rsl_rl", agent.experiment_name).resolve()
    checkpoint = play_rsl_rl._resolve_checkpoint(args, agent, cfg, str(root))
    if checkpoint is None:
        return
    print(f"Playing {args.task} from {checkpoint}")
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
        # Distillation.load silently ignores an "actor" selector, leaving a random student.
        policy_key = "student" if isinstance(agent, RslRlDistillationRunnerCfg) else "actor"
        try:
            runner.load(checkpoint, load_cfg={policy_key: True}, map_location=agent.device)
        except KeyError as error:
            if error.args == ("student_state_dict",):
                raise ValueError("Student playback requires an RSL-RL 6.x student checkpoint.") from error
            if error.args == ("actor_state_dict",):
                raise ValueError("Expected an RSL-RL 6.x checkpoint. Convert legacy weights separately.") from error
            raise
        policy = runner.get_inference_policy(device=env.unwrapped.device)
        if options.export_dir is not None:
            export_policy(runner, options.export_dir)
        with torch.inference_mode():
            if args.evaluate:
                print(play_rsl_rl.score_policy(env, policy))
            else:
                play_rsl_rl.play_policy(env, policy, args, cfg, max_steps=options.max_steps)


if __name__ == "__main__":
    main(sys.argv[1:])
