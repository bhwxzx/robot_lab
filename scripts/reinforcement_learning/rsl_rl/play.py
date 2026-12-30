# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Play RSL-RL 6.x policies. Export is opt-in and always targets a new directory."""

import argparse
import math
import re
import sys
from contextlib import ExitStack
from copy import copy
from datetime import datetime
from pathlib import Path

from robot_lab.rl.rsl_rl_runtime import check_rsl_rl_cli, check_rsl_rl_installation

# Isaac Lab's playback backend imports rsl_rl.env while loading the vector wrapper.
if __name__ == "__main__":
    check_rsl_rl_cli()
else:
    check_rsl_rl_installation()

import warp as wp

wp.config.enable_backward = False

import gymnasium as gym
import torch
from isaaclab.app import launch_simulation
from isaaclab.cli import load_external_tasks
from isaaclab.envs.mdp.commands import UniformVelocityCommand
from isaaclab.utils.seed import configure_seed
from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl, play_rsl_rl
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import (
    configure_rsl_rl_env_cfg,
    create_rsl_rl_runner,
    wrap_rsl_rl_env,
)
from isaaclab_rl.entrypoints.common import (
    CHECKPOINT_SELECTORS,
    apply_env_overrides,
    apply_video_recording,
    close_env,
    create_isaaclab_env,
    pre_launch_video_config,
)
from isaaclab_rl.rsl_rl import RslRlDistillationRunnerCfg
from isaaclab_rl.utils.wandb import is_wandb_checkpoint
from isaaclab_tasks.utils import resolve_task_config

if __package__:
    from . import cli_args, lw_playback
else:
    import cli_args
    import lw_playback


def play_task(task: str, train_env_cfg: bool, agent: str = "rsl_rl_cfg_entry_point") -> str:
    """Select the registered training or Play task without silently switching modes."""
    cli_args.validate_lw_task(task, agent, allow_play=True)
    if cli_args.is_lw_motion(task):
        return task
    base = task.removesuffix("-v0").removesuffix("-Play")
    candidate = base + ("-v0" if train_env_cfg else "-Play-v0")
    if candidate != task:
        cli_args.validate_lw_task(candidate, agent, allow_play=not train_env_cfg)
    return candidate


class KeyboardVelocityCommand(UniformVelocityCommand):
    """Publish held keys through the same base velocity term used by observations and rewards."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._keys: set[str] = set()
        self._changed = True

    def on_key(self, code: str, pressed: bool):
        (self._keys.add if pressed else self._keys.discard)(code)
        self._changed = True

    def clear_keys(self):
        self._keys.clear()
        self._changed = True

    def _axis(self, positive, negative, limits):
        forward = positive in self._keys
        if forward == (negative in self._keys):
            return 0.0
        return limits[1] if forward else limits[0]

    def _resample_command(self, env_ids):
        # Resets and periodic resampling must preserve the operator's current input.
        ranges = self.cfg.ranges
        velocity = (
            self._axis("KeyW", "KeyS", ranges.lin_vel_x),
            self._axis("KeyA", "KeyD", ranges.lin_vel_y),
            self._axis("KeyQ", "KeyE", ranges.ang_vel_z),
        )
        self.vel_command_b[env_ids] = self.vel_command_b.new_tensor(velocity)
        self.is_standing_env[env_ids] = not any(velocity)
        self._changed = False

    def _update_command(self):
        # Apply input after scoring the previous action, before recording the next observation.
        if self._changed:
            self._resample_command(slice(None))


def keyboard_commands(cfg):
    """Configure a single environment with commands from the active viewer window."""
    cfg.scene.num_envs = 1
    cfg.terminations.time_out = None
    command = cfg.commands.base_velocity
    command.class_type = KeyboardVelocityCommand
    command.heading_command = False
    command.ranges.heading = None
    command.debug_vis = False


class MotionFollowCamera(gym.Wrapper):
    """Translate the native view with robot 0 without rotating it during a leg/wheel transition."""

    def __init__(self, env, viewer):
        super().__init__(env)
        self._viewer = viewer
        # Newton writes world poses back to its cfg, so retain the original offsets.
        self._eye = tuple(viewer.cfg.eye)
        self._lookat = tuple(viewer.cfg.lookat)

    def reset(self, *args, **kwargs):
        result = self.env.reset(*args, **kwargs)
        self._update_view()
        return result

    def step(self, action):
        result = self.env.step(action)
        self._update_view()
        return result

    def _update_view(self):
        if self._viewer.sensor_view_selected:
            return
        origin = self.unwrapped.scene["robot"].data.root_pos_w.torch[0].tolist()
        eye = tuple(x + dx for x, dx in zip(origin, self._eye, strict=True))
        target = tuple(x + dx for x, dx in zip(origin, self._lookat, strict=True))
        self._viewer.set_camera_view(eye, target)


class KeyboardFollowCamera(gym.Wrapper):
    """Follow robot 0 in the keyboard window after each native reset or control step."""

    def __init__(self, env, viewer):
        super().__init__(env)
        self._viewer = viewer
        self._target = None
        self._heading = 0.0
        # Use a 100 ms time constant in simulation time, independent of the display frame rate.
        self._alpha = 1.0 - math.exp(-self.unwrapped.step_dt / 0.1)

    def reset(self, *args, **kwargs):
        result = self.env.reset(*args, **kwargs)
        self._target = None
        self._update_view()
        return result

    def step(self, action):
        result = self.env.step(action)
        _, _, terminated, truncated, _ = result
        self._update_view(terminated, truncated)
        return result

    def _update_view(self, *reset_flags: torch.Tensor) -> None:
        # Newton's set_camera_view also moves the selected scene sensor.
        if self._viewer.sensor_view_selected:
            self._target = None
            return
        data = self.unwrapped.scene["robot"].data
        # Transfer only env 0's position, yaw and reset flags to the host together.
        fields = [data.root_pos_w.torch[0], data.heading_w.torch[:1]]
        fields.extend(flag[:1] for flag in reset_flags)
        x, y, z, heading, *resets = torch.cat(fields).tolist()
        target = (x, y, z)
        if self._target is not None and not any(resets):
            target = tuple(a + self._alpha * (b - a) for a, b in zip(self._target, target, strict=True))
            heading = self._heading + self._alpha * math.remainder(heading - self._heading, math.tau)
        self._target, self._heading = target, heading
        x, y, z = target
        eye = (x - 3.0 * math.cos(heading), y - 3.0 * math.sin(heading), z + 0.5)
        self._viewer.set_camera_view(eye, target)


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
    parser.add_argument("--keyboard", action="store_true",
                        help="Follow the robot. W/S forward/back, Q/E turn, A/D strafe if supported")
    parser.add_argument("--free-camera", action="store_true",
                        help="Use the mouse for the camera during --keyboard. Movement keys control the robot.")
    parser.add_argument("--max_steps", type=int, help="Stop playback after this many control steps")
    parser.add_argument("--motion-mode", choices=("nominal_start", "randomized_start", "randomized_phase"),
                        help="LW BeyondMimic reset and randomization mode (default: nominal_start)")
    parser.add_argument("--show-reference", action="store_true", help="Show native motion reference frame markers")
    if "--help" in argv or "-h" in argv:
        parser.print_help()
        print("LW defaults: --physics ovphysx --viz newton. Aliases: --headless, --load_run RUN,"
              " --use_pretrained_checkpoint")
        print("LW velocity defaults to --checkpoint latest. Use --load_run for a run pattern"
              " or --checkpoint DIR to search only that directory.")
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
    if options.free_camera and not options.keyboard:
        parser.error("--free-camera requires --keyboard")
    for flag in remaining:
        key = flag.split("=", 1)[0]
        if key in ("--resume", "--run_name", "--logger", "--log_project_name", "--max_iterations", "--distributed"):
            parser.error(f"{key} is for training. Use --load_run or --checkpoint for playback")
    cli_args.check_lw_selectors(parser, remaining)
    args = play_rsl_rl._parse_args(cli_args.native_argv(remaining))
    if not args.task:
        parser.error("--task is required")
    try:
        args.task = play_task(args.task, args.train_env_cfg, args.agent)
    except ValueError as exc:
        parser.error(str(exc))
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
    elif args.num_envs is None:
        args.num_envs = 500
    # The native parser canonicalizes --physics, --viz and other presets into Hydra overrides.
    overrides = sys.argv[1:]
    # --load_run is already an agent.load_run override. Preserve explicit search patterns.
    if not motion and args.checkpoint is None and not any(
        o.partition("=")[0].lstrip("+") in ("agent.load_run", "agent.load_checkpoint") for o in overrides
    ):
        args.checkpoint = "latest"
    for override in overrides:
        key, _, value = override.partition("=")
        if key in ("physics", "env.sim.physics") and value not in ("ovphysx", "newton_mjwarp"):
            parser.error("LW playback supports ovphysx and newton_mjwarp")
        if key == "visualizer" and value not in ("newton", "newton_rtx", "none"):
            parser.error("Choose --viz newton, newton_rtx or none")
    if not any(o.startswith("visualizer=") for o in overrides):
        overrides.append("visualizer=newton")
    return parser, options, args, overrides


def prepare_playback(argv: list[str]):
    """Resolve the task, presets and playback options without opening a simulator."""
    # A caller can reuse this module across requests after changing the import environment.
    check_rsl_rl_cli()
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


def _resolve_checkpoint(selector, agent, cfg) -> str | None:
    """Keep explicit velocity directories literal and delegate all other selectors to Isaac Lab."""
    source = selector.checkpoint
    if (cli_args.is_lw_velocity(selector.task) and source and source not in CHECKPOINT_SELECTORS
            and source != "pretrained" and not is_wandb_checkpoint(source) and Path(source).is_dir()):
        # Native Play treats the directory name as a run regex and can select a sibling.
        pattern = re.compile(agent.load_checkpoint)
        files = (p for p in Path(source).glob("*.pt") if pattern.match(p.name) and p.is_file())

        def checkpoint_order(path: Path):
            # Match Isaac Lab's numeric ordering so model_17.pt follows model_9.pt.
            return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", path.name)]

        selected = max(files, key=checkpoint_order, default=None)
        if selected is None:
            raise ValueError(f"No checkpoints in '{source}' match '{agent.load_checkpoint}'.")
        return str(selected)
    root = Path("logs/rsl_rl", agent.experiment_name).resolve()
    return play_rsl_rl._resolve_checkpoint(selector, agent, cfg, str(root))


def main(argv: list[str]) -> None:
    options, args, cfg, agent = prepare_playback(argv)
    selector = copy(args)
    selector.task = play_task(args.task, True, args.agent)
    checkpoint = _resolve_checkpoint(selector, agent, cfg)
    if checkpoint is None:
        return
    path = Path(checkpoint).resolve()
    export_dir = lw_playback.export_directory(options.export_dir, path)
    role = "student" if isinstance(agent, RslRlDistillationRunnerCfg) else "actor"
    state = lw_playback.read_checkpoint(path, selector.task, args.agent, cfg, agent, role)
    print(f"Playing {args.task} from {path}")
    with launch_simulation(cfg, args), ExitStack() as cleanup:
        apply_env_overrides(args, cfg)
        if options.keyboard:
            keyboard_commands(cfg)
        if args.video:
            directory = Path("logs/playback") / agent.experiment_name / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            directory.mkdir(parents=True, exist_ok=False)
            cfg.log_dir = str(directory)
            apply_video_recording(cfg, str(directory), args, subdir="play", checkpoint_path=checkpoint)
        configure_rsl_rl_env_cfg(cfg, agent, inference=not args.train_env_cfg)
        raw = create_isaaclab_env(args.task, cfg, args, convert_marl_to_single_agent=False)
        cleanup.callback(close_env, raw)
        if options.keyboard:
            viewer = next((v for v in raw.unwrapped.sim.visualizers if v.key_event_source is not None), None)
            if viewer is None:
                raise ValueError("--keyboard requires a viewer with keyboard input, e.g. --viz newton")

            command = raw.unwrapped.command_manager.get_term("base_velocity")
            cleanup.enter_context(viewer.key_event_source.add_key_listener(command.on_key, command.clear_keys))
            # Reserve WASD/QE for teleoperation in both modes. Mouse navigation stays available.
            viewer.set_camera_keys_enabled(False)
            cleanup.callback(viewer.set_camera_keys_enabled, True)
            if not options.free_camera:
                raw = KeyboardFollowCamera(raw, viewer)
        elif cli_args.is_lw_motion(args.task):
            # A headless run has no window, but --video may supply a Newton visualizer for capture.
            viewer = next((v for v in raw.unwrapped.sim.visualizers if v.cfg.backend.visualizer_type == "newton"), None)
            if viewer is not None:
                raw = MotionFollowCamera(raw, viewer)
        env = wrap_rsl_rl_env(raw, agent)
        runner = create_rsl_rl_runner(env, agent, inference=True)
        if args.deterministic:
            configure_seed(cfg.seed, torch_deterministic=True)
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
