# SPDX-License-Identifier: BSD-3-Clause
"""Resolve the registered training environment without starting Kit or loading training data."""

import re
from contextlib import contextmanager

if __package__ == "evaluation":
    from cli_args import is_lw_motion, is_lw_velocity
else:
    from ..cli_args import is_lw_motion, is_lw_velocity

PHYSICS = ("ovphysx", "newton_mjwarp")


def check_request(args, overrides):
    if is_lw_motion(args.task) and (
        not args.batch_id
        or args.num_envs != 1 or args.telemetry_env_index != 0
        or (args.allow_training_overlap and args.duration_steps > 2000)
    ):
        raise ValueError("LW BeyondMimic requires a bounded one-env batch")
    if args.no_video:
        if args.follow_robot_camera or getattr(args, "follow_camera_offset_json", None) or getattr(args, "video_path", None):
            raise ValueError("camera options conflict with --no_video")
    else:
        from .video import parse_offset

        if (not args.follow_robot_camera or not args.require_idle_gpu or args.allow_training_overlap
                or not args.device.startswith("cuda:") or not args.video_path
                or args.num_envs != 1 or args.telemetry_env_index != 0):
            raise ValueError("LW video requires an idle CUDA GPU, one environment and --follow_robot_camera")
        args.camera_offset = parse_offset(args.follow_camera_offset_json)
    receipt = getattr(args, "export_receipt_reference_json", None)
    if args.artifact_kind == "native":
        if receipt is not None:
            raise ValueError("Native evaluation cannot use an export receipt")
    elif args.artifact_kind not in ("jit", "onnx") or not receipt or not args.batch_id:
        raise ValueError("LW JIT/ONNX evaluation requires a batch and a matching export receipt")
    if "-Play-" in args.task or not re.fullmatch(r"cuda:\d+|cpu", args.device):
        raise ValueError("expected exact LW training task and device")
    if args.require_idle_gpu == args.allow_training_overlap:
        raise ValueError("select an explicit evaluation resource mode")
    if not args.telemetry_path or args.telemetry_stride != 1:
        raise ValueError("LW evaluation requires per-step telemetry")
    if args.artifact_kind == "native" and (args.checkpoint, args.checkpoint_sha256) != (
            args.artifact_path, args.artifact_sha256):
        raise ValueError("native artifact must be exactly the checkpoint")
    if any(not item.startswith(("env.", "agent.", "physics=")) or "=" not in item for item in overrides):
        raise ValueError("unexpected LW evaluation arguments")


def set_override(cfg, key, value):
    parts = key.removeprefix("env.").split(".")
    if parts[0] in {"seed", "amp_rsi", "sim", "log_dir", "recorders"} or parts == ["scene", "num_envs"]:
        raise ValueError(f"reserved evaluation setting: {key}")
    for i, part in enumerate(parts):
        if not re.fullmatch("[A-Za-z][A-Za-z0-9_]*", part):
            raise ValueError(f"invalid override: {key}")
        attrs = cfg if isinstance(cfg, dict) else vars(cfg)
        if part not in attrs:
            raise ValueError(f"unknown override: {key}")
        if i == len(parts) - 1:
            attrs[part] = value
        else:
            cfg = attrs[part]


def resolve_config(task, scenario, *, entry="rsl_rl_cfg_entry_point", overrides=(), physics=None, device="cuda:0"):
    import gymnasium as gym
    from isaaclab_rl.entrypoints.backends.runner_rsl_rl import configure_rsl_rl_env_cfg
    from isaaclab_tasks.utils import resolve_task_config

    import robot_lab.tasks  # noqa: F401

    motion = is_lw_motion(task)
    if (not (is_lw_velocity(task) or motion)
            or "-Play-" in task or task not in gym.registry or entry not in gym.spec(task).kwargs):
        raise ValueError("expected exact registered LW training task and agent")
    selectors = [item.partition("=")[2] for item in overrides if item.startswith("physics=")]
    if physics is not None:
        selectors.append(physics)
    if len(set(selectors)) > 1 or any(p not in PHYSICS for p in selectors):
        raise ValueError("invalid or conflicting physics backend")
    options = [item for item in overrides if not item.startswith(("physics=", "env.amp_rsi="))]
    if selectors:
        options.append(f"physics={selectors[0]}")
    cfg, agent = resolve_task_config(task, entry, play_mode=False, overrides=options)
    if hasattr(agent, "resolve_amp_policy"):
        agent.resolve_amp_policy()
    if motion:
        from .motion import check_motion_scenario

        check_motion_scenario(scenario)
    for key, value in scenario["scenario_overrides"].items():
        if motion:
            # Apply the three bounded scenarios only after checking the training snapshot.
            continue
        if key.startswith("evaluation."):
            if key not in {"evaluation.roa_mode", "evaluation.dwaq_mode", "evaluation.roa_sensor_delay_steps",
                           "evaluation.roa_foot_ground"}:
                raise ValueError(f"unsupported velocity evaluation setting: {key}")
            continue
        set_override(cfg, key, value)
    if hasattr(cfg, "amp_rsi"):
        cfg.amp_rsi = None
    cfg.scene.num_envs = scenario["num_envs"]
    cfg.seed = agent.seed = scenario["seed"]
    cfg.sim.device = agent.device = device
    cfg.log_dir = None
    if motion:
        cfg.commands.motion.debug_vis = False
    else:
        cfg.commands.base_velocity.debug_vis = False
    configure_rsl_rl_env_cfg(cfg, agent, inference=True)
    agent.validate()
    return cfg, agent


def launch_options(cfg, *, video=False):
    if video:
        from .video import configure_viewer

        configure_viewer(cfg.sim)
    return {"device": cfg.sim.device, "visualizer": ["newton_gl" if video else "none"]}


@contextmanager
def open_environment(task, cfg, agent, *, video=False):
    import gymnasium as gym
    from isaaclab.app import launch_simulation
    from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner, wrap_rsl_rl_env
    from isaaclab_rl.entrypoints.common import close_env

    with launch_simulation(cfg, launch_options(cfg, video=video)):
        raw = gym.make(task, cfg=cfg)
        try:
            env = wrap_rsl_rl_env(raw, agent)
            yield env, create_rsl_rl_runner(env, agent, inference=True)
        finally:
            close_env(raw)


def replay_config(args, overrides, scenario, identity, config):
    from capture_effective_training_config import lw_replay_options

    entry, physics, tokens = lw_replay_options(identity, config)
    if (args.agent not in (None, entry) or args.physics not in (None, physics)
            or list(overrides) and list(overrides) != tokens):
        raise ValueError("replay settings must reproduce the approved training configuration")
    cfg, agent = resolve_config(args.task, scenario, entry=entry, overrides=tokens,
                                physics=physics, device=args.device)
    return cfg, agent, physics


def evaluate_native(args, overrides, plan, publisher, argv):
    import warp as wp

    wp.config.enable_backward = False
    from pathlib import Path
    from capture_effective_training_config import capture_effective_config
    from evidence_provenance import read_reference
    if is_lw_motion(args.task):
        from .motion import evaluate
    else:
        from .velocity import evaluate

    identity = read_reference({"path": plan.run_identity["path"], "sha256": plan.run_identity["file_sha256"]})
    config = (read_reference(plan.effective_config) if plan.effective_config else
              capture_effective_config(identity, Path(plan.checkpoint["path"]).parent))
    cfg, agent, _ = replay_config(args, overrides, plan.scenario_contract, identity, config)
    evaluate(args, cfg, agent, plan, publisher, argv, identity, config)
