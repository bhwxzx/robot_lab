# SPDX-License-Identifier: BSD-3-Clause
"""One native LW Leg AMP check, without policy updates or checkpoint files."""

import argparse
import json

import warp as wp

wp.config.enable_backward = False

import gymnasium as gym
import torch
from contextlib import nullcontext
from unittest.mock import patch
from isaaclab.app import launch_simulation
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import (
    configure_rsl_rl_env_cfg,
    create_rsl_rl_runner,
    wrap_rsl_rl_env,
)
from isaaclab_rl.entrypoints.common import close_env
from isaaclab_tasks.utils import resolve_task_config
from rsl_rl.runners import OnPolicyRunner

import robot_lab.tasks  # noqa: F401
from robot_lab.assets.LW import LW_JOINT_NAMES, LW_LEG_DEFAULT_JOINT_POS
from robot_lab.rl.algorithms.amp_ppo import AmpPPO


def check_feet(raw):
    robot, sensor = raw.scene["robot"], raw.scene["contact_forces"]
    distance = raw.reward_manager.get_term_cfg("feet_distance_y_exp").params
    landing = raw.reward_manager.get_term_cfg("feet_landing_vel").params
    order = {
        "width": [robot.body_names[i] for i in distance["asset_cfg"].body_ids],
        "landing": [robot.body_names[i] for i in landing["asset_cfg"].body_ids],
        "contact": [sensor.body_names[i] for i in landing["sensor_cfg"].body_ids],
    }
    assert order["width"] == ["left_foot_link", "right_foot_link"], order
    assert order["landing"] == order["contact"] == order["width"][::-1], order
    return order


def check_current(raw, obs):
    robot = raw.scene["robot"]
    data = robot.data
    feet = [robot.body_names.index(name) for name in ("left_foot_link", "right_foot_link")]
    xyz = data.body_link_pos_w.torch[:, feet] - data.root_link_pos_w.torch[:, None]
    body = quat_apply_inverse(data.root_link_quat_w.torch[:, None].expand(-1, 2, -1), xyz)
    nominal = obs["amp"].new_tensor([LW_LEG_DEFAULT_JOINT_POS[name] for name in LW_JOINT_NAMES[:8]])
    expected = torch.cat((
        data.joint_pos.torch[:, :8] - nominal,
        data.joint_vel.torch[:, :8],
        body.flatten(1),
    ), dim=-1)
    heading = yaw_quat(data.root_link_quat_w.torch)
    # Reconstruct the origin velocity independently of the observation's link accessor.
    base = robot.body_names.index("base_link")
    lever = quat_apply(data.root_link_quat_w.torch, data.body_com_pos_b.torch[:, base])
    velocity = data.root_com_lin_vel_w.torch - torch.cross(data.root_link_ang_vel_w.torch, lever, dim=-1)
    linear = quat_apply_inverse(heading, velocity)
    command = raw.command_manager.get_command("base_velocity")
    if "amp_command" in obs:
        torch.testing.assert_close(obs["amp_command"], command)
        angular = quat_apply_inverse(heading, data.root_link_ang_vel_w.torch)
        expected = torch.cat((linear, angular, expected), dim=-1)
    torch.testing.assert_close(obs["amp"], expected, atol=2e-5, rtol=1e-5)
    current = obs["critic"][:, -48:]
    torch.testing.assert_close(current[:, 39:42], linear)
    torch.testing.assert_close(current[:, 42:], body.flatten(1), atol=2e-5, rtol=1e-5)
    if "terrain" in obs:
        scan = raw.cfg.observations.terrain.height_scan
        torch.testing.assert_close(obs["terrain"], scan.func(raw, **scan.params).clamp(-1, 1))
    for group in ("policy", "critic"):
        values = obs[group].unflatten(1, (10, -1))
        torch.testing.assert_close(values[:, -1, 6:9], command)
        assert not values[:, :, 17:19].count_nonzero()
        torch.testing.assert_close(values[:, -1, 29:39], raw.action_manager.action)
    assert all(torch.isfinite(value).all() for value in obs.values())


def check_history(previous, current, done):
    for name in ("policy", "critic"):
        old, new = (obs[name].unflatten(1, (10, -1)) for obs in (previous, current))
        torch.testing.assert_close(new[~done, :-1], old[~done, 1:])
        torch.testing.assert_close(new[done], new[done, -1:].expand_as(new[done]))


@torch.inference_mode()
def collect(env, runner, args, audit=None):
    raw, alg = env.unwrapped, runner.alg
    assert isinstance(runner, OnPolicyRunner) and isinstance(alg, AmpPPO)
    assert raw.step_dt == 0.02 and raw.sim.get_physics_dt() == 0.005
    assert tuple(raw.scene["robot"].joint_names) == LW_JOINT_NAMES
    assert raw.action_manager.action_term_dim == [8, 2] and env.num_actions == 10
    assert len(raw.reward_manager.active_terms) == 25
    assert raw.event_manager.get_term_cfg("randomize_actuator_delays").params["strategy"] == (
        "off" if args.play else "random"
    )
    feet = check_feet(raw)
    if audit:
        audit.check(raw)
    obs = env.get_observations()
    shapes = {k: list(v.shape) for k, v in obs.items()}
    print("OBS", shapes, "FEET", feet, flush=True)
    expected = {"policy": [4, 390], "critic": [4, 480], "amp": [4, 28 if args.command else 22]}
    if args.command:
        expected["amp_command"] = [4, 3]
    if args.terrain == "Rough":
        expected["terrain"] = [4, 187]
    assert shapes == expected, (shapes, expected)
    assert alg.actor.use_velocity_estimation == (args.velocity == "on")
    latent = alg.critic.get_latent(obs)
    assert latent.shape == (4, 667 if "terrain" in obs else 480)
    torch.testing.assert_close(latent[:, :480], obs["critic"])
    if "terrain" in obs:
        torch.testing.assert_close(latent[:, 480:], obs["terrain"])
    policy = runner.get_inference_policy()
    models = [alg.actor, alg.critic]
    if not args.play:
        alg.train_mode()
        models.append(alg.discriminator)
    parameters = [p for model in models for p in model.parameters()]
    before = [p.clone() for p in parameters]
    cmd = raw.command_manager.get_term("base_velocity")
    assert alg.storage.num_transitions_per_env == 24
    start = raw.sim.get_physics_step_count()
    endings = timeouts = valid = terminal_windows = inserted = 0
    lengths = torch.zeros(4, dtype=torch.long, device=env.device)
    stable = torch.zeros_like(lengths)
    previous = torch.zeros(4, 2, device=env.device)
    check_current(raw, obs)
    for t in range(96):
        if t == 15:
            cmd.time_left[1] = 0.0
            counter = cmd.command_counter[1].item()
        if t == 12:
            raw.episode_length_buf[::2] = env.max_episode_length - 1
        prev = obs.clone()
        if args.play:
            actions = policy(obs)
            torch.testing.assert_close(actions, policy(obs), atol=0, rtol=0)
        else:
            actions = alg.act(obs)
            values = alg.transition.values.squeeze(-1).clone()
        assert actions.shape == (4, 10) and torch.isfinite(actions).all()
        obs, task, dones, extras = env.step(actions)
        if audit:
            audit.check(raw)
        done = dones.bool()
        check_history(prev, obs, done)
        check_current(raw, obs)
        assert torch.isfinite(task).all()
        if t == 15:
            assert cmd.command_counter[1].item() == counter + 1 and 3 <= cmd.time_left[1] <= 12
        if t == 12:
            assert extras["time_outs"][::2].all() and not done[1::2].all()
        endings += done.sum().item()
        timeouts += extras["time_outs"].sum().item()
        frames = obs["amp"].clone()
        if done.any():
            final = extras["final_obs"]["amp"]
            assert final.shape == frames.shape and torch.isfinite(final[done]).all()
            assert (final[done] - frames[done]).abs().max() > 1e-5
            frames[done] = final[done]
        if args.play:
            continue
        lengths.add_(1)
        ready = lengths >= (11 if args.command else 10)
        selected = ready
        if args.command:
            pre = prev["amp_command"][:, (0, 2)]
            stable.masked_fill_((pre != previous).any(1), 0).add_(1)
            previous.copy_(pre)
            selected = ready & (stable >= 11)
        valid += ready.sum().item()
        terminal_windows += (ready & done).sum().item()
        info = alg.process_env_step(obs, task, dones, extras)
        lengths[done] = stable[done] = 0
        torch.testing.assert_close(alg.replay.lengths, lengths.clamp_max(10))
        torch.testing.assert_close(info["AMP/valid_windows"].bool(), ready)
        n = int(selected.sum().item())
        stored = alg.replay.windows[inserted : inserted + n]
        torch.testing.assert_close(stored[:, -frames.shape[-1]:], frames[selected])
        if args.command:
            torch.testing.assert_close(alg.replay.commands[inserted : inserted + n], pre[selected])
            torch.testing.assert_close(alg.command_steps, stable)
        inserted += n
        assert alg.replay.size == inserted
        warmup = task * 0.3 if args.command else task
        mixed = torch.where(ready, task * 0.3 + 0.7 * info["AMP/style_reward"], warmup)
        expected = mixed + alg.gamma * values * extras["time_outs"]
        torch.testing.assert_close(alg.storage.rewards[t % 24, :, 0], expected)
        if t % 24 == 23:
            alg.compute_returns(obs)
            assert torch.isfinite(alg.storage.advantages).all() and torch.isfinite(alg.storage.returns).all()
            batch = next(alg.storage.mini_batch_generator(alg.num_mini_batches, 1))
            if alg.actor.use_velocity_estimation:
                loss, terms, kl = alg.policy_losses(batch)
                assert all(torch.isfinite(value) for value in (loss, kl, *terms.values()))
            else:
                size = len(batch.actions)
                alg.symmetry.augment_batch(batch, size)
                assert torch.isfinite(alg.symmetry.compute_loss(alg.actor, batch, size))
            alg.storage.clear()
    steps = raw.sim.get_physics_step_count() - start
    assert steps == 384 and not alg.optimizer.state and runner.current_learning_iteration == 0
    if args.play:
        assert alg.discriminator is alg.replay is alg.expert is None
    else:
        assert alg.replay.size == inserted > 0 and terminal_windows >= 2 and not alg.disc_optimizer.state
    assert all(p.grad is None and torch.equal(p, saved) for p, saved in zip(parameters, before, strict=True))
    return dict(
        control_steps=96, physics_steps=steps, observations=shapes, feet=feet, endings=endings, timeouts=timeouts,
        velocity=args.velocity, contract=alg.contract, valid_windows=valid,
        replay_windows=inserted, terminal_windows=terminal_windows, updates=0, actor_only=args.play,
    )


def main(command=False):
    if not __package__:
        # Direct script runs lack the project root that Python supplies for "python -m".
        import sys
        from pathlib import Path

        sys.path.append(str(Path(__file__).resolve().parents[2]))

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terrain", choices=("Flat", "Rough"), default="Flat", required=not command)
    parser.add_argument("--velocity", choices=("on", "off"), default="on")
    parser.add_argument("--physics", choices=("ovphysx", "newton_mjwarp"), required=True)
    parser.add_argument("--play", action="store_true")
    parser.add_argument("--rsi-probability", type=float, choices=(0.0, 0.5, 1.0))
    args = parser.parse_args()
    args.command = command
    if command and args.terrain != "Flat":
        parser.error("LW CommandAMP only supports Flat")
    kind = "CommandAmp" if command else "Amp"
    task = f"RobotLab-Isaac-Velocity-{args.terrain}-LW-leg-{kind}{'-Play' if args.play else ''}-v0"
    overrides = [] if args.physics == "ovphysx" else ["physics=newton_mjwarp"]
    overrides.append(f"agent.use_velocity_estimation={str(args.velocity == 'on').lower()}")
    if args.play:
        overrides.extend(['agent.amp_rsi_path="/missing/rsi"', 'agent.amp_motion_files=["/missing/*.txt"]'])
    else:
        from scripts.reinforcement_learning.rsl_rl.cli_args import amp_train_argv

        if args.rsi_probability is not None:
            overrides.append(f"agent.amp_rsi_probability={args.rsi_probability}")
        if args.rsi_probability == 0:
            overrides.append('agent.amp_rsi_path="/missing/rsi"')
        argv = amp_train_argv(task, [f"--task={task}", "--viz=none", *overrides])
        overrides = [item for item in argv if not item.startswith("--")]
    cfg, agent = resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=args.play, overrides=overrides)
    agent.resolve_amp_policy()
    agent.validate()
    expected = 0 if args.play else (0.5 if args.rsi_probability is None else args.rsi_probability)
    assert (cfg.amp_rsi["probability"] if cfg.amp_rsi else 0) == expected
    cfg.scene.num_envs = 4
    cfg.seed = agent.seed = 42
    cfg.sim.device = agent.device = "cuda:0"
    configure_rsl_rl_env_cfg(cfg, agent, inference=args.play)
    with launch_simulation(cfg, {"device": cfg.sim.device, "visualizer": ["none"]}):
        raw = gym.make(task, cfg=cfg)
        try:
            manager = raw.unwrapped.sim.backend_manager
            if args.physics == "ovphysx":
                assert type(manager).__name__ == "OvPhysxManager"
            else:
                assert type(manager.backend.solver_ops).__name__ == "MJWarpSolver"
            reset = getattr(raw.unwrapped, "amp_rsi", None)
            assert bool(reset) == bool(expected)
            audit = None
            if reset:
                from scripts.tests.test_lw_amp_rsi_runtime import ResetAudit

                audit = ResetAudit(raw.unwrapped)
            with patch.object(reset, "apply", audit.capture) if audit else nullcontext():
                env = wrap_rsl_rl_env(raw, agent)
                runner = create_rsl_rl_runner(env, agent, inference=args.play)
                result = collect(env, runner, args, audit)
            result["probability"] = expected
            if audit:
                result["rsi"] = audit.report()
                result["rsi_totals"] = reset.stats.totals.tolist()
                result["metrics"] = {k: v.item() for k, v in raw.unwrapped.extras["log"].items() if k.startswith("RSI/")}
        finally:
            close_env(raw)
    print("PASS", json.dumps(dict(task=task, physics=args.physics, seed=42, **result), sort_keys=True))


if __name__ == "__main__":
    main()
