# SPDX-License-Identifier: BSD-3-Clause
"""Native LW Leg AMP-DWAQ / AMP-ROA acceptance, with standalone policy regressions."""

import argparse
import json
from contextlib import nullcontext
from unittest.mock import patch

import warp as wp

wp.config.enable_backward = False

import gymnasium as gym
import torch
from isaaclab.app import launch_simulation
from isaaclab.envs.mdp.events import actuator_gain_groups, actuator_group_gains
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import (
    configure_rsl_rl_env_cfg,
    create_rsl_rl_runner,
    wrap_rsl_rl_env,
)
from isaaclab_rl.entrypoints.common import close_env
from isaaclab_tasks.utils import resolve_task_config

import robot_lab.tasks  # noqa: F401
from robot_lab.rl.algorithms.amp_common import AmpMixin
from robot_lab.rl.algorithms.dwaq_ppo import DwaqPPO
from robot_lab.rl.algorithms.roa_ppo import RoaPPO
from robot_lab.rl.storage.dwaq_storage import CODE, LIVE
from robot_lab.rl.storage.roa_storage import ESTIMATED, VELOCITY
from scripts.reinforcement_learning.rsl_rl.cli_args import amp_train_argv
from scripts.tests.test_lw_amp_rsi_runtime import ResetAudit
from scripts.tests.test_lw_amp_runtime import check_current, check_feet, check_history
from scripts.tests.test_lw_roa_runtime import material_reference


def check_inputs(raw, obs, alg, args, materials):
    assert all(t.isfinite().all() for t in obs.values())
    robot = raw.scene["robot"]
    if args.plain:
        assert obs["policy"].shape == (4, 410 if args.roa else 205)
        torch.testing.assert_close(obs["critic"][:, 41:44], robot.data.root_lin_vel_b.torch.clamp(-100, 100) * 2)
        return
    check_current(raw, obs)
    assert obs["policy"].shape == (4, 390) and obs["critic"].shape == (4, 480)
    assert obs["amp"].shape == (4, 22)
    priv = obs["privileged"]
    assert priv.shape == (4, 30 if args.roa else 15)
    parts = [obs["critic"], priv]
    if args.terrain == "Rough":
        assert obs["terrain"].shape == (4, 187)
        parts.append(obs["terrain"])
    else:
        assert "terrain" not in obs
    torch.testing.assert_close(alg.critic.get_latent(obs), torch.cat(parts, dim=1))
    if args.roa:
        torch.testing.assert_close(alg.actor.true_velocity(obs), obs["critic"][:, -48:][:, 39:42])
        base = robot.body_names.index("base_link")
        torch.testing.assert_close(priv[:, 0], robot.data.body_mass.torch[:, base] * .1)
        torch.testing.assert_close(priv[:, 1:7], materials)
        torch.testing.assert_close(priv[:, 27:30], robot.data.body_com_pose_b.torch[:, base, :3])
        for name, ids in actuator_gain_groups(robot.actuators).items():
            for start, key in ((7, "kp"), (17, "kd")):
                gain = actuator_group_gains(robot.actuators, name, key)
                torch.testing.assert_close(priv[:, start:start + 10][:, ids], gain.clamp(-100, 100) * .01)
    else:
        assert alg.velocity_offset == 9 * 48 + 39
        torch.testing.assert_close(priv[:, 0], robot.data.root_pos_w.torch[:, 2])
        assert ((priv[:, 1:3] == 0) | (priv[:, 1:3] == 1)).all()


def check_rollout(alg, obs, args):
    alg.compute_returns(obs)
    storage = alg.storage
    assert storage.step == 24 and storage.advantages.isfinite().all() and storage.returns.isfinite().all()
    if args.roa:
        assert not alg.history_optimizer.state
        stats = alg.rollout_stats()
        if alg.actor.use_velocity_estimation:
            branch = "student" if alg.student_rollout else "teacher"
            assert stats[f"VelocityDiagnostics/{branch}/sample_count"] == 96
            assert stats["VelocityCurriculum/sample_count"] == 96
            assert all(torch.isfinite(torch.tensor(v)) for v in stats.values())
    else:
        assert not alg.vae_optimizer.state
        torch.testing.assert_close(storage.observations[LIVE], ~storage.dones.bool())
    max_error = 0.
    for batch in storage.mini_batch_generator(alg.num_mini_batches, 1):
        data = batch.observations
        if not args.roa:
            assert data[CODE].size(1) == 19
            losses, kl = alg.policy_losses(batch)
            losses.update(alg.vae_losses(data))
        elif alg.student_rollout:
            losses = alg.student_losses(data)
            alg.actor(data, stochastic_output=True)
            kl = alg.actor.get_kl_divergence(batch.old_distribution_params, alg.actor.output_distribution_params)
        else:
            losses, kl = alg.teacher_losses(batch)
        assert all(x.isfinite().all() for x in losses.values())
        log_p = alg.actor.get_output_log_prob(batch.actions)
        old = batch.old_actions_log_prob.squeeze(-1)
        torch.testing.assert_close(log_p, old, rtol=0, atol=2e-4)
        torch.testing.assert_close(kl, torch.zeros_like(kl), rtol=0, atol=2e-5)
        max_error = max(max_error, (log_p - old).abs().max().item())
    storage.clear()
    return max_error


@torch.inference_mode()
def collect(env, runner, args, audit):
    raw, alg = env.unwrapped, runner.alg
    assert isinstance(alg, RoaPPO if args.roa else DwaqPPO)
    assert isinstance(alg, AmpMixin) == (not args.plain)
    assert raw.step_dt == .02 and raw.sim.get_physics_dt() == .005
    assert raw.event_manager.get_term_cfg("randomize_actuator_delays").params["strategy"] == (
        "off" if args.play else "random"
    )
    if not args.plain:
        assert len(raw.reward_manager.active_terms) == 25
        check_feet(raw)
    if args.roa:
        assert alg.actor.use_velocity_estimation == (args.velocity == "on")
    if audit:
        audit.check(raw)
    materials = material_reference(raw, args) if args.roa and not args.plain else None
    obs = env.get_observations()
    check_inputs(raw, obs, alg, args, materials)
    shapes = {k: list(v.shape) for k, v in obs.items()}
    print("OBS", shapes, flush=True)
    policy = runner.get_inference_policy()
    models = [alg.actor, alg.critic]
    if not args.play:
        alg.train_mode()
        if not args.plain:
            models.append(alg.discriminator)
    params = [p for model in models for p in model.parameters()]
    initial = [p.clone() for p in params]
    start = raw.sim.get_physics_step_count()
    lengths = torch.zeros(4, device=env.device, dtype=torch.long)
    count = terminal = endings = timeouts = students = 0
    max_error = 0.
    command = raw.command_manager.get_term("base_velocity")
    for t in range(96):
        # Cross the actual DAgger boundary without performing an update.
        if args.roa and not args.play and t % 24 == 0:
            alg.counter = (19, 20, 21, 3501)[t // 24]
        if t == 12:
            raw.episode_length_buf[::2] = env.max_episode_length - 1
        if t == 15:
            command.time_left[1] = 0
            counter = command.command_counter[1].item()
        previous = obs.clone()
        if args.play:
            actions = policy(obs.select("policy"))
            torch.testing.assert_close(actions, policy(obs), atol=0, rtol=0)
        else:
            actions = alg.act(obs)
            values = alg.transition.values.squeeze(-1).clone()
            if args.roa and alg.actor.use_velocity_estimation:
                saved = alg.transition.observations
                _, predicted = alg.actor.history_encoder(previous["policy"])
                actual = alg.actor.true_velocity(previous)
                torch.testing.assert_close(saved[VELOCITY], torch.where(saved[ESTIMATED], predicted, actual))
        assert actions.shape == (4, 10) and torch.isfinite(actions).all()
        obs, task, dones, extras = env.step(actions)
        done = dones.bool()
        assert task.isfinite().all()
        if audit:
            audit.check(raw)
        check_inputs(raw, obs, alg, args, materials)
        if not args.plain:
            check_history(previous, obs, done)
        if t == 12:
            assert extras["time_outs"][::2].all()
        if t == 15:
            assert command.command_counter[1].item() == counter + 1
            assert 3 <= command.time_left[1] <= 12
        endings += int(done.sum())
        timeouts += int(extras["time_outs"].sum())
        if args.play:
            continue
        info = alg.process_env_step(obs, task, dones, extras)
        mixed = task
        if args.roa and alg.student_rollout:
            students += 1
            assert not any(k.startswith("AMP/") for k in info)
            lengths.zero_()
        elif not args.plain:
            lengths.add_(1)
            ready = lengths >= 10
            torch.testing.assert_close(info["AMP/valid_windows"].bool(), ready)
            mixed = torch.where(ready, .3 * task + .7 * info["AMP/style_reward"], task)
            frames = obs["amp"].clone()
            if done.any():
                final = extras["final_obs"]["amp"]
                assert final[done].isfinite().all()
                frames[done] = final[done]
            n = int(ready.sum())
            torch.testing.assert_close(alg.replay.windows[count:count + n, -22:], frames[ready])
            count += n
            terminal += int((done & ready).sum())
            lengths[done] = 0
        if not args.plain:
            assert alg.replay.size == count
            torch.testing.assert_close(alg.replay.lengths, lengths.clamp_max(10))
        expected = mixed + alg.gamma * values * extras["time_outs"]
        torch.testing.assert_close(alg.storage.rewards[t % 24, :, 0], expected)
        if t % 24 == 23:
            max_error = max(max_error, check_rollout(alg, obs, args))
    steps = raw.sim.get_physics_step_count() - start
    assert steps == 384 and not alg.optimizer.state and runner.current_learning_iteration == 0
    assert all(p.grad is None and torch.equal(p, old) for p, old in zip(params, initial, strict=True))
    if args.play:
        assert alg.replay is alg.discriminator is alg.expert is None
    elif not args.plain:
        assert count > 0 and terminal >= 2 and not alg.disc_optimizer.state
    if not args.play and args.roa:
        assert students == 24
    return dict(
        control_steps=96, physics_steps=steps, updates=0, actor_only=args.play, velocity=args.velocity,
        observations=shapes, critic_width=alg.critic.obs_dim, replay_windows=count, terminal_windows=terminal,
        student_steps=students, max_log_error=max_error, endings=endings, timeouts=timeouts,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("Dwaq", "Roa"), required=True)
    parser.add_argument("--terrain", choices=("Flat", "Rough"), required=True)
    parser.add_argument("--physics", choices=("ovphysx", "newton_mjwarp"), required=True)
    parser.add_argument("--velocity", choices=("on", "off"), default="on")
    parser.add_argument("--rsi-probability", type=float, choices=(0., .5, 1.))
    parser.add_argument("--play", action="store_true")
    parser.add_argument("--plain", action="store_true", help="Run the standalone Rough regression")
    args = parser.parse_args()
    args.roa = args.kind == "Roa"
    args.mode = "leg"
    kind = args.kind if args.plain else "Amp-" + args.kind
    task = f"RobotLab-Isaac-Velocity-{args.terrain}-LW-leg-{kind}{'-Play' if args.play else ''}-v0"
    overrides = [] if args.physics == "ovphysx" else ["physics=newton_mjwarp"]
    expected = 0.
    if not args.plain:
        if args.roa:
            overrides.append(f"agent.use_velocity_estimation={str(args.velocity == 'on').lower()}")
        if args.play:
            overrides.extend(['agent.amp_rsi_path="/missing/rsi"', 'agent.amp_motion_files=["/missing/*.txt"]'])
        else:
            if args.rsi_probability is not None:
                overrides.append(f"agent.amp_rsi_probability={args.rsi_probability}")
            if args.rsi_probability == 0:
                overrides.append('agent.amp_rsi_path="/missing/rsi"')
            expected = .5 if args.rsi_probability is None else args.rsi_probability
            argv = amp_train_argv(task, [f"--task={task}", "--viz=none", *overrides])
            overrides = [item for item in argv if not item.startswith("--")]
    cfg, agent = resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=args.play, overrides=overrides)
    if hasattr(agent, "resolve_amp_policy"):
        agent.resolve_amp_policy()
    agent.validate()
    if not args.plain:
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
