# SPDX-License-Identifier: BSD-3-Clause
"""One headless RSL-RL integration check per process. No policy or optimizer updates."""

import argparse
import json

import warp as wp

wp.config.enable_backward = False

import gymnasium as gym
import torch
from isaaclab.app import launch_simulation
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import (
    configure_rsl_rl_env_cfg,
    create_rsl_rl_runner,
    wrap_rsl_rl_env,
)
from isaaclab_rl.entrypoints.common import close_env
from isaaclab_tasks.utils import resolve_task_config
from rsl_rl.runners import OnPolicyRunner

import robot_lab.tasks  # noqa: F401


def check_finite(*values):
    for value in values:
        assert torch.isfinite(value).all(), value.shape


@torch.inference_mode()
def collect(env, runner, *, play, check_observations, check_batch):
    alg = runner.alg
    storage = alg.storage
    assert isinstance(runner, OnPolicyRunner)
    assert storage.num_transitions_per_env == 24 and runner.current_learning_iteration == 0
    assert env.num_actions == 10 and env.unwrapped.action_manager.action_term_dim == [8, 2]
    assert not alg.optimizer.state
    params = [*alg.actor.parameters(), *alg.critic.parameters()]
    before = [p.clone() for p in params]
    inference = runner.get_inference_policy()
    obs = env.get_observations()
    shapes = {k: list(v.shape) for k, v in obs.items()}
    print("OBS", shapes)
    assert env.unwrapped.event_manager.get_term_cfg("randomize_actuator_delays").params["strategy"] == (
        "off" if play else "random"
    )
    if not play:
        alg.train_mode()
    timeouts = endings = 0
    start = env.unwrapped.sim.get_physics_step_count()
    for t in range(storage.num_transitions_per_env):
        check_observations(env, obs)
        check_finite(*obs.values())
        if t == 8:
            env.unwrapped.episode_length_buf[::2] = env.max_episode_length - 1
        if play or t == 0:
            deterministic = inference(obs)
            check_finite(deterministic)
            torch.testing.assert_close(deterministic, inference(obs), atol=0, rtol=0)
            assert deterministic.shape == (4, 10)
        # Collect the actual sampled actions even with a Play task to verify conditional log probabilities.
        actions = alg.act(obs)
        check_finite(actions)
        assert actions.shape == (4, 10)
        obs, reward, done, extras = env.step(actions)
        check_finite(reward, *obs.values())
        if t == 8:
            assert extras["time_outs"][::2].all()
        timeouts += extras["time_outs"].sum().item()
        endings += done.sum().item()
        alg.process_env_step(obs, reward, done, extras)
        torch.testing.assert_close(storage.dones[t, :, 0].bool(), done.bool())
    assert storage.step == 24 and env.unwrapped.sim.get_physics_step_count() - start == 96
    alg.compute_returns(obs)
    check_finite(storage.advantages, storage.returns, storage.values, storage.actions_log_prob)
    max_log_error = max_kl = 0.0
    samples = 0
    for batch in storage.mini_batch_generator(alg.num_mini_batches, alg.num_learning_epochs):
        check_batch(alg, batch)
        log_prob = alg.actor.get_output_log_prob(batch.actions)
        old = batch.old_actions_log_prob.squeeze(-1)
        kl = alg.actor.get_kl_divergence(batch.old_distribution_params, alg.actor.output_distribution_params)
        check_finite(log_prob, kl)
        torch.testing.assert_close(log_prob, old, rtol=0, atol=2e-4)
        torch.testing.assert_close(kl, torch.zeros_like(kl), rtol=0, atol=2e-5)
        max_log_error = max(max_log_error, (log_prob - old).abs().max().item())
        max_kl = max(max_kl, kl.abs().max().item())
        samples += len(log_prob)
    assert samples == 4 * 24 * alg.num_learning_epochs
    assert all(torch.equal(p, q) for p, q in zip(before, params))
    assert not alg.optimizer.state and not any(p.grad is not None for p in params)
    return dict(
        observations=shapes, algorithm=type(alg).__name__, control_steps=24, physics_steps=96,
        timeouts=timeouts, endings=endings, replay_samples=samples, max_log_error=max_log_error, max_kl=max_kl,
    )


def run(kind, check_observations, check_batch, argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terrain", choices=("Flat", "Rough"), required=True)
    parser.add_argument("--physics", choices=("ovphysx", "newton_mjwarp"), default="ovphysx")
    parser.add_argument("--play", action="store_true")
    args = parser.parse_args(argv)
    task = f"RobotLab-Isaac-Velocity-{args.terrain}-LW-{kind}{'-Play' if args.play else ''}-v0"
    overrides = [] if args.physics == "ovphysx" else ["physics=newton_mjwarp"]
    cfg, agent = resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=args.play, overrides=overrides)
    agent.validate()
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
            env = wrap_rsl_rl_env(raw, agent)
            runner = create_rsl_rl_runner(env, agent, inference=args.play)
            report = collect(env, runner, play=args.play, check_observations=check_observations, check_batch=check_batch)
        finally:
            close_env(raw)
    print("PASS", json.dumps(dict(task=task, physics=args.physics, seed=42, **report), sort_keys=True))


def check_ppo_obs(env, obs):
    assert obs["policy"].shape == obs["critic"].shape == (4, 410)


def check_ppo_batch(alg, batch):
    alg.actor(batch.observations, stochastic_output=True)
    check_finite(alg.critic(batch.observations))


if __name__ == "__main__":
    run("leg-normal-ppo", check_ppo_obs, check_ppo_batch)
