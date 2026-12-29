# SPDX-License-Identifier: BSD-3-Clause
"""One native LW ROA case per process, no checkpoint, learning loop or optimizer steps."""

import argparse
import json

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
from robot_lab.assets.LW import LW_JOINT_NAMES
from robot_lab.rl.runners.roa_runner import RoaRunner
from robot_lab.rl.storage.roa_storage import ESTIMATED, VELOCITY


def material_reference(env, args):
    """Independently read one side at a time, indexing by path or backend body name."""
    robot = env.scene["robot"]
    manager = env.sim.backend_manager
    side_values = []
    for side in ("right", "left"):
        name = f"{side}_{'foot' if args.mode == 'leg' else 'wheel'}_link"
        if args.physics == "ovphysx":
            from isaaclab_ov.sim.views import OvPhysxView
            from isaaclab_ov.tensor_types import RIGID_BODY_SHAPE_FRICTION_AND_RESTITUTION as attr

            from robot_lab.tasks.manager_based.locomotion.velocity.mdp.foot_rewards import foot_link_paths

            first = env.scene.env_prim_paths[0]
            (link,) = foot_link_paths(env, robot, [robot.body_names.index(name)])
            paths = [root + link.removeprefix(first) for root in env.scene.env_prim_paths]
            view = OvPhysxView(manager.get_physx_instance(), prim_paths=paths, device=robot.device)
            actual = view.binding_for(attr).prim_paths
            raw = wp.to_torch(view.get_attribute(attr))
            side_values.append(raw[[actual.index(path) for path in paths], 0].to(robot.device))
        else:
            model = manager.backend.model
            view = robot.root_view
            body = robot.backend_body_names.index(name)
            from newton import ShapeFlags

            flags = wp.to_torch(view.get_attribute("shape_flags", model))[0, 0]
            shape, = [i for i in view.body_shapes[body] if int(flags[i]) & int(ShapeFlags.COLLIDE_SHAPES)]
            mu = wp.to_torch(view.get_attribute("shape_material_mu", model))[:, 0, shape]
            bounce = wp.to_torch(view.get_attribute("shape_material_restitution", model))[:, 0, shape]
            side_values.append(torch.stack((mu, mu, bounce), -1))
    values = torch.cat(side_values, dim=-1)
    assert values.std(0).max() > 0
    assert (values[:, 1::3] <= values[:, ::3]).all()
    return values


def check_observations(env, obs, materials, width, priv_size):
    robot = env.scene["robot"]
    assert obs["policy"].shape == (4, 10 * width)
    torch.testing.assert_close(obs["policy"][:, -width:][:, 29:39], env.action_manager.action)
    priv = obs["privileged"]
    assert priv.shape == (4, priv_size)
    assert obs["critic"].shape == (4, width + 3 + priv_size)
    for value in obs.values():
        assert torch.isfinite(value).all()
    torch.testing.assert_close(obs["critic"][:, width + 3 :], priv)
    velocity = robot.data.root_lin_vel_b.torch
    torch.testing.assert_close(obs["critic"][:, width : width + 3], velocity.clamp(-100, 100) * 2)
    base = robot.body_names.index("base_link")
    torch.testing.assert_close(priv[:, 0], robot.data.body_mass.torch[:, base] * 0.1)
    torch.testing.assert_close(priv[:, 1:7], materials)
    torch.testing.assert_close(priv[:, 27:30], robot.data.body_com_pose_b.torch[:, base, :3])
    for name, ids in actuator_gain_groups(robot.actuators).items():
        for start, key in ((7, "kp"), (17, "kd")):
            gain = actuator_group_gains(robot.actuators, name, key)
            torch.testing.assert_close(priv[:, start : start + 10][:, ids], gain.clamp(-100, 100) * 0.01)


def replay(alg):
    storage = alg.storage
    stats = alg.rollout_stats()
    assert stats["VelocityCurriculum/sample_count"] == 96
    assert stats["VelocityCurriculum/estimated_fraction"] == alg.estimated_probability
    mode = "student" if alg.student_rollout else "teacher"
    assert stats[f"VelocityDiagnostics/{mode}/sample_count"] == 96
    assert all(torch.isfinite(torch.tensor(v)) for v in stats.values())
    max_error = max_kl = samples = 0
    for batch in storage.mini_batch_generator(alg.num_mini_batches, alg.num_learning_epochs):
        original = len(batch.observations)
        if alg.student_rollout:
            losses = alg.student_losses(batch.observations)
            alg.actor(batch.observations, stochastic_output=True)
            kl = alg.actor.get_kl_divergence(batch.old_distribution_params, alg.actor.output_distribution_params)
        else:
            losses, kl = alg.teacher_losses(batch)
            if alg.symmetry:
                assert len(batch.observations) == 2 * original and "symmetry" in losses
                vel = batch.observations[VELOCITY]
                torch.testing.assert_close(vel[original:, 1], -vel[:original, 1])
                mask = batch.observations[ESTIMATED]
                assert torch.equal(mask[:original], mask[original:])
        assert all(torch.isfinite(v) for v in losses.values())
        log_prob = alg.actor.get_output_log_prob(batch.actions)[:original]
        old = batch.old_actions_log_prob[:original].squeeze(-1)
        torch.testing.assert_close(log_prob, old, rtol=0, atol=2e-4)
        torch.testing.assert_close(kl, torch.zeros_like(kl), rtol=0, atol=2e-5)
        max_error = max(max_error, (log_prob - old).abs().max().item())
        max_kl = max(max_kl, kl.abs().max().item())
        samples += original
    assert samples == 480
    storage.clear()
    return dict(replay_samples=samples, max_log_error=max_error, max_kl=max_kl,
                estimated_fraction=stats["VelocityCurriculum/estimated_fraction"])


@torch.inference_mode()
def collect(env, runner, args):
    raw = env.unwrapped
    alg = runner.alg
    assert isinstance(runner, RoaRunner) and runner.current_learning_iteration == 0
    assert bool(alg.symmetry) == (args.mode == "leg" and args.terrain == "Flat")
    assert tuple(raw.scene["robot"].joint_names) == LW_JOINT_NAMES
    assert env.num_actions == 10 and raw.action_manager.action_term_dim == [8, 2]
    assert raw.event_manager.get_term_cfg("randomize_actuator_delays").params["strategy"] == (
        "off" if args.play else "random"
    )
    params = [*alg.actor.parameters(), *alg.critic.parameters()]
    before = [p.clone() for p in params]
    policy = runner.get_inference_policy()
    obs = env.get_observations()
    shapes = {k: list(v.shape) for k, v in obs.items()}
    print("OBS", shapes)
    width = 41 if args.mode == "leg" else 39
    priv_size = 223 if args.mode == "leg" and args.terrain == "Rough" else 30
    materials = material_reference(raw, args)
    print("SUPPORT MATERIALS", materials.tolist())
    manager = raw.termination_manager
    contact = manager.get_term_cfg("illegal_contact")
    print("CONTACT TERM", contact.func.__module__, contact.params)
    segments = {}
    for index, controller in enumerate(("play",) if args.play else ("student", "teacher")):
        alg.counter = index  # Probe both paths without calling update().
        start = raw.sim.get_physics_step_count()
        endings = timeouts = simultaneous = 0
        active_terms = {key: 0 for key in manager.active_terms}
        for t in range(24):
            check_observations(raw, obs, materials, width, priv_size)
            history = obs["policy"].clone()
            if t == 8:
                raw.episode_length_buf[::2] = env.max_episode_length - 1
            if args.play:
                actions = policy(obs.select("policy"))
                torch.testing.assert_close(policy(obs), actions, atol=0, rtol=0)
            else:
                actions = alg.act(obs)
            assert actions.shape == (4, 10) and torch.isfinite(actions).all()
            obs, reward, done, extras = env.step(actions)
            assert torch.isfinite(reward).all()
            ended = done.bool()
            # The wrapper bootstraps only timeouts that do not also end in a task termination.
            torch.testing.assert_close(ended, raw.reset_time_outs | raw.reset_terminated)
            torch.testing.assert_close(extras["time_outs"], raw.reset_time_outs & ~raw.reset_terminated)
            if t == 8:
                assert raw.reset_time_outs[::2].all() and ended[::2].all()
            simultaneous += (raw.reset_time_outs & raw.reset_terminated).sum().item()
            for key in active_terms:
                active_terms[key] += int(manager.get_term(key).sum())
            torch.testing.assert_close(obs["policy"][~ended, :-width], history[~ended, width:])
            fresh = obs["policy"].unflatten(1, (10, width))[ended]
            torch.testing.assert_close(fresh, fresh[:, -1:].expand_as(fresh))
            timeouts += extras["time_outs"].sum().item()
            endings += done.sum().item()
            if not args.play:
                alg.process_env_step(obs, reward, done, extras)
                torch.testing.assert_close(alg.storage.observations["policy"][t], history)
                assert torch.equal(alg.storage.dones[t, :, 0].bool(), ended)
        report = {}
        if not args.play:
            assert alg.storage.step == 24
            alg.compute_returns(obs)
            assert torch.isfinite(alg.storage.returns).all() and torch.isfinite(alg.storage.advantages).all()
            report = replay(alg)
        steps = raw.sim.get_physics_step_count() - start
        assert steps == 96
        segments[controller] = dict(
            control_steps=24, physics_steps=steps, endings=endings, timeouts=timeouts,
            simultaneous=simultaneous, termination_counts=active_terms, **report,
        )
    check_observations(raw, obs, materials, width, priv_size)
    torch.testing.assert_close(material_reference(raw, args), materials)
    assert all(torch.equal(p, q) and p.grad is None for p, q in zip(params, before, strict=True))
    assert not alg.optimizer.state and not alg.history_optimizer.state
    return dict(segments=segments, observations=shapes, mirrored=bool(alg.symmetry))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("leg", "wheel"), required=True)
    parser.add_argument("--terrain", choices=("Flat", "Rough"), required=True)
    parser.add_argument("--physics", choices=("ovphysx", "newton_mjwarp"), default="ovphysx")
    parser.add_argument("--play", action="store_true")
    args = parser.parse_args()
    task = f"RobotLab-Isaac-Velocity-{args.terrain}-LW-{args.mode}-Roa{'-Play' if args.play else ''}-v0"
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
            report = collect(env, runner, args)
        finally:
            close_env(raw)
    print("PASS", json.dumps(dict(task=task, physics=args.physics, seed=42, **report), sort_keys=True))


if __name__ == "__main__":
    main()
