# SPDX-License-Identifier: BSD-3-Clause
"""One native LW PPO or distillation rollout, without training or loading files."""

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
from rsl_rl.algorithms import Distillation, PPO
from rsl_rl.runners import DistillationRunner

import robot_lab.tasks  # noqa: F401
from robot_lab.assets.LW import LW_BODY_NAMES, LW_JOINT_NAMES


def material_reference(env, backend):
    """Read each of the 11 colliders independently by name, bypassing the observation term."""
    asset = env.scene["robot"]
    manager = env.sim.backend_manager
    columns = []
    for name in LW_BODY_NAMES:
        if backend == "ovphysx":
            from isaaclab_ov.sim.views import OvPhysxView
            from isaaclab_ov.tensor_types import RIGID_BODY_SHAPE_FRICTION_AND_RESTITUTION as attr

            from robot_lab.tasks.manager_based.locomotion.velocity.mdp.foot_rewards import foot_link_paths

            first = env.scene.env_prim_paths[0]
            (link,) = foot_link_paths(env, asset, [asset.body_names.index(name)])
            paths = [root + link.removeprefix(first) for root in env.scene.env_prim_paths]
            view = OvPhysxView(manager.get_physx_instance(), prim_paths=paths, device=asset.device)
            rows = view.binding_for(attr).prim_paths
            values = wp.to_torch(view.get_attribute(attr))
            columns.append(values[[rows.index(p) for p in paths], 0].to(asset.device))
        else:
            view = asset.root_view
            model = manager.backend.model
            from newton import ShapeFlags

            flags = wp.to_torch(view.get_attribute("shape_flags", model))[0, 0]
            body = asset.backend_body_names.index(name)
            shape, = [i for i in view.body_shapes[body] if int(flags[i]) & int(ShapeFlags.COLLIDE_SHAPES)]
            mu = wp.to_torch(view.get_attribute("shape_material_mu", model))[:, 0, shape]
            bounce = wp.to_torch(view.get_attribute("shape_material_restitution", model))[:, 0, shape]
            columns.append(torch.stack((mu, mu, bounce), dim=-1))
    result = torch.cat(columns, dim=1)
    assert result.std(0).max() > 0
    return result


def check_teacher(raw, obs, name, materials, width, mode):
    robot = raw.scene["robot"]
    values = obs[name]
    assert values.shape == (4, width + 217)
    parts = values[:, width:].split([3, 10, 10, 6, 11, 99, 10, 10, 10, 3, 6, 33, 6], dim=1)
    link = "foot" if mode == "leg" else "wheel"
    names = [f"{side}_{link}_link" for side in ("right", "left")]
    ids = [robot.body_names.index(n) for n in names]
    sensor = raw.scene.sensors["contact_forces"]
    sensor_ids, resolved = sensor.find_sensors(names, preserve_order=True)
    assert list(resolved) == names
    data = robot.data
    torch.testing.assert_close(parts[0], data.root_lin_vel_b.torch.clamp(-100, 100))
    torch.testing.assert_close(parts[1], robot.actuators.applied_effort.torch)
    torch.testing.assert_close(parts[2], data.joint_acc.torch)
    torch.testing.assert_close(parts[3], data.body_com_lin_vel_w.torch[:, ids].flatten(1))
    assert (parts[4] > 0).all()
    torch.testing.assert_close(parts[4], parts[4][:1].expand_as(parts[4]))
    torch.testing.assert_close(parts[5], parts[5][:1].expand_as(parts[5]))
    torch.testing.assert_close(parts[6], data.default_joint_pos.torch)
    for index, attr in ((7, "stiffness"), (8, "damping")):
        for group in robot.cfg.actuators.values():
            cols = [robot.joint_names.index(joint) for joint in group.joint_names_expr]
            torch.testing.assert_close(
                parts[index][:, cols], torch.full_like(parts[index][:, cols], getattr(group, attr))
            )
    torch.testing.assert_close(parts[9], data.root_link_pos_w.torch)
    torch.testing.assert_close(parts[10], data.root_com_vel_w.torch)
    torch.testing.assert_close(parts[11], materials)
    torch.testing.assert_close(parts[12], sensor.data.net_normal_forces_w.torch[:, sensor_ids].flatten(1))


def check_history(previous, current, ended, width):
    sizes = [30, 30, 30, 100, 100, 100] + ([20] if width == 41 else [])
    for before, after in zip(previous.split(sizes, 1), current.split(sizes, 1), strict=True):
        before, after = before.view(4, 10, -1), after.view(4, 10, -1)
        torch.testing.assert_close(after[~ended, :-1], before[~ended, 1:])
        fresh = after[ended]
        torch.testing.assert_close(fresh, fresh[:, -1:].expand_as(fresh))


@torch.inference_mode()
def collect(env, runner, args):
    raw, alg = env.unwrapped, runner.alg
    student = args.stage == "student"
    width = 41 if args.mode == "leg" else 39
    assert tuple(raw.scene["robot"].joint_names) == LW_JOINT_NAMES
    assert tuple(raw.scene["robot"].body_names) == LW_BODY_NAMES
    assert raw.action_manager.action_term_dim == [8, 2] and env.num_actions == 10
    assert raw.event_manager.get_term_cfg("randomize_actuator_delays").params["strategy"] == (
        "off" if args.play else "random"
    )
    assert isinstance(alg, Distillation if student else PPO)
    assert isinstance(runner, DistillationRunner) == student
    assert len(raw.reward_manager.active_terms) == (0 if student else (26 if args.mode == "leg" else 25))
    if student:
        # Synthetic teacher with the same state layout as a PPO actor. CPU tests round-trip a real PPO runner.
        assert not alg.load({"actor_state_dict": alg.teacher.state_dict()}, None, strict=True)
        assert alg.teacher_loaded
    models = (alg.student, alg.teacher) if student else (alg.actor, alg.critic)
    snapshots = [{k: v.clone() for k, v in m.state_dict().items()} for m in models]
    if args.play:
        policy = runner.get_inference_policy()
    else:
        alg.train_mode()
    if student:
        assert not alg.teacher.training
    obs = env.get_observations()
    shapes = {k: list(v.shape) for k, v in obs.items()}
    print("OBS", shapes)
    materials = material_reference(raw, args.physics)
    start = raw.sim.get_physics_step_count()
    counts = {key: 0 for key in raw.termination_manager.active_terms}
    max_force = 0.0
    for t in range(24):
        assert all(torch.isfinite(v).all() for v in obs.values())
        assert obs["policy"].shape == (4, width * 10 if student else width + 217)
        check_teacher(raw, obs, "teacher" if student else "critic", materials, width, args.mode)
        if not student:
            check_teacher(raw, obs, "policy", materials, width, args.mode)
            if args.play:
                torch.testing.assert_close(obs["critic"], obs["policy"])
        previous = obs["policy"].clone()
        if t == 8:
            raw.episode_length_buf[::2] = env.max_episode_length - 1
        if args.play:
            actions = policy(obs.select("policy"))
            torch.testing.assert_close(actions, policy(obs), atol=0, rtol=0)
        else:
            actions = alg.act(obs)
            if student:
                labels = alg.teacher(obs.select("teacher"))
                torch.testing.assert_close(alg.transition.privileged_actions, labels)
        assert actions.shape == (4, 10) and torch.isfinite(actions).all()
        obs, rewards, done, extras = env.step(actions)
        assert torch.isfinite(rewards).all()
        ended = done.bool()
        torch.testing.assert_close(ended, raw.reset_time_outs | raw.reset_terminated)
        torch.testing.assert_close(extras["time_outs"], raw.reset_time_outs & ~raw.reset_terminated)
        if t == 8:
            assert raw.reset_time_outs[::2].all() and not raw.reset_time_outs[1::2].any()
        if student:
            assert not rewards.any()
            check_history(previous, obs["policy"], ended, width)
        for key in counts:
            counts[key] += int(raw.termination_manager.get_term(key).sum())
        force = raw.scene.sensors["contact_forces"].data.net_normal_forces_w.torch
        max_force = max(max_force, force.norm(dim=-1).max().item())
        if not args.play:
            alg.process_env_step(obs, rewards, done, extras)
            torch.testing.assert_close(alg.storage.observations["policy"][t], previous)
            torch.testing.assert_close(alg.storage.dones[t, :, 0].bool(), ended)
            if student:
                torch.testing.assert_close(alg.storage.privileged_actions[t], labels)
    check_teacher(raw, obs, "teacher" if student else "critic", materials, width, args.mode)
    torch.testing.assert_close(material_reference(raw, args.physics), materials)
    mse = None
    if not args.play:
        assert alg.storage.step == 24
        alg.compute_returns(obs)
        if student:
            losses = []
            for batch in alg.storage.generator():
                torch.testing.assert_close(alg.teacher(batch.observations), batch.privileged_actions)
                losses.append(alg.loss_fn(alg.student(batch.observations), batch.privileged_actions))
            assert len(losses) == 24 and torch.isfinite(torch.stack(losses)).all()
            mse = torch.stack(losses).mean().item()
        else:
            assert torch.isfinite(alg.storage.returns).all() and torch.isfinite(alg.storage.advantages).all()
    for model, snapshot in zip(models, snapshots, strict=True):
        assert all(torch.equal(snapshot[k], v) for k, v in model.state_dict().items())
        assert all(p.grad is None for p in model.parameters())
    assert not alg.optimizer.state and runner.current_learning_iteration == 0
    steps = raw.sim.get_physics_step_count() - start
    assert steps == 96 and max_force > 0
    return dict(observations=shapes, terminations=counts, control_steps=24, physics_steps=steps,
                max_contact_force=max_force, mse=mse, material_channels=materials.shape[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("leg", "wheel"), required=True)
    parser.add_argument("--stage", choices=("teacher", "student"), required=True)
    parser.add_argument("--physics", choices=("ovphysx", "newton_mjwarp"), default="ovphysx")
    parser.add_argument("--play", action="store_true")
    args = parser.parse_args()
    task = f"RobotLab-Isaac-Velocity-Rough-LW-{args.mode}-{args.stage}{'-Play' if args.play else ''}-v0"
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
