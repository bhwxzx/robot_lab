# SPDX-License-Identifier: Apache-2.0
"""One isolated LW Native inference smoke, with explicit reset probes and no checkpoint."""

import argparse
from collections import Counter
import json
import sys
from types import SimpleNamespace

import warp as wp

wp.config.enable_backward = False

import torch

from isaaclab.actuators.newton import read_group_parameter
from robot_lab.assets.LW import LW_BODY_NAMES, LW_USD_PATH
from robot_lab.tasks.manager_based.beyondmimic.mdp.symmetry import POLICY_TERMS, mirror_actions
from scripts.reinforcement_learning.rsl_rl.evaluation.native import open_environment
from scripts.tests.test_lw_beyondmimic_cfg import BACKENDS, TASKS, resolve

COUNT, STEPS, SEED = 4, 192, 42


def configure(kind, backend, fixed):
    task, cfg, agent = resolve(kind, backend)
    assert type(cfg.sim.physics).__name__ == BACKENDS[backend]
    cfg.sim.device = agent.device = "cuda:0"
    cfg.scene.num_envs = COUNT
    cfg.seed = agent.seed = SEED
    cfg.log_dir = None
    if fixed:
        cfg.observations.policy.enable_corruption = False
        motion = cfg.commands.motion
        motion.fixed_start = True
        motion.pose_range = {}
        motion.velocity_range = {}
        motion.joint_position_range = (0.0, 0.0)
        for name in ("physics_material", "add_joint_default_pos", "randomize_rigid_body_mass_base",
                     "randomize_rigid_body_mass_others", "base_com", "randomize_actuator_gains", "push_robot"):
            setattr(cfg.events, name, None)
        cfg.events.randomize_actuator_delays.params["strategy"] = "off"
    cfg.validate()
    return task, cfg, agent


def history(obs):
    assert obs["policy"].shape == (COUNT, 590) and obs["critic"].shape == (COUNT, 146)
    blocks = obs["policy"].split([width * 10 for _, width in POLICY_TERMS], dim=1)
    return {name: block.reshape(COUNT, 10, width) for (name, width), block in zip(POLICY_TERMS, blocks, strict=True)}


def check_history(obs, motion, reset, previous=None):
    frames = history(obs)
    for name, values in frames.items():
        torch.testing.assert_close(values[reset], values[reset, -1:].expand_as(values[reset]), rtol=0, atol=0)
        if previous is not None:
            torch.testing.assert_close(values[~reset, :-1], previous[name][~reset, 1:], rtol=0, atol=0)
    command = motion.command.clamp(-100, 100)
    torch.testing.assert_close(frames["command"][:, -1], command)
    torch.testing.assert_close(obs["critic"][:, :20], command)
    assert not frames["joint_pos"][:, :, -2:].any()
    assert not frames["actions"][reset].any()
    return {name: value.clone() for name, value in frames.items()}


def delays(robot):
    return torch.cat([read_group_parameter(robot.actuators, name, "delay", "delay_steps").clone()
                      for name in robot.cfg.actuators], dim=1)


def check_reset(motion, mask, fixed):
    data = motion.robot.data
    q = data.joint_pos.torch[mask]
    torch.testing.assert_close(data.joint_pos_target.torch[mask], q, rtol=0, atol=2e-5)
    assert not data.joint_vel_target.torch[mask].any() and not data.joint_effort_target.torch[mask].any()
    torch.testing.assert_close(data.joint_vel.torch[mask], motion.joint_vel[mask], rtol=0, atol=2e-5)
    if fixed:
        assert not motion.time_steps[mask].any()
        limits = data.soft_joint_pos_limits.torch[mask]
        expected = motion.joint_pos[mask].clamp(limits[..., 0], limits[..., 1])
        torch.testing.assert_close(q, expected, rtol=0, atol=2e-5)
        torch.testing.assert_close(motion.robot_anchor_pos_w[mask], motion.anchor_pos_w[mask], rtol=0, atol=2e-5)
        dot = (motion.robot_anchor_quat_w[mask] * motion.anchor_quat_w[mask]).sum(-1)
        torch.testing.assert_close(dot.abs(), torch.ones_like(dot), rtol=0, atol=2e-5)
        torch.testing.assert_close(motion.robot_anchor_lin_vel_w[mask], motion.anchor_lin_vel_w[mask], atol=2e-5, rtol=0)
        torch.testing.assert_close(motion.robot_anchor_ang_vel_w[mask], motion.anchor_ang_vel_w[mask], atol=2e-5, rtol=0)


def check_symmetry(alg, obs):
    sym = alg.symmetry
    assert sym.use_data_augmentation and sym.use_mirror_loss and sym.mirror_loss_coeff == 0.1
    actions = alg.actor(obs)
    assert actions.shape == (COUNT, 10)
    values = alg.critic(obs)
    assert values.shape == (COUNT, 1) and torch.isfinite(values).all()
    zeros = torch.zeros_like(values)
    batch = SimpleNamespace(observations=obs.clone(), actions=actions.clone(), values=values,
                            advantages=zeros, returns=zeros, old_actions_log_prob=zeros)
    sym.augment_batch(batch, COUNT)
    assert batch.observations.batch_size == (2 * COUNT,)
    torch.testing.assert_close(batch.actions[COUNT:], mirror_actions(actions))
    loss = sym.compute_loss(alg.actor, batch, COUNT)
    assert not loss.requires_grad and torch.isfinite(loss)
    return loss.item()


def check_contact_sensor(raw):
    assert raw.scene["robot"].cfg.spawn.usd_path == LW_USD_PATH
    sensor = raw.scene["contact_forces"]
    n = raw.num_envs
    assert sensor.data.net_normal_forces_w_history.torch.shape == (n, 4, 11, 3)
    matrix = sensor.data.normal_force_matrix_w_history
    if "thigh_shank_ground_contact" in raw.termination_manager.active_terms:
        assert matrix.torch.shape == (n, 4, 11, len(LW_BODY_NAMES), 3)
        assert {p.rsplit("/", 1)[1] for p in sensor.cfg.filter_prim_paths_expr} == set(LW_BODY_NAMES)
    else:
        assert matrix is None


@torch.inference_mode()
def rollout(env, runner, fixed):
    raw = env.unwrapped
    term = raw.termination_manager
    motion = raw.command_manager.get_term("motion")
    robot = motion.robot
    assert motion.motion.time_step_total == 170 and raw.step_dt == 0.02
    check_contact_sensor(raw)
    assert "omni.kit.app" not in sys.modules and not wp.config.enable_backward
    policy = runner.get_inference_policy(device=env.device)
    params = [*runner.alg.actor.parameters(), *runner.alg.critic.parameters()]
    weights = [param.clone() for param in params]
    obs = env.get_observations()
    all_rows = torch.ones(COUNT, dtype=torch.bool, device=env.device)
    previous = check_history(obs, motion, all_rows)
    check_reset(motion, all_rows, fixed)
    loss = check_symmetry(runner.alg, obs)
    initial = motion.time_steps.tolist()
    starts = set(initial)
    lags = delays(robot)
    seen_lags = set(lags.flatten().tolist())
    causes = Counter()
    resets = partial = clean_ends = 0
    first_step = raw.common_step_counter
    peak_effort = 0.0
    for index in range(STEPS):
        actions = policy(obs)
        if index == 2:
            raw.episode_length_buf[0] = env.max_episode_length - 1
        if index == 12:
            # Force the boundary independently of the random policy's ability to stay upright.
            motion.time_steps[1] = motion.motion.time_step_total - 1
            motion._refresh_relative_body_targets()
        before = motion.time_steps.clone()
        obs, reward, dones, extras = env.step(actions)
        policy.reset(dones)
        reset = dones.bool()
        assert raw.common_step_counter == first_step + index + 1
        assert torch.equal(reset, term.time_outs | term.terminated)
        assert torch.equal(extras["time_outs"], term.time_outs & ~term.terminated)
        assert torch.equal(term.get_term("motion_finished"), before == 169)
        if index == 2:
            assert term.get_term("time_out")[0] and reset[0] and not reset.all()
        if index == 12:
            assert term.get_term("motion_finished")[1] and term.time_outs[1] and reset[1]
        assert ((motion.time_steps >= 0) & (motion.time_steps < 170)).all()
        assert torch.equal(motion.time_steps[~reset], before[~reset] + 1)
        previous = check_history(obs, motion, reset, previous)
        if reset.any():
            check_reset(motion, reset, fixed)
            starts.update(motion.time_steps[reset].tolist())
            current = delays(robot)
            assert torch.equal(current[~reset], lags[~reset])
            seen_lags.update(current.flatten().tolist())
            lags = current
            resets += int(reset.sum())
            partial += int(not reset.all())
            for name in term.active_terms:
                causes[name] += int(term.get_term(name).sum())
            clean_ends += int((term.get_term("motion_finished") & ~term.terminated).sum())
        effort = robot.actuators.applied_effort.torch
        peak_effort = max(peak_effort, effort.abs().max().item())
        signals = (obs["policy"], obs["critic"], actions, reward, effort, motion.robot_joint_pos,
                   motion.robot_joint_vel, motion.robot_body_pos_w, motion.robot_body_quat_w,
                   motion.robot_body_lin_vel_w, motion.robot_body_ang_vel_w, *motion.metrics.values())
        assert torch.isfinite(torch.cat([value.reshape(-1) for value in signals])).all(), index
        print(json.dumps(dict(step=index, reference_before=before.tolist(), reference_after=motion.time_steps.tolist(),
                              reset=reset.tolist(), terminated=term.terminated.tolist(), timeout=term.time_outs.tolist(),
                              reward=reward.tolist(), peak_effort=effort.abs().amax(1).tolist()), allow_nan=False))
    assert partial > 0
    if fixed:
        assert starts == {0} and seen_lags == {0}
    else:
        assert len(starts) > 1 and len(seen_lags) > 1 and seen_lags <= set(range(4))
    assert not runner.alg.optimizer.state
    for param, original in zip(params, weights, strict=True):
        assert param.grad is None and torch.equal(param, original)
    return dict(num_envs=COUNT, steps=STEPS, seed=SEED, actor=590, critic=146, actions=10, mirror_loss=loss,
                initial_frames=initial, distinct_starts=len(starts), delays=sorted(seen_lags), causes=dict(causes),
                partial_reset_steps=partial, resets=resets, motion_end_without_failure=clean_ends, peak_effort=peak_effort,
                forced_time_out=[2, 0], forced_last_frame=[12, 1], motion_sha256=motion.motion.sha256, updates=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", required=True, choices=TASKS)
    parser.add_argument("--physics", required=True, choices=BACKENDS)
    parser.add_argument("--mode", required=True, choices=("fixed", "adaptive"))
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Assertion checks are required")
    fixed = args.mode == "fixed"
    task, cfg, agent = configure(args.kind, args.physics, fixed)
    with open_environment(task, cfg, agent) as (env, runner):
        results = rollout(env, runner, fixed)
    print("RESULT " + json.dumps(dict(task=task, **vars(args), **results), allow_nan=False))


if __name__ == "__main__":
    main()
