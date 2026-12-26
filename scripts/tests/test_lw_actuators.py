# SPDX-License-Identifier: Apache-2.0

"""Measure LW actuator delay, signed effort bounds and speeds away from ground contact."""

import json

import torch

from isaaclab.actuators.newton import read_group_parameter, write_group_parameter

from robot_lab.assets.LW import lw_rated_joint_speeds
from scripts.tools.check_lw_asset import lw_scene, parser_for_asset


def check_limits(f):
    d = f.data
    speed = d.joint_vel_limits.torch.new_tensor([20.0] * 6 + [10.0] * 2 + [33.0] * 2)
    effort = speed.new_tensor([120.0] * 6 + [27.0] * 2 + [40.0] * 2)
    torch.testing.assert_close(d.joint_effort_limits.torch, effort.expand(10, 10))
    torch.testing.assert_close(d.joint_vel_limits.torch, speed.expand(10, 10))
    torch.testing.assert_close(d.joint_armature.torch, speed.new_full((10, 10), 0.01))
    torch.testing.assert_close(speed.new_tensor(lw_rated_joint_speeds(f.robot.cfg)), speed)
    return effort


def channel_response(f, sign, effort, expected_lags):
    d = f.data
    q = d.default_joint_pos.torch.clone()
    v = d.default_joint_vel.torch.clone()
    assert f.robot.is_fixed_base and q.shape == (10, 10)
    for _ in range(8):
        f.step()
    # A single joint per environment. Large errors exercise both torque bounds.
    q.diagonal()[:8].add_(sign * 3.0)
    v.diagonal()[8:].add_(sign * 120.0)
    f.commands.set_position_index(value=q)
    f.commands.set_velocity_index(value=v)
    applied, computed, speed = [], [], []
    for _ in range(8):
        f.step()
        applied.append(f.robot.actuators.applied_effort.torch.clone())
        computed.append(f.robot.actuators.computed_effort.torch.clone())
        speed.append(d.joint_vel.torch.clone())
    applied = torch.stack(applied)
    computed = torch.stack(computed)
    speed = torch.stack(speed)
    onset = (applied.diagonal(dim1=1, dim2=2).abs() > 1.0).int().argmax(0)
    i = torch.arange(10, device=f.sim.device)
    torch.testing.assert_close(onset, expected_lags)
    torch.testing.assert_close(applied[onset, i, i], sign * effort, atol=1e-3, rtol=1e-5)
    assert (sign * computed[onset, i, i] > effort).all()
    assert (sign * speed[onset, i, i] > 0.05).all()
    assert (applied.abs() <= effort + 1e-3).all()
    return onset.tolist()


def overspeed(f, physics):
    """Compare an excessive speed request with an external torque about the local wheel axle."""
    d = f.data
    f.reset()
    vel = d.default_joint_vel.torch.clone()
    vel[:, 8] = 90.0
    f.commands.set_velocity_index(value=vel)
    for _ in range(40):
        f.step()
    driven = d.joint_vel.torch[:, 8].abs().clone()
    f.reset()
    torque = torch.zeros((10, 1, 3), device=f.sim.device)
    torque[:, 0, 1] = 32.0
    f.robot.permanent_wrench_composer.add_forces_and_torques_index(torques=torque, body_ids=[9])
    samples = []
    for _ in range(45):
        f.step()
        samples.append(d.joint_vel.torch[:, 8].abs())
    external = torch.stack(samples).amax(0)
    for sample in (driven, external):
        assert torch.isfinite(sample).all() and sample.min() > 20.0, sample
        if physics == "ovphysx":
            assert sample.max() < 34.0, sample
        else:
            assert sample.min() > 40.0, sample
    assert driven.min() > 32.0
    return {"driven_rad_s": driven.max().item(), "external_peak_rad_s": external.max().item()}


def read_lags(f):
    groups = []
    for name in ("legs", "foots", "wheels"):
        group = read_group_parameter(f.robot.actuators, name, "delay", "delay_steps")
        cfg = f.robot.cfg.actuators[name]
        assert group.min() >= cfg.min_delay and group.max() <= cfg.max_delay
        assert (group == group[:, :1]).all()
        groups.append(group)
    return torch.cat(groups, dim=1).long()


def check_actuators(f, physics):
    effort = check_limits(f)
    lags = read_lags(f)
    assert (lags.amax(0) > lags.amin(0)).all()
    f.reset(torch.arange(0, 10, 2, device=f.sim.device))
    after = read_lags(f)
    assert torch.equal(lags[1::2], after[1::2])
    assert not torch.equal(lags[::2], after[::2])
    delays = []
    for sign in (1, -1):
        f.reset()
        delays.append(channel_response(f, sign, effort, read_lags(f).diagonal()))
    # Exercise the boundary delays even if the seeded sample omitted a value.
    f.reset()
    for name, cfg in f.robot.cfg.actuators.items():
        values = effort.new_tensor([0, 1, 3, cfg.max_delay], dtype=torch.int32).repeat(3)[:10]
        write_group_parameter(
            f.robot.actuators, name, "delay", "delay_steps", values=values[:, None].expand(-1, len(cfg.joint_names_expr))
        )
    fixed = channel_response(f, 1, effort, read_lags(f).diagonal())
    assert {0, 1, 3, f.robot.cfg.actuators["legs"].max_delay} <= set(fixed)
    return dict(
        sampled_lags=delays, boundary_lags=fixed, torque_caps=effort.tolist(),
        rated_speeds=lw_rated_joint_speeds(f.robot.cfg),
        soft_speed_buffer=f.data.soft_joint_vel_limits.torch[0].tolist(), **overspeed(f, physics)
    )


if __name__ == "__main__":
    args = parser_for_asset(__doc__).parse_args()
    with torch.inference_mode(), lw_scene(args.physics, args.mode, 10, fixed=True) as fixture:
        result = check_actuators(fixture, args.physics)
    print("PASS", json.dumps({**vars(args), **result}))
