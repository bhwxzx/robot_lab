# SPDX-License-Identifier: Apache-2.0

"""Check LW ground contacts and wheel response with no policy or randomization of the scene."""

import json

import torch

from isaaclab.actuators.newton import read_group_parameter, write_group_parameter

from scripts.tools.check_lw_asset import lw_scene, parser_for_asset


def check_contacts(f):
    support = f.support_indices()
    d = f.data
    ns = f.sensor_names
    excluded = [i for i in range(11) if i not in support]
    normal_z, friction, contact_time, air_time, slip, motion = [], [], [], [], [], []
    # Matched delays keep the landing transient independent of the direction test.
    if f.mode == "wheel":
        for name in f.robot.actuators:
            lags = read_group_parameter(f.robot.actuators, name, "delay", "delay_steps")
            write_group_parameter(f.robot.actuators, name, "delay", "delay_steps", values=torch.ones_like(lags))
        vel = d.default_joint_vel.torch.clone()
        vel[:2, 8:] = vel.new_tensor([[5.0, -5.0], [-5.0, 5.0]])
    for step in range(72):
        if f.mode == "wheel" and step == 40:
            assert (normal_z[-1][:, support] > 1.0).all(), normal_z[-1][:, support]
            f.commands.set_velocity_index(value=vel)
        f.step()
        c = f.sensor.data
        n, t = c.net_normal_forces_w.torch, c.net_friction_forces_w.torch
        total = c.net_forces_w.torch
        if step in (0, 35, 71):
            torch.testing.assert_close(total, n + t, atol=1e-3, rtol=1e-4)
            history = c.net_normal_forces_w_history.torch
            assert history.shape == (3, 4, 11, 3)
            torch.testing.assert_close(history[:, 0], n)
            if step:
                torch.testing.assert_close(history[:, 1, :, 2], normal_z[-1])
        normal_z.append(n[..., 2].clone())
        friction.append(t.norm(dim=-1))
        air_time.append(c.current_air_time.torch.clone())
        contact_time.append(c.current_contact_time.torch.clone())
        if f.mode == "wheel":
            # Approximate tangent speed at the point immediately below the wheel origin on flat ground.
            v = d.body_link_lin_vel_w.torch[:, 9:11, 0]
            spin = d.body_link_ang_vel_w.torch[:, 9:11, 1]
            height = d.body_link_pos_w.torch[:, 9:11, 2]
            slip.append((v - spin * height).abs())
            motion.append(v.clone())
    z = torch.stack(normal_z)
    tangent = torch.stack(friction)
    assert torch.isfinite(z).all() and torch.isfinite(tangent).all()
    assert z[:3].abs().max() < 1.0 and tangent[:3].max() < 1.0
    assert z[:, :, excluded].abs().max() < 1.0
    assert z[:, :, support].amax(0).min() > 10.0
    assert tangent[:, :, support].max() > 0.1
    assert torch.stack(air_time)[:4, :, support].amax(0).min() > 0
    assert torch.stack(contact_time)[:, :, support].amax(0).min() > 0
    report = dict(
        sensor_order=ns, support=[ns[i] for i in support], peak_normal_z=z.max().item(),
        peak_friction=tangent.max().item(), mean_support_z=z[30:, 2, support].sum(-1).mean().item(),
    )
    if f.mode == "wheel":
        vx = torch.stack(motion)[46:].mean((0, 2))
        spin = d.joint_vel.torch[:, 8:10]
        print("Wheel response", vx.tolist(), spin.tolist())
        assert (spin[0, 0] - spin[0, 1]) > 1.0 and (spin[1, 0] - spin[1, 1]) < -1.0, spin
        loaded = z[:, :, support] > 10.0
        slip_speed = torch.stack(slip)[loaded]
        report.update(
            wheel_vx=vx.tolist(), mean_abs_slip=slip_speed.mean().item(), peak_abs_slip=slip_speed.max().item()
        )
        assert torch.isfinite(slip_speed).all()
        assert (vx[0] - vx[2]) * (vx[1] - vx[2]) < 0 and (vx[0] - vx[1]).abs() > 0.1, vx
    f.reset()
    f.step()
    assert f.sensor.data.net_normal_forces_w_history.torch.abs().max() < 1.0
    assert f.sensor.data.current_contact_time.torch.max() == 0.0
    return report


if __name__ == "__main__":
    args = parser_for_asset(__doc__).parse_args()
    with torch.inference_mode(), lw_scene(args.physics, args.mode, 3) as fixture:
        result = check_contacts(fixture)
    print("PASS", json.dumps({**vars(args), **result}))
