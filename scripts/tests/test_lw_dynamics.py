# SPDX-License-Identifier: Apache-2.0

"""Check LW kinematics, gravity, inertia and partial resets in one GPU process."""

import json
from itertools import combinations

import torch

from scripts.tools.check_lw_asset import DT, lw_scene, parser_for_asset
from robot_lab.assets.LW import LW_BODY_NAMES


def check_colliders(f):
    """Count real collision shapes after cloning. The flat ground has one extra shape."""
    manager = f.sim.backend_manager
    n = f.scene.num_envs
    if type(manager).__name__ == "OvPhysxManager":
        from ovphysx.types import SimObjectType

        for kind, expected in (("SHAPE", 11 * n + 1), ("ARTICULATION_LINK", 11 * n), ("ARTICULATION_JOINT", 10 * n)):
            with manager.backend.physx.query(getattr(SimObjectType, kind)).wait() as result:
                assert result.metadata.total_prim_count == expected, kind
    else:
        from newton import ShapeFlags

        model = manager.backend.model
        shape_bodies = model.shape_body.numpy()
        colliders = model.shape_flags.numpy() & int(ShapeFlags.COLLIDE_SHAPES) != 0
        assert sorted(shape_bodies[colliders].tolist()) == [-1, *range(11 * n)]
        (builder,) = [b for path, b in manager.get_clone_source_builders().items() if path.endswith("/Robot")]
        bodies = [builder.body_label[b].split("/")[-1] for b in builder.shape_body]
        actual = {frozenset((bodies[a], bodies[b])) for a, b in builder.shape_collision_filter_pairs}
        expected = {frozenset(pair) for pair in combinations(LW_BODY_NAMES, 2) if set(pair) & set(LW_BODY_NAMES[1:7])}
        assert actual == expected, actual ^ expected
    return 11 * n


def check_dynamics(f):
    count = check_colliders(f)
    d = f.data
    device = f.sim.device
    mass = d.body_mass.torch
    assert mass.shape == (4, 11) and (mass > 0).all()
    torch.testing.assert_close(mass.sum(1), mass.new_full((4,), 27.109386), atol=2e-5, rtol=0)
    inertia = d.body_inertia.torch.reshape(4, 11, 3, 3)
    torch.testing.assert_close(inertia, inertia.transpose(-1, -2), atol=1e-6, rtol=1e-5)
    assert (torch.linalg.eigvalsh(inertia) > 0).all()
    xyz = d.body_link_pos_w.torch - f.scene.env_origins[:, None, :]
    # Link origins from the LW kinematic chain at the two unrandomized poses.
    foot, wheel = (
        ((-0.047483, 0.095125), (-0.106541, 0.615938))
        if f.mode == "leg" else ((-0.065717, 0.676427), (0.038477, 0.162737))
    )
    for index, (x, z), offset in ((7, foot, 0.210), (9, wheel, 0.258)):
        expected = xyz.new_tensor([[x, -offset, z], [x, offset, z]])
        torch.testing.assert_close(xyz[:, index:index + 2], expected.expand(4, 2, 3), atol=2e-5, rtol=0)
    torch.testing.assert_close(d.joint_pos.torch, d.default_joint_pos.torch, atol=1e-5, rtol=0)
    for _ in range(3):
        f.step()
    vz = d.root_link_vel_w.torch[:, 2]
    torch.testing.assert_close(vz, torch.full_like(vz, -9.81 * DT * 3), rtol=0.02, atol=0.001)
    assert f.sensor.data.net_forces_w.torch.abs().max() < 1.0
    f.drive(1)
    for _ in range(43):
        f.step()
    before = d.root_link_pose_w.torch.clone()
    previous_q = d.joint_pos.torch.clone()
    reset = torch.tensor([0, 2], device=device)
    keep = torch.tensor([1, 3], device=device)
    f.reset(reset)
    torch.testing.assert_close(d.root_link_pose_w.torch[keep], before[keep], atol=2e-5, rtol=0)
    torch.testing.assert_close(d.joint_pos.torch[keep], previous_q[keep], atol=2e-5, rtol=0)
    torch.testing.assert_close(d.joint_pos.torch[reset], d.default_joint_pos.torch[reset], atol=2e-5, rtol=0)
    assert (d.root_link_pos_w.torch[reset, 2] - before[reset, 2]).min() > 0.01
    for _ in range(7):
        f.step()
        assert f.robot.actuators.applied_effort.torch[reset].abs().max() < 0.01
    assert torch.isfinite(d.body_link_pose_w.torch).all()
    return dict(mass_kg=mass[0].sum().item(), fk=xyz[0].tolist(), reset_ids=reset.tolist(), colliders=count)


if __name__ == "__main__":
    args = parser_for_asset(__doc__).parse_args()
    with torch.inference_mode(), lw_scene(args.physics, args.mode, 4) as fixture:
        result = check_dynamics(fixture)
    print("PASS", json.dumps({**vars(args), **result}))
