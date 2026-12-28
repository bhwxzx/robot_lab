# SPDX-License-Identifier: BSD-3-Clause
"""Default articulation parameters and post-startup per-shape materials, using CPU fixtures."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from isaaclab.managers import SceneEntityCfg

from robot_lab.assets.LW import LW_BODY_NAMES
from robot_lab.tasks.manager_based.locomotion.velocity.mdp import NominalRobotParameter
from robot_lab.tasks.manager_based.locomotion.velocity.mdp import roa_materials as materials


class DistilObservationTests(unittest.TestCase):
    def setUp(self):
        self.robot = SimpleNamespace(
            num_joints=3, device="cpu", actuators={}, body_names=list(LW_BODY_NAMES),
            data=SimpleNamespace(
                body_mass=SimpleNamespace(torch=torch.rand(2, 11)),
                body_inertia=SimpleNamespace(torch=torch.rand(2, 11, 9)),
            ),
        )
        event = SimpleNamespace(mode="startup")
        self.env = SimpleNamespace(
            scene={"robot": self.robot}, num_envs=2, device="cpu",
            event_manager=SimpleNamespace(get_term_cfg=lambda _: event),
        )

    def term(self, name):
        return NominalRobotParameter(SimpleNamespace(params={"parameter": name}), self.env)

    def test_nominal_mass_and_inertia_are_independent_of_startup(self):
        for name in ("mass", "inertia"):
            live = getattr(self.robot.data, "body_" + name).torch
            expected = live.flatten(1).clone()
            term = self.term(name)
            live.zero_()
            term(self.env, name).zero_()
            torch.testing.assert_close(term(self.env, name), expected)

    def test_explicit_gains_before_randomization_in_public_joint_order(self):
        groups = {"A": [2, 0], "B": [1]}
        values = torch.tensor([[1., 2., 3.], [4., 5., 6.]])

        def read(collection, name, parameter):
            return values[:, groups[name]] * (1 if parameter == "kp" else 0.1)

        with (
            patch("isaaclab.envs.mdp.events.actuator_gain_groups", return_value=groups),
            patch("isaaclab.envs.mdp.events.actuator_group_gains", side_effect=read),
        ):
            expected = values.clone()
            kp, kd = self.term("kp"), self.term("kd")
            values.fill_(0.0)
            torch.testing.assert_close(kp(self.env, "kp"), expected)
            torch.testing.assert_close(kd(self.env, "kd"), expected * 0.1)
            groups.pop("B")
            with self.assertRaisesRegex(ValueError, "Missing nominal"):
                self.term("kp")

    def test_full_material_order_probe_and_startup(self):
        self.env.sim = SimpleNamespace(backend_manager=SimpleNamespace())
        term = materials.RobotMaterials(SimpleNamespace(), self.env)
        expected = torch.arange(66).view(2, 33).float()
        with patch.object(materials, "_newton_materials", side_effect=[torch.zeros_like(expected), expected]) as read:
            self.assertFalse(term(self.env).any())
            self.env.observation_manager = object()
            term(self.env).zero_()
            term.reset(env_ids=torch.tensor([1]))
            torch.testing.assert_close(term(self.env), expected)
            self.assertEqual(read.call_count, 2)
            self.assertEqual(read.call_args.args[2], list(range(11)))
        self.robot.body_names.reverse()
        with self.assertRaisesRegex(ValueError, "link order"):
            materials.RobotMaterials(SimpleNamespace(), self.env)(self.env)

    def test_newton_single_friction_and_distinct_shape_ids(self):
        # Backend bodies and shapes are independently permuted.
        self.robot.map_body_ids_to_backend = lambda ids: list(reversed(ids))
        from newton import ShapeFlags

        self.robot.num_instances = 2
        mu = torch.rand(2, 11)
        restitution = torch.rand(2, 11)
        ids = 2 * torch.roll(torch.arange(11), shifts=3)
        flags = torch.full((2, 1, 22), int(ShapeFlags.VISIBLE), dtype=torch.int32)
        flags[:, :, ::2] = int(ShapeFlags.COLLIDE_SHAPES)
        shapes = [[i + 1, i] for i in ids.flip(0).tolist()]
        self.robot.root_view = SimpleNamespace(body_shapes=shapes, get_attribute=lambda key, model: flags)
        mu = mu.repeat_interleave(2, dim=1)
        restitution = restitution.repeat_interleave(2, dim=1)
        mu[:, 1::2] = restitution[:, 1::2] = torch.nan
        backend = SimpleNamespace(backend=SimpleNamespace(model=object()))
        with (
            patch("isaaclab_newton.envs.mdp.events.rigid_body_material_bindings",
                  return_value=(mu, restitution, torch.arange(22))),
            patch.object(materials.wp, "to_torch", side_effect=lambda x: x),
        ):
            observed = materials._newton_materials(self.robot, backend, list(range(11)))
            expected = torch.stack((mu[:, ids], mu[:, ids], restitution[:, ids]), dim=-1)
            torch.testing.assert_close(observed, expected.flatten(1))
            shapes[0] = shapes[1]
            with self.assertRaisesRegex(ValueError, "distinct"):
                materials._newton_materials(self.robot, backend, list(range(11)))

    def test_wrong_startup_mode_is_not_cached(self):
        self.env.sim = SimpleNamespace(backend_manager=SimpleNamespace())
        self.env.event_manager.get_term_cfg("randomize_rigid_body_material").mode = "reset"
        self.env.observation_manager = object()
        cfg = SceneEntityCfg("robot")
        with patch.object(materials, "_newton_materials", return_value=torch.zeros(2, 33)):
            with self.assertRaisesRegex(ValueError, "startup"):
                materials.RobotMaterials(SimpleNamespace(), self.env)(self.env, cfg)


if __name__ == "__main__":
    unittest.main()
