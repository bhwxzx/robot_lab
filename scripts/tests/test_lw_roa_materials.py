# SPDX-License-Identifier: BSD-3-Clause
"""Material selection tests without a simulator or mutation of an asset."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import warp as wp
from newton import ShapeFlags

from robot_lab.assets.LW import lw_body_path
from robot_lab.sim.lw_materials import RandomizeLWMaterial, collision_indices
from robot_lab.tasks.manager_based.locomotion.velocity.mdp import roa_materials as materials


class NewtonMaterialTests(unittest.TestCase):
    @staticmethod
    def fixture(visible):
        collision = int(ShapeFlags.COLLIDE_SHAPES)
        visual = int(ShapeFlags.VISIBLE)
        # The model orders B before A. Public and backend link orders also differ.
        layout = [visual, collision, collision | visual, visual] if visible else [collision, collision]
        flags = torch.tensor(layout, dtype=torch.int32).repeat(2, 1, 1)
        shapes = [[0, 1], [3, 2]] if visible else [[0], [1]]
        view = SimpleNamespace(body_shapes=shapes, get_attribute=lambda name, model: wp.from_torch(flags))
        asset = SimpleNamespace(root_view=view, num_instances=2, map_body_ids_to_backend=lambda ids: [1-i for i in ids])
        return asset, flags

    def test_order_and_collision_flag(self):
        for visible, expected in ((False, [0, 1]), (True, [1, 2])):
            asset, _ = self.fixture(visible)
            self.assertEqual(collision_indices(asset, None, slice(None)).tolist(), expected)
            self.assertEqual(collision_indices(asset, None, [0, 1]).tolist(), expected[::-1])
            self.assertEqual(collision_indices(asset, None, [1]).tolist(), expected[:1])
            with self.assertRaisesRegex(ValueError, "distinct"):
                collision_indices(asset, None, [0, 0])

    def test_invalid_collision_layout(self):
        asset, flags = self.fixture(True)
        flags[1, 0, 1] = 0
        with self.assertRaisesRegex(ValueError, "between environments"):
            collision_indices(asset, None, [1])
        flags[0, 0, 1] = 0
        with self.assertRaisesRegex(ValueError, "one Newton collision"):
            collision_indices(asset, None, [1])
        flags[:, :, :2] = int(ShapeFlags.COLLIDE_SHAPES)
        with self.assertRaisesRegex(ValueError, "one Newton collision"):
            collision_indices(asset, None, [1])

    def test_native_sampler_skips_visuals_and_keeps_rng(self):
        from isaaclab.envs.mdp.events import randomize_rigid_body_material as NativeMaterial
        from isaaclab_newton.envs.mdp.events import randomize_rigid_body_material as NewtonMaterial

        results = []
        for visible in (False, True):
            asset, flags = self.fixture(visible)
            manager = SimpleNamespace(backend=SimpleNamespace(model=None), shares_materials=False,
                                      add_model_change=lambda flags: None)
            env = SimpleNamespace(num_envs=2, device="cpu", sim=SimpleNamespace(backend_manager=manager))
            impl = object.__new__(NewtonMaterial)
            impl._newton_manager = manager
            impl._static_friction_range = (0.3, 1.6)
            impl._restitution_range = (0., 0.5)
            impl._contact_bindings = []
            impl._shape_indices = torch.arange(flags.shape[-1])
            mu = torch.full((2, flags.shape[-1]), -1.0)
            bounce = torch.full_like(mu, -1.0)
            impl._friction_binding, impl._restitution_binding = wp.from_torch(mu), wp.from_torch(bounce)

            def initialize(term, cfg, env):
                term.asset = asset
                term.asset_cfg = SimpleNamespace(body_ids=slice(None))
                term._impl = impl

            with patch.object(NativeMaterial, "__init__", initialize):
                event = RandomizeLWMaterial(None, env)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(17)
                event(env, torch.tensor([1]), (0.3, 1.6), (0.3, 1.2), (0., 0.5), 64, event.asset_cfg)
                columns = [1, 2] if visible else [0, 1]
                for values in (mu, bounce):
                    self.assertTrue((values[0] == -1).all())
                    self.assertTrue((values[1, columns] >= 0).all())
                    if visible:
                        self.assertTrue((values[:, [0, 3]] == -1).all())
                results.append((mu[:, columns], bounce[:, columns], torch.rand(3)))
        torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)

    def test_lw_registration_isolation(self):
        from isaaclab.envs.mdp.events import randomize_rigid_body_material as native
        from robot_lab.tasks.manager_based.locomotion.velocity.velocity_env_cfg import EventCfg, LWEventCfg
        from robot_lab.tasks.manager_based.beyondmimic.tracking_env_cfg import EventCfg as MotionEvents

        self.assertIs(LWEventCfg().randomize_rigid_body_material.func, RandomizeLWMaterial)
        self.assertIs(EventCfg().randomize_rigid_body_material.func, native)
        self.assertIs(MotionEvents().physics_material.func, native)


class RoaMaterialTests(unittest.TestCase):
    def test_reordered_instance_rows(self):
        expected = [
            lw_body_path(f"{side}_wheel_link", f"/World/envs/env_{env}/Robot")
            for env in (0, 1) for side in ("right", "left")
        ]
        self.assertEqual(expected[0], "/World/envs/env_0/Robot/Geometry/base_link/right_hip_link/"
                                      "right_thigh_link/right_shank_link/right_wheel_link")
        actual = [expected[i] for i in (1, 3, 2, 0)]
        order = materials._ordered_rows(expected, actual)
        self.assertEqual([actual[i] for i in order], expected)
        for invalid in (actual[:3], [*actual[:3], actual[0]], [*actual[:3], "unknown"]):
            with self.assertRaises(ValueError):
                materials._ordered_rows(expected, invalid)

    def test_no_stale_initial_values(self):
        env = SimpleNamespace(event_manager=SimpleNamespace(get_term_cfg=lambda _: SimpleNamespace(mode="startup")))
        term = materials.RoaMaterials(SimpleNamespace(), env)
        initial = torch.zeros(4, 6)
        current = torch.arange(24).reshape(4, 6).float()
        with patch.object(materials, "read_materials", side_effect=(initial, current)) as read:
            torch.testing.assert_close(term(env, None), initial)
            env.observation_manager = object()
            returned = term(env, None)
            torch.testing.assert_close(returned, current)
            returned.zero_()
            term.reset(env_ids=torch.tensor([0, 2]))
            torch.testing.assert_close(term(env, None), current)
            self.assertEqual(read.call_count, 2)

    def test_wrong_link_order_fails(self):
        robot = SimpleNamespace(body_names=["right_foot_link", "left_foot_link"])
        env = SimpleNamespace(scene={"robot": robot})
        with self.assertRaisesRegex(ValueError, "support links"):
            materials.read_materials(env, SimpleNamespace(name="robot", body_ids=[1, 0]))


if __name__ == "__main__":
    unittest.main()
