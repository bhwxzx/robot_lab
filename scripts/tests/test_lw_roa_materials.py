# SPDX-License-Identifier: BSD-3-Clause
"""Material selection tests without a simulator or mutation of an asset."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from robot_lab.tasks.manager_based.locomotion.velocity.mdp import roa_materials as materials


class RoaMaterialTests(unittest.TestCase):
    def test_reordered_instance_rows(self):
        expected = [f"/World/envs/env_{env}/Robot/{side}_wheel_link" for env in (0, 1) for side in ("right", "left")]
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
