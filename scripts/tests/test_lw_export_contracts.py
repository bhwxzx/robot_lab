# SPDX-License-Identifier: BSD-3-Clause
import unittest

from scripts.tests.test_lw_export_cfg import resolve
from scripts.reinforcement_learning.rsl_rl.evaluation.contracts import JOINTS, interface_mismatches, live_contract


def contract(suffix):
    task = "RobotLab-Isaac-Velocity-" + suffix + "-v0"
    cfg, agent, _ = resolve(task)
    return live_contract(task, cfg, agent)


class TensorContractTests(unittest.TestCase):
    def test_equal_width_does_not_identify_history_or_controller(self):
        ppo = contract("Flat-LW-leg-normal-ppo")
        roa = contract("Flat-LW-leg-Roa")
        self.assertEqual(ppo["input_width"], roa["input_width"])
        self.assertEqual((ppo["history_order"], roa["history_order"]), ("term", "time"))
        self.assertEqual(roa["controller"], "student")
        self.assertEqual(contract("Flat-LW-leg-Amp")["frame_width"], 39)
        self.assertEqual(contract("Flat-LW-leg-Dwaq")["history_length"], 5)
        self.assertEqual(contract("Flat-LW-leg-Amp-Dwaq")["history_length"], 10)
        self.assertEqual([a["joint"] for a in ppo["action_channels"]], JOINTS)

    def test_privileged_inputs_are_explicit(self):
        for mode, width in (("wheel", 256), ("leg", 258)):
            teacher = contract(f"Rough-LW-{mode}-teacher")
            self.assertEqual(teacher["input_width"], width)
            self.assertEqual(teacher["normalization_contract"], "embedded")
            self.assertIn("privileged_observations", interface_mismatches(teacher, {}))
            student = contract(f"Rough-LW-{mode}-student")
            self.assertEqual(student["policy_key"], "student")
            self.assertFalse(student["requires_privileged_observations"])

    def test_reordered_actions_and_history_rejected(self):
        task = "RobotLab-Isaac-Velocity-Flat-LW-wheel-Roa-v0"
        cfg, agent, _ = resolve(task)
        cfg.observations.policy.history_newest_first = True
        with self.assertRaisesRegex(ValueError, "history"):
            live_contract(task, cfg, agent)
        cfg.observations.policy.history_newest_first = False
        cfg.actions.joint_pos.joint_names = list(reversed(cfg.actions.joint_pos.joint_names))
        with self.assertRaisesRegex(ValueError, "order"):
            live_contract(task, cfg, agent)

    def test_external_layout_compares_order_clipping_and_action_channels(self):
        policy = contract("Flat-LW-wheel-Roa")
        actions = policy["action_channels"]
        config = dict(num_observations=39, num_of_dofs=10, joint_mapping=list(range(10)), wheel_indices=[8, 9],
                      observations_history=list(range(9, -1, -1)), observations_history_priority="time",
                      observations=["ang_vel", "gravity_vec", "commands", "dof_pos", "dof_vel", "actions"],
                      commands_scale=[1.]*3, dof_pos_scale=1., dof_vel_scale=.05, ang_vel_scale=.25,
                      clip_obs=100., clip_obs_before_scale=True, action_scale=[c["scale"] for c in actions],
                      clip_actions_lower=[-100.]*10, clip_actions_upper=[100.]*10,
                      default_dof_pos=[c["offset"] for c in actions])
        self.assertFalse(interface_mismatches(policy, config))
        for key, change in (("observations_history_priority", "term"), ("observations_history", list(range(10))),
                            ("clip_obs_before_scale", False), ("wheel_indices", [9, 8]), ("default_dof_pos", [0.]*10)):
            with self.subTest(field=key):
                self.assertEqual(interface_mismatches(policy, dict(config, **{key: change})), [key])
