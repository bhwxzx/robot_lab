# SPDX-License-Identifier: Apache-2.0
"""CPU checks of native indexed writes. The runtime suite checks the real actuator groups."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

from robot_lab.tasks.manager_based.beyondmimic.mdp.commands import MotionCommand, MotionCommandCfg


class MotionResetTargetTests(unittest.TestCase):
    def setUp(self):
        self.ids = torch.tensor([0, 2])
        robot = Mock()
        robot.data.soft_joint_pos_limits.torch = torch.tensor([-2.3, 2.3]).expand(3, 10, 2)
        self.robot = robot
        cmd = object.__new__(MotionCommand)
        cmd._env = SimpleNamespace(device="cpu", num_envs=3, scene=SimpleNamespace(env_origins=torch.eye(3)))
        cmd.robot = robot
        cmd.cfg = SimpleNamespace(initialize_reset_targets=True, fixed_start=True, pose_range={}, velocity_range={},
                                  joint_position_range=(0.0, 0.0))
        cmd.time_steps = torch.tensor([1, 1, 1])
        cmd.motion = SimpleNamespace(
            joint_pos=torch.linspace(-3, 3, 20).view(2, 10), joint_vel=torch.arange(20.0).view(2, 10),
            body_pos_w=torch.ones(2, 1, 3), body_quat_w=torch.tensor([[[0., 0., 0., 1.]]]).repeat(2, 1, 1),
            body_lin_vel_w=torch.ones(2, 1, 3), body_ang_vel_w=torch.full((2, 1, 3), 2.0),
        )
        self.cmd = cmd

    def test_opt_in_defaults(self):
        self.assertFalse(MotionCommandCfg().initialize_reset_targets)
        self.assertFalse(MotionCommandCfg().fixed_start)

    def test_selected_state_and_targets_use_clipped_sample_without_advancing_sim(self):
        cmd, robot = self.cmd, self.robot
        cmd.cfg.joint_position_range = (0.2, 0.2)
        original = cmd.motion.joint_pos.clone()
        cmd._resample_command(self.ids)
        torch.testing.assert_close(cmd.time_steps, torch.tensor([0, 1, 0]))
        torch.testing.assert_close(cmd.motion.joint_pos, original)
        expected = (original[0] + 0.2).clamp(-2.3, 2.3).expand(2, -1)
        targets = {
            "write_joint_position_to_sim_index": ("position", expected),
            "write_joint_velocity_to_sim_index": ("velocity", cmd.motion.joint_vel[0].expand(2, -1)),
            "write_root_link_pose_to_sim_index": ("root_pose", torch.tensor([[2., 1., 1., 0., 0., 0., 1.],
                                                                            [1., 1., 2., 0., 0., 0., 1.]])),
            "write_root_com_velocity_to_sim_index": ("root_velocity", torch.tensor([[1., 1., 1., 2., 2., 2.]] * 2)),
            "set_joint_position_target_index": ("target", expected),
            "set_joint_velocity_target_index": ("target", torch.zeros_like(expected)),
            "set_joint_effort_target_index": ("target", torch.zeros_like(expected)),
        }
        for name, (key, value) in targets.items():
            with self.subTest(name=name):
                method = getattr(robot, name)
                method.assert_called_once()
                torch.testing.assert_close(method.call_args.kwargs["env_ids"], self.ids)
                torch.testing.assert_close(method.call_args.kwargs[key], value)
        self.assertFalse(cmd._body_targets_valid)
        robot.write_data_to_sim.assert_not_called()

    def test_selected_history_reset_preserves_rng(self):
        state = torch.random.get_rng_state().clone()
        self.cmd._initialize_reset_targets(self.ids, self.cmd.motion.joint_pos)
        self.robot.actuators.reset.assert_called_once_with(env_ids=self.ids)
        self.robot.actuators.compute.assert_not_called()
        torch.testing.assert_close(state, torch.random.get_rng_state())

    def test_disabled_and_empty_resamples_preserve_targets(self):
        self.cmd._resample_command(self.ids[:0])
        self.assertEqual(self.robot.mock_calls, [])
        self.cmd.cfg.initialize_reset_targets = False
        self.cmd._resample_command(slice(None))
        self.robot.actuators.reset.assert_not_called()
        self.robot.set_joint_position_target_index.assert_not_called()
        self.assertFalse(self.cmd.time_steps.any())


if __name__ == "__main__":
    unittest.main()
