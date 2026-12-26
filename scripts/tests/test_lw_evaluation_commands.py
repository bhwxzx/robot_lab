# SPDX-License-Identifier: BSD-3-Clause
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch
from scripts.reinforcement_learning.rsl_rl.evaluation.commands import ScheduledVelocity, install_schedule
from scripts.reinforcement_learning.rsl_rl.evaluation.native import resolve_config
from scripts.tests.test_lw_evaluation_cfg import PREFIX, SCENARIO


def schedule():
    return [dict(start_step=24*i, end_step=24*i+23, command=row)
            for i, row in enumerate(([0., 0., 0.], [.4, 0., 0.], [0., 0., .25], [0., 0., 0.]))]


class CommandTests(unittest.TestCase):
    def test_schedule_before_first_frame_boundary_and_reset(self):
        cfg, _ = resolve_config(PREFIX + "Amp-v0", SCENARIO)
        install_schedule(cfg, schedule())
        env = SimpleNamespace(sim=Mock(), scene={"robot": None}, device="cpu", num_envs=4, common_step_counter=0)
        command = ScheduledVelocity(cfg.commands.base_velocity, env)
        command._resample_command(slice(None))
        self.assertTrue(command.is_standing_env.all())
        env.common_step_counter = 24
        command._resample_command(torch.tensor([0, 2]))
        self.assertEqual(command.command[1].tolist(), [0., 0., 0.])
        torch.testing.assert_close(command.command[0], torch.tensor([.4, 0., 0.]))
        for step in (24, 47, 48, 71, 72, 96):
            env.common_step_counter = step
            command._update_command()
            target = torch.tensor(schedule()[min(3, step // 24)]["command"])
            torch.testing.assert_close(command.command, target.expand(4, -1))
