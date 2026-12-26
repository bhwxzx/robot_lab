# SPDX-License-Identifier: Apache-2.0

"""Validate the native plugin and registration metadata before loading tasks."""

import sys
import unittest
from importlib.metadata import entry_points

import gymnasium as gym

from isaaclab.cli import load_external_tasks


class TaskRegistryTests(unittest.TestCase):
    def test_discovery(self):
        plugins = entry_points(group="isaaclab.tasks", name="robot_lab")
        self.assertEqual([plugin.value for plugin in plugins], ["robot_lab.tasks"])
        load_external_tasks()
        specs = {task: spec for task, spec in gym.registry.items() if task.startswith("RobotLab-")}
        self.assertEqual(len(specs), 95)
        self.assertEqual(sum("-LW-" in task for task in specs), 45)
        for task, spec in specs.items():
            with self.subTest(task=task):
                self.assertTrue(spec.kwargs["env_cfg_entry_point"].startswith("robot_lab.tasks."))
                self.assertTrue(spec.entry_point)
                self.assertTrue(spec.disable_env_checker)
        command = specs["RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0"]
        self.assertTrue(command.entry_point.endswith(":LWLegCommandAmpEnv"))
        self.assertTrue(command.kwargs["rsl_rl_velocity_cfg_entry_point"].endswith(":flat_command_amp_velocity_cfg"))
        load_external_tasks()
        self.assertTrue(all(gym.spec(task) is spec for task, spec in specs.items()))
        eager = [
            name
            for name in sys.modules
            if name.startswith("robot_lab.tasks.")
            and any(key in name for key in (".mdp", ".motions", "_env_cfg", ".agents."))
        ]
        self.assertEqual(eager, [])
        self.assertTrue({"isaacsim", "omni.kit.app", "robot_lab.ui_extension_example"}.isdisjoint(sys.modules))


if __name__ == "__main__":
    unittest.main()
