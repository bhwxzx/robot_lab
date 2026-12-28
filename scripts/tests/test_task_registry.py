# SPDX-License-Identifier: Apache-2.0

"""Validate the native plugin and registration metadata before loading tasks."""

import subprocess
import sys
import unittest
from importlib.metadata import entry_points

import gymnasium as gym

from isaaclab.cli import load_external_tasks


class TaskRegistryTests(unittest.TestCase):
    def test_discovery(self):
        # Suite collection may already have imported the task implementations.
        # Exercise plugin discovery in a fresh interpreter so the lazy-import check stays meaningful.
        if __name__ != "__main__" and "robot_lab.tasks" in sys.modules:
            child = subprocess.run([sys.executable, "-B", __file__], capture_output=True, text=True)
            self.assertEqual(child.returncode, 0, child.stdout + child.stderr)
            return
        plugins = entry_points(group="isaaclab.tasks", name="robot_lab")
        self.assertEqual([plugin.value for plugin in plugins], ["robot_lab.tasks"])
        load_external_tasks()
        specs = {task: spec for task, spec in gym.registry.items() if task.startswith("RobotLab-")}
        self.assertEqual(len(specs), 94)
        self.assertEqual(sum("-LW-" in task for task in specs), 44)
        self.assertNotIn("RobotLab-Isaac-BeyondMimic-Flat-LW-wheel-dynamic-v0", specs)
        for task, spec in specs.items():
            with self.subTest(task=task):
                self.assertTrue(spec.kwargs["env_cfg_entry_point"].startswith("robot_lab.tasks."))
                self.assertTrue(spec.entry_point)
                self.assertTrue(spec.disable_env_checker)
        command = specs["RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0"]
        amp_tasks = [f"{terrain}-LW-leg-Amp{variant}" for terrain in ("Flat", "Rough")
                     for variant in ("", "-Dwaq", "-Roa")]
        for suffix in ["Flat-LW-leg-CommandAmp", *amp_tasks]:
            name = "RobotLab-Isaac-Velocity-" + suffix
            self.assertTrue(specs[name + "-v0"].entry_point.endswith(".velocity.amp_env:AmpEnv"))
            self.assertEqual(specs[name + "-Play-v0"].entry_point, "isaaclab.envs:ManagerBasedRLEnv")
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
