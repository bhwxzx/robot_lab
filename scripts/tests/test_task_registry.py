# SPDX-License-Identifier: Apache-2.0

"""Check the LW task catalog without importing environment or agent implementations."""

import subprocess
import sys
import unittest
from importlib.metadata import entry_points

import gymnasium as gym

from isaaclab.cli import load_external_tasks


def expected_lw_tasks() -> set[str]:
    """Each velocity task has a Play partner. Tracking uses the same ID for both modes."""
    methods = {
        "leg": ("normal-ppo", "Dwaq", "Roa", "Amp", "Amp-Dwaq", "Amp-Roa"),
        "wheel": ("Dwaq", "Roa"),
    }
    velocity = {
        f"{terrain}-LW-{mode}-{method}"
        for mode, variants in methods.items()
        for method in variants
        for terrain in ("Flat", "Rough")
    }
    velocity.add("Flat-LW-leg-CommandAmp")
    velocity.update(f"Rough-LW-{mode}-{role}" for mode in methods for role in ("teacher", "student"))
    return {
        f"RobotLab-Isaac-Velocity-{task}{suffix}-v0" for task in velocity for suffix in ("", "-Play")
    } | {f"RobotLab-Isaac-BeyondMimic-Flat-LW-{mode}-v0" for mode in methods}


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
        self.assertSetEqual(set(specs), expected_lw_tasks())
        self.assertEqual(len(specs), 44)
        for task, spec in specs.items():
            with self.subTest(task=task):
                robot = "LW_Leg" if "-LW-leg-" in task else "LW_Wheel"
                family = "beyondmimic.config" if "-BeyondMimic-" in task else "locomotion.velocity.config.LW"
                prefix = f"robot_lab.tasks.manager_based.{family}.{robot}."
                self.assertTrue(spec.kwargs["env_cfg_entry_point"].startswith(prefix))
                self.assertTrue(spec.kwargs["rsl_rl_cfg_entry_point"].startswith(prefix))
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
