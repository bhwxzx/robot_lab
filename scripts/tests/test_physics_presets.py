# SPDX-License-Identifier: Apache-2.0

"""Exercise the native task resolver without starting GPU physics."""

import unittest

import gymnasium as gym
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg

from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab_tasks.utils import resolve_task_config

from robot_lab.sim import RobotLabPhysicsCfg


@configclass
class PhysicsTestEnvCfg:
    sim: SimulationCfg = SimulationCfg(dt=0.005, render_interval=4, physics=RobotLabPhysicsCfg())


class PhysicsPresetTests(unittest.TestCase):
    task = "Test-RobotLab-Presets-v0"

    @classmethod
    def setUpClass(cls):
        gym.register(
            id=cls.task,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            kwargs={"env_cfg_entry_point": PhysicsTestEnvCfg},
        )
        cls.addClassCleanup(gym.registry.pop, cls.task)

    def resolve(self, *overrides):
        cfg, _ = resolve_task_config(self.task, None, overrides=overrides)
        self.assertEqual(cfg.sim.dt, 0.005)
        self.assertEqual(cfg.sim.render_interval, 4)
        return cfg.sim.physics

    def test_default_and_explicit_ovphysx(self):
        for physics in (self.resolve(), self.resolve("physics=ovphysx")):
            self.assertIsInstance(physics, OvPhysxCfg)
            self.assertEqual(physics.gpu_max_rigid_patch_count, 10 * 2**15)

    def test_newton_is_independent(self):
        physics = self.resolve("physics=newton_mjwarp")
        self.assertIsInstance(physics, NewtonCfg)
        self.assertIsInstance(physics.solver_cfg, MJWarpSolverCfg)
        self.assertEqual((physics.num_substeps, physics.solver_cfg.njmax, physics.solver_cfg.nconmax), (2, 1000, 300))
        physics.solver_cfg.njmax = 1
        self.assertEqual(self.resolve("physics=newton_mjwarp").solver_cfg.njmax, 1000)
        self.assertIsInstance(self.resolve(), OvPhysxCfg)

    def test_unsupported_backend_fails(self):
        for name in ("isaacsim_physx", "physx", "missing"):
            with self.subTest(backend=name), self.assertRaises(ValueError):
                self.resolve(f"physics={name}")


if __name__ == "__main__":
    unittest.main()
