# SPDX-License-Identifier: BSD-3-Clause
"""Resolve the shared velocity scene for all LW train and play registrations without starting physics."""

import unittest
from collections import Counter

import gymnasium as gym
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_tasks.utils import resolve_task_config

import robot_lab.tasks  # noqa: F401


def resolve(task, *overrides):
    return resolve_task_config(task, None, overrides=list(overrides), play_mode="-Play-" in task)[0]


class NewtonSceneTests(unittest.TestCase):
    def test_common_scene(self):
        tasks = sorted(t for t in gym.registry if t.startswith("RobotLab-Isaac-Velocity-") and "-LW-" in t)
        counts = Counter()
        for task in tasks:
            with self.subTest(task=task):
                ov = resolve(task)
                nt = resolve(task, "physics=newton_mjwarp")
                self.assertIsInstance(ov.sim.physics, OvPhysxCfg)
                self.assertIsInstance(nt.sim.physics, NewtonCfg)
                solver = nt.sim.physics.solver_cfg
                self.assertIsInstance(solver, MJWarpSolverCfg)
                self.assertFalse(solver.use_mujoco_contacts)
                self.assertEqual((solver.njmax, solver.nconmax, nt.sim.physics.num_substeps), (1000, 300, 2))
                self.assertEqual(nt.sim.physics.collision_cfg.max_triangle_pairs, 2_500_000)
                terrain = nt.scene.terrain.terrain_type
                counts[terrain] += 1
                self.assertEqual(ov.scene.terrain.terrain_type, terrain)
                self.assertEqual(nt.scene.terrain.collision_group, -1)
                self.assertIsNotNone(nt.scene.height_scanner_base)
                for name in ("height_scanner_base", "height_scanner"):
                    scan = getattr(nt.scene, name)
                    other = getattr(ov.scene, name)
                    self.assertEqual(scan is None, other is None)
                    if scan is not None:
                        self.assertTrue(scan.global_world_only)
                        self.assertEqual(scan.mesh_prim_paths, ["/World/ground"])
                        self.assertEqual(other.mesh_prim_paths, scan.mesh_prim_paths)
        self.assertEqual(counts, {"generator": 36, "plane": 6})

    def test_capacity_override_is_local(self):
        task = "RobotLab-Isaac-Velocity-Rough-LW-leg-Roa-v0"
        for arg, expected in (("null", None), ("1234567", 1234567)):
            cfg = resolve(task, "physics=newton_mjwarp", f"env.sim.physics.collision_cfg.max_triangle_pairs={arg}")
            self.assertEqual(cfg.sim.physics.collision_cfg.max_triangle_pairs, expected)
        cfg = resolve(task, "physics=newton_mjwarp")
        self.assertEqual(cfg.sim.physics.collision_cfg.max_triangle_pairs, 2_500_000)
        self.assertTrue(cfg.scene.height_scanner.global_world_only)
        self.assertIsInstance(resolve(task, "physics=ovphysx").sim.physics, OvPhysxCfg)


if __name__ == "__main__":
    unittest.main(verbosity=2)
