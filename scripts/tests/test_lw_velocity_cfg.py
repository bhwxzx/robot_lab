"""Check effective Gym configurations and CPU terrain export without launching a simulator."""

from contextlib import redirect_stderr
from functools import partial
import io
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import torch
from isaaclab.utils.string import resolve_matching_names
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_ov.physics import OvPhysxCfg
from isaaclab_tasks.utils import resolve_task_config

import robot_lab.tasks  # noqa: F401
from robot_lab.assets.LW import LW_BODY_NAMES, LW_JOINT_NAMES, LW_USD_PATH, lw_contact_partners
from robot_lab.tasks.manager_based.locomotion.velocity import mdp
from robot_lab.tasks.manager_based.locomotion.velocity.velocity_env_cfg import EventCfg

if not __package__:
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from scripts.tools.terrain import export_terrain

PREFIX = "RobotLab-Isaac-Velocity-"
PLANE_TASKS = {"Flat-LW-leg-normal-ppo", "Flat-LW-leg-Dwaq"}
ROUGH_STAIRS_TASKS = {
    "Rough-LW-leg-teacher", "Rough-LW-leg-student", "Rough-LW-leg-Dwaq", "Rough-LW-leg-Roa",
    "Rough-LW-leg-Amp", "Rough-LW-leg-Amp-Dwaq", "Rough-LW-leg-Amp-Roa",
    "Rough-LW-wheel-teacher", "Rough-LW-wheel-student",
}
PLAY_PUSH = {
    "Flat-LW-wheel-Dwaq", "Flat-LW-wheel-Roa", "Rough-LW-leg-student",
    "Rough-LW-wheel-student", "Rough-LW-wheel-teacher",
}


def resolve(task, *overrides):
    return resolve_task_config(task, None, overrides=list(overrides), play_mode="-Play-" in task)[0]


class LWVelocityConfig(unittest.TestCase):
    def check_stance_width(self, name, cfg):
        term = cfg.rewards.feet_distance_y_exp
        if name.endswith(("-student", "-wheel-teacher")):
            self.assertIsNone(term)
            return

        self.assertGreater(term.weight, 0)
        part = "wheel" if "-wheel-" in name else "foot"
        left, right = f"left_{part}_link", f"right_{part}_link"
        names = cfg.scene.robot.body_ordering
        # Set the target stance and its crossed counterpart in the robot's public body order.
        positions = torch.zeros(2, len(names), 3)
        positions[0, names.index(left), 1] = term.params["stance_width"] / 2
        positions[0, names.index(right), 1] = -term.params["stance_width"] / 2
        positions[1] = -positions[0]
        robot = SimpleNamespace(
            num_bodies=len(names),
            find_bodies=partial(resolve_matching_names, list_of_strings=names),
            data=SimpleNamespace(
                body_link_pos_w=SimpleNamespace(torch=positions),
                root_link_pos_w=SimpleNamespace(torch=torch.zeros(2, 3)),
                root_link_quat_w=SimpleNamespace(torch=torch.tensor([[0., 0., 0., 1.]]).repeat(2, 1)),
            ),
        )
        env = SimpleNamespace(scene={"robot": robot}, num_envs=2, device="cpu")
        resolved = term.copy()
        selector = resolved.params["asset_cfg"]
        selector.resolve(env.scene)
        self.assertEqual([names[i] for i in selector.body_ids], [left, right])
        normal, crossed = resolved.func(env, **resolved.params).tolist()
        self.assertAlmostEqual(normal, 1.0)
        self.assertGreater(normal, crossed)

    def check_backends(self, name, ov, nt, *, play):
        self.assertIsInstance(ov.sim.physics, OvPhysxCfg)
        physics = nt.sim.physics
        self.assertIsInstance(physics, NewtonCfg)
        solver = physics.solver_cfg
        self.assertIsInstance(solver, MJWarpSolverCfg)
        self.assertFalse(solver.use_mujoco_contacts)
        self.assertEqual((solver.njmax, solver.nconmax, physics.num_substeps), (1000, 300, 2))
        self.assertEqual(physics.collision_cfg.max_triangle_pairs, 2_500_000)
        for cfg in (ov, nt):
            self.check_stance_width(name, cfg)
            if name in ROUGH_STAIRS_TASKS:
                progress = not play or name in {"Rough-LW-leg-teacher", "Rough-LW-leg-Roa"}
                terrain = cfg.scene.terrain
                self.assertEqual(cfg.curriculum.terrain_levels is not None, progress)
                self.assertEqual(terrain.terrain_generator.curriculum, progress)
                self.assertEqual(terrain.max_init_terrain_level, 5)
            reset = cfg.events.randomize_reset_joints
            self.assertIs(reset.func, mdp.reset_lw_joints_by_offset)
            self.assertEqual(reset.params["position_range"], (-0.2, 0.2))
            self.assertEqual(reset.params["velocity_range"], (-0.3, 0.3))
            if "-wheel-" in name:
                self.assertIs(reset.params["avoid_self_collision"], True)
                self.assertEqual(reset.params["min_clearance"], 0.001)
                self.assertEqual(reset.params["max_sampling_attempts"], 8)
            else:
                self.assertNotIn("avoid_self_collision", reset.params)

        # Several Flat tasks use generated terrain. Check the actual IDs of the plane pairs.
        terrain = "plane" if name in PLANE_TASKS else "generator"
        for scene in (ov.scene, nt.scene):
            self.assertEqual(scene.terrain.terrain_type, terrain)
            self.assertEqual(scene.terrain.collision_group, -1)
            self.assertEqual(scene.robot.spawn.usd_path, LW_USD_PATH)
            base = scene.base_contact_forces
            self.assertEqual(base.prim_path, "{ENV_REGEX_NS}/Robot/Geometry/base_link")
            self.assertEqual((base.history_length, base.update_period), (4, 0.005))
            self.assertEqual(base.filter_prim_paths_expr, lw_contact_partners())
            self.assertEqual([p.split("/")[-1] for p in base.filter_prim_paths_expr], list(LW_BODY_NAMES))
            self.assertEqual(scene.contact_forces.history_length, 3)
            self.assertEqual(scene.height_scanner_base.prim_path, base.prim_path)
            if scene.height_scanner is not None:
                self.assertEqual(scene.height_scanner.prim_path, base.prim_path)
        for field in ("height_scanner_base", "height_scanner"):
            scan, other = getattr(nt.scene, field), getattr(ov.scene, field)
            self.assertEqual(scan is None, other is None)
            if scan is not None:
                self.assertTrue(scan.global_world_only)
                self.assertEqual(scan.mesh_prim_paths, ["/World/ground"])
                self.assertEqual(other.mesh_prim_paths, scan.mesh_prim_paths)

    def test_rough_terrain_isolation(self):
        from robot_lab.tasks.manager_based.locomotion.velocity.mdp.terrains.terrains_cfg import (
            BLIND_ROUGH_AND_STAIRS_TERRAINS_CFG as preset,
        )

        train = resolve(f"{PREFIX}Rough-LW-leg-Dwaq-v0").scene.terrain.terrain_generator
        play = resolve(f"{PREFIX}Rough-LW-leg-Dwaq-Play-v0").scene.terrain.terrain_generator
        wheel = resolve(f"{PREFIX}Rough-LW-wheel-teacher-v0").scene.terrain.terrain_generator
        self.assertFalse(preset.curriculum)
        for other in (play, wheel, preset):
            self.assertIsNot(train, other)
            self.assertIsNot(train.sub_terrains["stairs_up_25"], other.sub_terrains["stairs_up_25"])

    def test_rough_terrain_difficulty_increases_by_row(self):
        from isaaclab.terrains import TerrainGenerator
        from isaaclab.terrains.trimesh.mesh_terrains import flat_terrain

        # Record the native sampler's difficulty in the origin height, including for flat tiles.
        def probe(difficulty, cfg):
            meshes, origin = flat_terrain(difficulty, cfg)
            origin[2] = difficulty
            return meshes, origin

        terrain = resolve(f"{PREFIX}Rough-LW-leg-Dwaq-v0").scene.terrain.terrain_generator
        for seed in (0, 42):
            with self.subTest(seed=seed):
                cfg = terrain.replace(seed=seed, border_width=0.0)
                for sub_terrain in cfg.sub_terrains.values():
                    sub_terrain.function = probe
                grid = TerrainGenerator(cfg=cfg, device="cpu").terrain_origins
                self.assertEqual(grid.shape, (10, 20, 3))
                self.assertTrue(np.all(np.diff(grid[:, :, 2], axis=0) > 0))

    def test_capacity_override_is_local(self):
        task = f"{PREFIX}Rough-LW-leg-Roa-v0"
        for arg, expected in (("null", None), ("1234567", 1234567)):
            cfg = resolve(task, "physics=newton_mjwarp", f"env.sim.physics.collision_cfg.max_triangle_pairs={arg}")
            self.assertEqual(cfg.sim.physics.collision_cfg.max_triangle_pairs, expected)
        cfg = resolve(task, "physics=newton_mjwarp")
        self.assertEqual(cfg.sim.physics.collision_cfg.max_triangle_pairs, 2_500_000)
        self.assertTrue(cfg.scene.height_scanner.global_world_only)
        self.assertIsInstance(resolve(task, "physics=ovphysx").sim.physics, OvPhysxCfg)

    def test_all_pairs(self):
        ids = {task for task in gym.registry if task.startswith(PREFIX) and "-LW-" in task}
        train = sorted(task for task in ids if "-Play-" not in task)
        self.assertEqual(len(train), 21)
        self.assertEqual(sum("-LW-leg-" in task for task in train), 15)
        self.assertEqual(ids, set(train) | {task.replace("-v0", "-Play-v0") for task in train})
        for task in train:
            with self.subTest(task=task):
                name = task.removeprefix(PREFIX).removesuffix("-v0")
                variants = (task, task.replace("-v0", "-Play-v0"))
                pair = [resolve(variant) for variant in variants]
                for play, cfg in enumerate(pair):
                    with self.subTest(variant=variants[play]):
                        nt = resolve(variants[play], "physics=newton_mjwarp")
                        self.check_backends(name, cfg, nt, play=bool(play))
                    events = cfg.events
                    term = events.randomize_actuator_delays
                    self.assertIs(term.func, mdp.randomize_lw_actuator_delays)
                    self.assertEqual((term.mode, term.min_step_count_between_reset), ("reset", 0))
                    self.assertEqual(term.params["strategy"], "off" if play else "random")
                    self.assertEqual(term.params["fixed_steps"], dict(legs=0, foots=0, wheels=0))
                    self.assertEqual(events.randomize_actuator_gains is None, bool(play))
                    self.assertEqual(events.randomize_push_robot is not None, not play or name in PLAY_PUSH)
                    if events.add_joint_default_pos:
                        names = events.add_joint_default_pos.params["asset_cfg"].joint_names
                        self.assertEqual(tuple(names), LW_JOINT_NAMES[:8])
                    self.assertEqual((cfg.sim.dt, cfg.decimation), (0.005, 4))
                    groups = cfg.scene.robot.actuators
                    self.assertEqual(tuple(groups), ("legs", "foots", "wheels"))
                    self.assertEqual(tuple(x for g in groups.values() for x in g.joint_names_expr), LW_JOINT_NAMES)
                    for key, group in groups.items():
                        maximum = 6 if "-wheel-" in name and key == "legs" else 3
                        self.assertEqual((group.min_delay, group.max_delay), (0, maximum))
                        self.assertIsNone(group.joint_velocity_limit)
                    if name.endswith(("wheel-Dwaq", "wheel-Roa")):
                        limit = cfg.rewards.joint_vel_limits
                        self.assertIs(limit.func, mdp.lw_joint_vel_limits)
                        self.assertEqual((limit.weight, limit.params["soft_ratio"]), (-2.0, 1.0))
                        self.assertEqual(tuple(limit.params["asset_cfg"].joint_names), LW_JOINT_NAMES[8:])
                pair[1].events.randomize_actuator_delays.params["fixed_steps"]["legs"] = 2
                self.assertEqual(pair[0].events.randomize_actuator_delays.params["fixed_steps"]["legs"], 0)

    def test_opt_in_and_physics_override(self):
        self.assertIsNone(EventCfg().randomize_actuator_delays)
        for kind in ("leg-normal-ppo", "wheel-Dwaq"):
            cfg = resolve(f"{PREFIX}Rough-LW-{kind}-v0", "physics=newton_mjwarp")
            self.assertIsInstance(cfg.sim.physics, NewtonCfg)
            names = cfg.actions.joint_pos.joint_names + cfg.actions.joint_vel.joint_names
            self.assertEqual(tuple(names), LW_JOINT_NAMES)


class LWTerrainExportTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.output = self.folder / "new terrain"

    def test_reproducible_cpu_mesh_preserves_preset_and_rng(self):
        import torch
        from isaaclab.utils import to_dict
        from robot_lab.tasks.manager_based.locomotion.velocity.mdp.terrains.terrains_cfg import (
            BLIND_ROUGH_AND_STAIRS_TERRAINS_CFG as preset,
        )

        before = to_dict(preset)
        numpy_state = np.random.get_state()
        torch_state = torch.random.get_rng_state()
        # Seed 1 includes both random grids and rough height fields.
        first = export_terrain.generate_mesh(1)
        second = export_terrain.generate_mesh(1)
        np.testing.assert_array_equal(first.vertices, second.vertices)
        np.testing.assert_array_equal(first.faces, second.faces)
        np.testing.assert_allclose(first.bounds[:, :2], [[-16, -16], [16, 16]])
        self.assertFalse(np.array_equal(first.vertices, export_terrain.generate_mesh(42).vertices))
        self.assertEqual(to_dict(preset), before)
        np.testing.assert_equal(np.random.get_state(), numpy_state)
        self.assertTrue(torch.equal(torch_state, torch.random.get_rng_state()))
        self.assertFalse(any(name == "omni.kit" or name.startswith("omni.kit.") for name in sys.modules))

    def test_mujoco_heights_and_orientation_on_offset_slope(self):
        import mujoco
        from PIL import Image
        import trimesh

        mesh = trimesh.Trimesh(
            vertices=[[1, -3, -1], [3, -3, 0], [3, 0, 0.75], [1, 0, -0.25]],
            faces=[[0, 1, 2], [0, 2, 3]],
        )
        with patch.object(export_terrain, "generate_mesh", return_value=mesh) as generate:
            export_terrain.main(["--output_dir", str(self.output), "--resolution", "1"])
        generate.assert_called_once_with(42)
        expected = np.arange(4)[:, None] * 0.25 + np.arange(3) * 0.5 - 1
        with Image.open(self.output / export_terrain.PNG_NAME) as image:
            self.assertEqual((image.mode, image.size), ("I;16", (3, 4)))
            restored = np.flipud(np.asarray(image)).astype(float) / 65535 * 1.75 - 1
            np.testing.assert_allclose(restored, expected, atol=1.75 / 65535, rtol=0)

        model = mujoco.MjModel.from_xml_path(str(self.output / export_terrain.INFO_NAME))
        np.testing.assert_allclose(model.hfield_size[0], [1, 1.5, 1.75, 0.1])
        np.testing.assert_allclose(model.geom_pos[0], [2, -1.5, -1])
        # MuJoCo 4.1 reads PNG height fields with 8-bit precision.
        decoded = model.hfield_data.reshape(expected.shape) * model.hfield_size[0, 2] + model.geom_pos[0, 2]
        np.testing.assert_allclose(decoded, expected, atol=1.75 / 255, rtol=0)

    def test_flat_height_and_exclusive_output(self):
        import mujoco

        heights = np.full((4, 4), -0.25)
        bounds = np.array([[-1, -1, -0.25], [1, 1, -0.25]])
        export_terrain.write_heightfield(self.output, heights, bounds, 0)
        model = mujoco.MjModel.from_xml_path(str(self.output / export_terrain.INFO_NAME))
        self.assertTrue((model.hfield_size[0] > 0).all())
        self.assertEqual(model.geom_pos[0, 2], -0.25)
        np.testing.assert_array_equal(model.hfield_data, np.zeros(16))
        saved = {p: p.read_bytes() for p in self.output.iterdir()}
        with self.assertRaises(FileExistsError):
            export_terrain.write_heightfield(self.output, heights + 1, bounds, 1)
        self.assertEqual({p: p.read_bytes() for p in self.output.iterdir()}, saved)

    def test_bad_arguments_and_unsafe_paths_fail_before_generation(self):
        link = self.folder / "linked"
        link.symlink_to(self.folder, target_is_directory=True)
        args = ["--output_dir", str(self.output)]
        invalid = [
            [],
            *[args + ["--resolution", value] for value in ("-1", "0", "inf", "nan")],
            *[args + ["--seed", value] for value in ("-1", "4294967296")],
            ["--output_dir", str(self.folder)],
            ["--output_dir", str(link / "new terrain")],
            ["--output_dir", str(self.folder / "subdir" / ".." / "new terrain")],
        ]
        with patch.object(export_terrain, "generate_mesh") as generate:
            for argv in invalid:
                with self.subTest(argv=argv), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                    export_terrain.main(argv)
                self.assertEqual(error.exception.code, 2)
            generate.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_shell_from_other_directory_matches_seeded_python_export(self):
        script = Path(__file__).resolve().parents[1] / "export_terrain.sh"
        env = dict(os.environ, PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
        options = ["--seed", "1", "--resolution", "0.5"]
        subprocess.run(
            ["bash", str(script), "--output_dir", self.output.name, *options],
            cwd=self.folder, env=env, check=True, timeout=90,
        )
        other = self.folder / "python"
        export_terrain.main(["--output_dir", str(other), *options])
        expected = {export_terrain.PNG_NAME, export_terrain.INFO_NAME}
        self.assertEqual({p.name for p in self.output.iterdir()}, expected)
        for name in expected:
            self.assertEqual((self.output / name).read_bytes(), (other / name).read_bytes())


if __name__ == "__main__":
    unittest.main(verbosity=2)
