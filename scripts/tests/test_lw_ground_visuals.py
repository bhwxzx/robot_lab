# SPDX-License-Identifier: Apache-2.0
"""CPU checks for LW viewer defaults, ground physics and stage-local visual materials."""

from collections import Counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import gymnasium as gym
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

import isaaclab.sim as sim_utils
from isaaclab.visualizers.visualizer_cfg import VisualizerCfg
from isaaclab_isaacsim.sim.spawners.materials import PhysxRigidBodyMaterialCfg
from isaaclab_tasks.utils import load_cfg_from_registry, resolve_task_config
import robot_lab.tasks  # noqa: F401
from robot_lab.sim.lw_ground import BACKGROUND_COLOR, GROUND_COLOR, configure_lw_visuals, ground_material
from robot_lab.tasks.manager_based.beyondmimic.tracking_env_cfg import TrackingEnvCfg
from robot_lab.tasks.manager_based.locomotion.velocity.velocity_env_cfg import LocomotionVelocityRoughEnvCfg
from scripts.reinforcement_learning.rsl_rl.evaluation.video import configure_viewer
from scripts.tools.beyondmimic import replay_npz_LW


class LWVisualConfigTests(unittest.TestCase):
    def test_registered_train_and_play_scenes(self):
        terrain_types = Counter()
        for task in sorted(gym.registry):
            if not task.startswith("RobotLab-") or "-LW-" not in task:
                continue
            with self.subTest(task=task):
                cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
                terrain = cfg.scene.terrain
                terrain_types[terrain.terrain_type] += 1
                self.assertEqual(cfg.scene.lw_ground_look.prim_path, f"{terrain.prim_path}/terrain")
                self.assertEqual(cfg.sim.visualizer_cfgs.background_color, BACKGROUND_COLOR)
                self.assertIsInstance(terrain.visual_material, sim_utils.MdlFileCfg)
                expected = PhysxRigidBodyMaterialCfg(
                    static_friction=1.0,
                    dynamic_friction=1.0,
                    restitution=0.0 if "-BeyondMimic-" in task else 1.0,
                    friction_combine_mode="multiply",
                    restitution_combine_mode="multiply",
                )
                for material in (terrain.physics_material, cfg.sim.physics_material):
                    # The deprecated compatibility class is a subclass of the current type.
                    self.assertIs(type(material), PhysxRigidBodyMaterialCfg)
                    self.assertEqual(material.to_dict(), expected.to_dict())
        self.assertEqual(terrain_types, {"generator": 38, "plane": 6})

    def test_non_lw_defaults_and_explicit_background(self):
        for cfg in (LocomotionVelocityRoughEnvCfg(), TrackingEnvCfg()):
            self.assertFalse(hasattr(cfg.scene, "lw_ground_look"))
            self.assertIsNone(cfg.sim.visualizer_cfgs.background_color)
        custom = (0.1, 0.2, 0.3)
        cfg.sim.visualizer_cfgs = [VisualizerCfg(), VisualizerCfg(background_color=custom)]
        configure_lw_visuals(cfg.scene, cfg.sim)
        self.assertEqual([v.background_color for v in cfg.sim.visualizer_cfgs], [BACKGROUND_COLOR, custom])

    def test_viewer_presets_and_video(self):
        task = "RobotLab-Isaac-BeyondMimic-Flat-LW-leg-v0"
        for viz in ("newton", "newton_rtx", "none"):
            with self.subTest(viz=viz):
                cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=[f"visualizer={viz}"])
                viewer, = cfg.sim.visualizer_cfgs
                self.assertEqual(viewer.background_color, BACKGROUND_COLOR)
                self.assertEqual(bool(viewer.backend), viz != "none")
                self.assertEqual(cfg.scene.sky_light.spawn.color, (0.13, 0.13, 0.13))
        configure_viewer(cfg.sim)
        camera, = cfg.sim.visualizer_cfgs
        self.assertTrue(camera.headless)
        self.assertEqual(camera.background_color, BACKGROUND_COLOR)
        self.assertEqual(camera.window.size, (640, 384))

    def test_replay_ground_and_viewer_without_launch(self):
        self.assertEqual(len(set(BACKGROUND_COLOR)), 1)
        self.assertEqual(len(set(GROUND_COLOR)), 1)
        self.assertIsNot(ground_material(), ground_material())
        with patch("isaaclab.app.launch_simulation", side_effect=RuntimeError("stop before launch")) as start:
            with self.assertRaisesRegex(RuntimeError, "stop before launch"):
                with replay_npz_LW._scene("LW_Leg", "ovphysx", "cpu", "newton_gl", True):
                    self.fail("unexpected simulation launch")
        sim, scene = start.call_args.args[0]
        self.assertEqual(sim.visualizer_cfgs[0].background_color, BACKGROUND_COLOR)
        self.assertEqual(scene.ground.spawn.size, (12.0, 12.0, 0.02))
        self.assertEqual(scene.ground.init_state.pos, (0.0, 0.0, -0.01))
        self.assertEqual(scene.ground.spawn.visual_material.diffuse_color, GROUND_COLOR)
        self.assertEqual(scene.light.spawn.intensity, 2000.0)


class LWGroundStageTests(unittest.TestCase):
    def setUp(self):
        self.stage = Usd.Stage.CreateInMemory()
        scene = SimpleNamespace(terrain=SimpleNamespace(prim_path="/World/test"))
        configure_lw_visuals(scene, sim_utils.SimulationCfg())
        self.look = scene.lw_ground_look
        self.path = self.look.prim_path

    def apply_look(self):
        with sim_utils.use_stage(self.stage):
            return self.look.spawn.func(self.path, self.look.spawn)

    def test_grid_tint_preserves_texture_and_collision(self):
        shader = UsdShade.Shader.Define(self.stage, self.path + "/Looks/theGrid/Shader")
        tint = shader.CreateInput("diffuse_tint", Sdf.ValueTypeNames.Color3f)
        tint.Set(Gf.Vec3f(1.0))
        texture = shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset)
        texture.Set(Sdf.AssetPath("grid.png"))
        plane = UsdGeom.Plane.Define(self.stage, self.path + "/GroundPlane/CollisionPlane")
        UsdPhysics.CollisionAPI.Apply(plane.GetPrim())
        paths = [p.GetPath() for p in self.stage.Traverse()]
        self.apply_look()
        self.assertEqual(tint.Get(), Gf.Vec3f(*GROUND_COLOR))
        self.assertEqual(texture.Get().path, "grid.png")
        self.assertTrue(plane.GetPrim().HasAPI(UsdPhysics.CollisionAPI))
        self.assertEqual([p.GetPath() for p in self.stage.Traverse()], paths)

    def test_generated_mesh_keeps_geometry_and_physics_binding(self):
        mesh = UsdGeom.Mesh.Define(self.stage, self.path + "/mesh")
        points = mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)]).Get()
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        physics = UsdShade.Material.Define(self.stage, self.path + "/physicsMaterial")
        friction = UsdPhysics.MaterialAPI.Apply(physics.GetPrim()).CreateStaticFrictionAttr(0.75)
        binding = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
        binding.Bind(physics, materialPurpose="physics")
        self.apply_look()
        self.assertEqual(binding.ComputeBoundMaterial(materialPurpose="physics")[0].GetPath(), physics.GetPath())
        self.assertEqual(friction.Get(), 0.75)
        self.assertEqual(mesh.GetPointsAttr().Get(), points)
        self.assertEqual(sum(p.IsA(UsdGeom.Mesh) for p in self.stage.Traverse()), 1)
        visual, _ = binding.ComputeBoundMaterial()
        shader = UsdShade.Shader(visual.GetSurfaceOutput().GetConnectedSource()[0])
        self.assertEqual(shader.GetInput("diffuseColor").Get(), Gf.Vec3f(*GROUND_COLOR))
        self.assertAlmostEqual(shader.GetInput("roughness").Get(), 0.95)
        self.assertEqual(shader.GetInput("metallic").Get(), 0.0)
