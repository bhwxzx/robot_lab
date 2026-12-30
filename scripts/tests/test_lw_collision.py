# SPDX-License-Identifier: Apache-2.0

"""CPU collision tests. Set ROBOT_LAB_TEST_LW_USD to check a newly converted LW layer too."""

import hashlib
import os
import sys
import unittest
import xml.etree.ElementTree as ET
from itertools import combinations
from pathlib import Path

from robot_lab.assets.LW import (
    LW_BODY_NAMES,
    LW_JOINT_NAMES,
    LW_FILTERED_BODY_PAIRS,
    LW_URDF_PATH,
    LW_USD_PATH,
    lw_body_path,
    lw_body_prims,
    make_lw_cfg,
)

from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils

if not __package__:
    sys.path.append(str(Path(__file__).resolve().parents[2]))


def original_hashes(stage):
    return {
        layer.realPath: hashlib.sha256(Path(layer.realPath).read_bytes()).hexdigest()
        for layer in stage.GetUsedLayers() if layer.realPath
    }


class LWCollisionTests(unittest.TestCase):
    def setUp(self):
        self.stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(self.stage, 1.0)
        UsdGeom.SetStageUpAxis(self.stage, "Z")
        self.robot = self.stage.DefinePrim("/Robot")
        self.robot.GetReferences().AddReference(LW_USD_PATH)
        self.before = original_hashes(self.stage)

    def tearDown(self):
        self.assertEqual(original_hashes(self.stage), self.before)
        self.assertFalse(any(layer.dirty for layer in self.stage.GetUsedLayers() if layer.realPath))

    def test_source_schema(self):
        layers, assets, missing = UsdUtils.ComputeAllDependencies(LW_USD_PATH)
        self.assertFalse(missing)
        self.assertFalse(assets)
        self.assertEqual(len(layers), 8)
        root = Path(LW_USD_PATH).parent
        self.assertTrue(all(Path(layer.realPath).is_relative_to(root) for layer in layers))
        self.assertEqual(self.robot.GetVariantSet("Physics").GetVariantSelection(), "physics")
        links = lw_body_prims(self.robot)
        for name in LW_BODY_NAMES:
            self.assertEqual(str(links[name].GetPath()), lw_body_path(name, "/Robot"))
        joints = [p.GetName() for p in Usd.PrimRange(self.robot) if p.IsA(UsdPhysics.RevoluteJoint)]
        self.assertCountEqual(joints, LW_JOINT_NAMES)

    def test_spawned_pairs(self):
        import isaaclab.sim as sim_utils

        for mode in ("leg", "wheel"):
            cfg = make_lw_cfg(mode).spawn
            with sim_utils.use_stage(self.stage):
                robot = cfg.func(f"/{mode}", cfg)
            bodies = [p for p in Usd.PrimRange(robot) if p.HasAPI(UsdPhysics.RigidBodyAPI)]
            root, = (p for p in bodies if p.HasAPI(UsdPhysics.ArticulationRootAPI))
            for attr in ("physxArticulation:enabledSelfCollisions", "newton:selfCollisionEnabled"):
                self.assertTrue(root.GetAttribute(attr).Get())
            actual = [(p.GetName(), str(path)) for p in bodies
                      for path in p.GetRelationship("physics:filteredPairs").GetTargets()]
            self.assertCountEqual(actual, [(a, lw_body_path(b, f"/{mode}")) for a, b in LW_FILTERED_BODY_PAIRS])

    def test_diagnostic_pairs(self):
        from scripts.tools.check_lw_asset import diagnostic_pairs

        self.assertFalse(diagnostic_pairs("none"))
        expected = {("base_link", "left_thigh_link"), ("base_link", "right_thigh_link")}
        self.assertEqual(diagnostic_pairs("thighs"), expected)
        self.assertEqual(set(LW_FILTERED_BODY_PAIRS), expected)
        self.assertEqual(len(diagnostic_pairs("reference")), 45)
        with self.assertRaises(ValueError):
            diagnostic_pairs("unexpected")

    def test_wheel_reset_projections_match_complete_meshes(self):
        """Compare the reduced GPU model on CPU with full USD points and independent URDF kinematics."""
        import numpy as np
        import torch
        from scipy.spatial.transform import Rotation
        from robot_lab.tasks.manager_based.locomotion.velocity.mdp.events import _WheelFootClearance

        source = ET.parse(LW_URDF_PATH)
        points = {}
        joints = {}
        cache = UsdGeom.XformCache()
        for prim in Usd.PrimRange(self.robot, Usd.TraverseInstanceProxies()):
            if prim.IsA(UsdPhysics.RevoluteJoint):
                joints[prim.GetName()] = UsdPhysics.RevoluteJoint(prim)
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                owner = prim.GetParent()
                while not owner.HasAPI(UsdPhysics.RigidBodyAPI):
                    owner = owner.GetParent()
                if owner.GetName() in ("base_link", "right_foot_link", "left_foot_link"):
                    matrix, _ = cache.ComputeRelativeTransform(prim, owner)
                    np.testing.assert_allclose(matrix, np.eye(4), atol=1e-7)
                    points[owner.GetName()] = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)

        default = make_lw_cfg("wheel").init_state.joint_pos
        rng = np.random.default_rng(2718)
        q = np.array([default[j] for j in LW_JOINT_NAMES]) + rng.uniform(-0.21, 0.21, (128, 10))
        q[0] = [default[j] for j in LW_JOINT_NAMES]
        gaps = []
        for side, sign in (("right", -1), ("left", 1)):
            rotation = Rotation.identity(len(q))
            offset = np.zeros((len(q), 3))
            for part in ("hip", "thigh", "shank", "foot"):
                name = f"{side}_{part}_joint"
                joint = source.find(f"joint[@name='{name}']")
                origin = joint.find("origin")
                xyz = np.fromstring(origin.get("xyz"), sep=" ")
                axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
                usd = joints[name]
                np.testing.assert_allclose(usd.GetLocalPos0Attr().Get(), xyz, atol=1e-7)
                np.testing.assert_allclose(usd.GetLocalPos1Attr().Get(), 0.0, atol=1e-7)
                frame = usd.GetLocalRot0Attr().Get()
                self.assertEqual(frame, usd.GetLocalRot1Attr().Get())
                direction = np.eye(3)["XYZ".index(usd.GetAxisAttr().Get())]
                np.testing.assert_allclose(frame.Transform(tuple(direction)), axis, atol=1e-7)
                offset += rotation.apply(xyz)
                rotation *= Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" "))
                rotation *= Rotation.from_rotvec(q[:, LW_JOINT_NAMES.index(name), None] * axis)
            axes = np.array([[-0.10, sign, 0.0], [-0.02, sign, 0.04]])
            axes /= np.linalg.norm(axes, axis=-1, keepdims=True)
            base = (points["base_link"] @ axes.T).max(0)
            projected = (axes @ rotation.as_matrix()) @ points[f"{side}_foot_link"].T
            gaps.append((projected.min(-1) + offset @ axes.T - base).max(1))
        expected = np.minimum(*gaps)
        measured = _WheelFootClearance("cpu")(torch.tensor(q, dtype=torch.float32))
        np.testing.assert_allclose(measured.numpy(), expected, atol=1e-6)
        self.assertGreater(expected[0], 0.001)
        self.assertLess(expected.min(), 0.0)

    def test_newton_colliders(self):
        check_mesh_ownership(self, self.robot)


def check_mesh_ownership(test, robot):
    bodies = lw_body_prims(robot)
    owners = []
    for prim in Usd.PrimRange(robot, Usd.TraverseInstanceProxies()):
        if not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        test.assertTrue(prim.IsA(UsdGeom.Mesh))
        test.assertTrue(UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get())
        test.assertEqual(UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get(), "convexHull")
        test.assertGreater(len(UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get()), 0)
        owner = prim.GetParent()
        while owner and not owner.HasAPI(UsdPhysics.RigidBodyAPI):
            owner = owner.GetParent()
        test.assertTrue(owner)
        owners.append(owner)
    test.assertCountEqual(owners, bodies.values())


if os.environ.get("ROBOT_LAB_TEST_LW_USD"):

    class ConvertedLWTests(unittest.TestCase):
        def setUp(self):
            self.path = Path(os.environ["ROBOT_LAB_TEST_LW_USD"]).resolve(strict=True)
            self.stage = Usd.Stage.Open(str(self.path))
            self.before = original_hashes(self.stage)
            self.root = self.stage.GetDefaultPrim()
            self.bodies = lw_body_prims(self.root)
            self.prims = list(self.stage.Traverse(Usd.TraverseInstanceProxies()))

        def tearDown(self):
            self.assertEqual(original_hashes(self.stage), self.before)
            self.assertFalse(any(layer.dirty for layer in self.stage.GetUsedLayers() if layer.realPath))

        def test_unfiltered_mesh_ownership(self):
            self.assertEqual(self.root.GetVariantSet("Physics").GetVariantSelection(), "physics")
            check_mesh_ownership(self, self.root)
            joints = [p for p in self.prims if p.IsA(UsdPhysics.RevoluteJoint)]
            self.assertCountEqual([p.GetName() for p in joints], LW_JOINT_NAMES)
            for prim in joints:
                joint = UsdPhysics.Joint(prim)
                child = self.bodies[prim.GetName().removesuffix("_joint") + "_link"]
                self.assertEqual(joint.GetBody1Rel().GetTargets(), [child.GetPath()])
                self.assertEqual(joint.GetBody0Rel().GetTargets(), [child.GetParent().GetPath()])
                self.assertFalse(joint.GetCollisionEnabledAttr().Get())

        def test_spawn_filters_only_in_memory(self):
            import isaaclab.sim as sim_utils
            from scripts.tools.check_lw_asset import FILTERS, LWSceneCfg, configure_candidate, diagnostic_pairs

            for policy in FILTERS:
                scene = LWSceneCfg(num_envs=1, env_spacing=4.0)
                configure_candidate(scene, self.path, policy)
                stage = Usd.Stage.CreateInMemory()
                UsdGeom.SetStageMetersPerUnit(stage, 1.0)
                UsdGeom.SetStageUpAxis(stage, "Z")
                with sim_utils.use_stage(stage):
                    robot = scene.robot.spawn.func("/Robot", scene.robot.spawn)
                actual = {
                    (p.GetName(), path.name)
                    for p in Usd.PrimRange(robot) if p.HasAPI(UsdPhysics.FilteredPairsAPI)
                    for path in UsdPhysics.FilteredPairsAPI(p).GetFilteredPairsRel().GetTargets()
                }
                self.assertEqual(actual, diagnostic_pairs(policy))

        def test_nominal_stl_clearance(self):
            """Independently check original triangles at both presets, before convex approximation."""
            import coal
            import numpy as np
            from scipy.spatial.transform import Rotation

            urdf = Path(LW_URDF_PATH)
            source = ET.parse(urdf)
            loader = coal.MeshLoader()
            meshes = {}
            for link in source.findall("link"):
                (collision,) = link.findall("collision")
                origin = collision.find("origin")
                for field in ("xyz", "rpy"):
                    np.testing.assert_array_equal(np.fromstring(origin.get(field), sep=" "), np.zeros(3))
                mesh = collision.find("geometry/mesh")
                self.assertIsNone(mesh.get("scale"))
                meshes[link.get("name")] = loader.load(str(urdf.parent / mesh.get("filename")))
            self.assertCountEqual(meshes, LW_BODY_NAMES)
            for mode in ("leg", "wheel"):
                q = make_lw_cfg(mode).init_state.joint_pos
                transforms = {"base_link": coal.Transform3s.Identity()}
                adjacent = set()
                for name in LW_JOINT_NAMES:
                    joint = source.find(f"joint[@name='{name}']")
                    parent, child = (joint.find(key).get("link") for key in ("parent", "child"))
                    adjacent.add(frozenset((parent, child)))
                    origin = joint.find("origin")
                    rot = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy"), sep=" "))
                    axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
                    rot = rot * Rotation.from_rotvec(axis * q[name])
                    offset = coal.Transform3s(rot.as_matrix(), np.fromstring(origin.get("xyz"), sep=" "))
                    transforms[child] = transforms[parent] * offset
                self.assertEqual(len(adjacent), 10)
                for a, b in combinations(LW_BODY_NAMES, 2):
                    if frozenset((a, b)) in adjacent:
                        continue
                    gap = coal.distance(meshes[a], transforms[a], meshes[b], transforms[b],
                                        coal.DistanceRequest(), coal.DistanceResult())
                    self.assertGreater(gap, 0.0, (mode, a, b))


if __name__ == "__main__":
    unittest.main()
