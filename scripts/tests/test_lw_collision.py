# SPDX-License-Identifier: Apache-2.0

"""Check the original USD and spawned LW collision geometry without writing a layer."""

import hashlib
import unittest
from pathlib import Path

from robot_lab.assets.LW import (
    LW_BODY_NAMES,
    LW_JOINT_NAMES,
    LW_USD_PATH,
    _expand_lw_collision_groups,
    _prepare_lw_collisions,
)

from pxr import Usd, UsdGeom, UsdPhysics


def original_hashes(stage):
    return {
        layer.realPath: hashlib.sha256(Path(layer.realPath).read_bytes()).hexdigest()
        for layer in stage.GetUsedLayers() if layer.realPath
    }


def group_pairs(robot):
    groups = [p for p in robot.GetChildren() if p.IsA(UsdPhysics.CollisionGroup)]
    members = {p.GetPath(): p.GetRelationship("collection:colliders:includes").GetTargets() for p in groups}
    return {
        tuple(sorted((a.name, b.name)))
        for p in groups
        for other in p.GetRelationship("physics:filteredGroups").GetTargets()
        for a in members[p.GetPath()] for b in members[other] if a != b
    }


class LWCollisionTests(unittest.TestCase):
    def setUp(self):
        self.stage = Usd.Stage.CreateInMemory()
        self.robot = self.stage.DefinePrim("/Robot")
        self.robot.GetReferences().AddReference(LW_USD_PATH)
        self.before = original_hashes(self.stage)

    def tearDown(self):
        self.assertEqual(original_hashes(self.stage), self.before)
        self.assertFalse(any(layer.dirty for layer in self.stage.GetUsedLayers() if layer.realPath))

    def test_source_schema(self):
        prims = list(Usd.PrimRange(self.robot, Usd.TraverseInstanceProxies()))
        bodies = [p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)]
        joints = [p for p in prims if p.IsA(UsdPhysics.RevoluteJoint)]
        self.assertCountEqual([p.GetName() for p in bodies], LW_BODY_NAMES)
        self.assertCountEqual([p.GetName() for p in joints], LW_JOINT_NAMES)
        self.assertEqual(len(group_pairs(self.robot)), 45)
        self.assertEqual(sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in prims), 11)
        self.assertEqual(len(self.before), 5)

    def test_ovphysx_pairs(self):
        expected = group_pairs(self.robot)
        _expand_lw_collision_groups(self.robot)
        _expand_lw_collision_groups(self.robot)
        self.assertFalse(group_pairs(self.robot))
        actual = {
            tuple(sorted((body.GetName(), target.name)))
            for body in self.robot.GetChildren()
            if body.HasAPI(UsdPhysics.FilteredPairsAPI)
            for target in UsdPhysics.FilteredPairsAPI(body).GetFilteredPairsRel().GetTargets()
        }
        self.assertEqual(actual, expected)
        self.assertEqual(len(actual), 45)

    def test_newton_colliders(self):
        pairs = group_pairs(self.robot)
        _prepare_lw_collisions(self.robot)
        _prepare_lw_collisions(self.robot)
        self.assertEqual(group_pairs(self.robot), pairs)
        for name in LW_BODY_NAMES:
            body = self.robot.GetChild(name)
            colliders = [
                p for p in Usd.PrimRange(body, Usd.TraverseInstanceProxies()) if p.HasAPI(UsdPhysics.CollisionAPI)
            ]
            self.assertEqual(len(colliders), 1)
            mesh = colliders[0]
            self.assertTrue(mesh.IsA(UsdGeom.Mesh))
            self.assertIn("/collisions/", str(mesh.GetPath()))
            self.assertEqual(UsdPhysics.MeshCollisionAPI(mesh).GetApproximationAttr().Get(), "convexHull")


if __name__ == "__main__":
    unittest.main()
