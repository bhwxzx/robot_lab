# SPDX-License-Identifier: Apache-2.0

"""CPU checks for the LW asset and standalone model conversion tools."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch
import xml.etree.ElementTree as ET

from isaaclab.actuators import DelayedPDActuatorCfg
from isaaclab.sim import converters

from robot_lab.assets.LW import (
    LW_BODY_NAMES,
    LW_JOINT_NAMES,
    LW_LEG_CFG,
    LW_POSITION_JOINT_NAMES,
    LW_URDF_PATH,
    LW_USD_PATH,
    LW_WHEEL_CFG,
    LW_WHEEL_JOINT_NAMES,
    make_lw_cfg,
)

if not __package__:
    sys.path.append(str(Path(__file__).resolve().parents[2]))

from scripts.tools import convert_mjcf, convert_urdf


class LWAssetTests(unittest.TestCase):
    def test_channel_order(self):
        names = (
            "right_hip_joint", "left_hip_joint", "right_thigh_joint", "left_thigh_joint",
            "right_shank_joint", "left_shank_joint", "right_foot_joint", "left_foot_joint",
            "right_wheel_joint", "left_wheel_joint",
        )
        self.assertEqual(LW_JOINT_NAMES, names)
        self.assertEqual(LW_POSITION_JOINT_NAMES, names[:8])
        self.assertEqual(LW_WHEEL_JOINT_NAMES, names[8:])
        self.assertEqual(LW_BODY_NAMES, ("base_link",) + tuple(n.replace("_joint", "_link") for n in names))
        for cfg in (LW_LEG_CFG, LW_WHEEL_CFG):
            self.assertEqual(tuple(cfg.joint_ordering), names)
            self.assertEqual(tuple(cfg.body_ordering), LW_BODY_NAMES)

    def test_start_poses(self):
        for cfg, height, thigh, shank, foot in (
            (LW_LEG_CFG, 0.72, -0.4363, -2.234, -0.4712),
            (LW_WHEEL_CFG, 0.725, 0.733, -0.1745, 0.0),
        ):
            state = cfg.init_state
            self.assertEqual(state.pos, (0.0, 0.0, height))
            self.assertEqual(state.rot, (0.0, 0.0, 0.0, 1.0))
            self.assertEqual(state.joint_vel, {".*": 0.0})
            self.assertEqual(
                tuple(state.joint_pos[n] for n in LW_JOINT_NAMES),
                (0, 0, thigh, -thigh, shank, -shank, foot, -foot, 0, 0),
            )
            self.assertEqual(cfg.soft_joint_pos_limit_factor, 0.9)

    def test_actuators(self):
        for cfg, delay in ((LW_LEG_CFG, 3), (LW_WHEEL_CFG, 6)):
            self.assertEqual(set(cfg.actuators), {"legs", "foots", "wheels"})
            for name, joints, expected in (
                ("legs", LW_JOINT_NAMES[:6], (90, 3, 120, 20, delay)),
                ("foots", LW_JOINT_NAMES[6:8], (28, 1.4, 27, 10, 3)),
                ("wheels", LW_JOINT_NAMES[8:], (0, 0.5, 40, 33, 3)),
            ):
                a = cfg.actuators[name]
                self.assertIsInstance(a, DelayedPDActuatorCfg)
                self.assertEqual(tuple(a.joint_names_expr), joints)
                self.assertEqual(
                    (a.stiffness, a.damping, a.actuator_effort_limit, a.actuator_velocity_limit, a.max_delay), expected
                )
                self.assertEqual((a.min_delay, a.armature), (0, 0.01))
                self.assertIsNone(a.joint_effort_limit)
                self.assertIsNone(a.joint_velocity_limit)

    def test_independent_variants(self):
        cfg = LW_WHEEL_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        cfg.actuators["legs"].max_delay = 3  # BeyondMimic override
        cfg.init_state.joint_pos["right_hip_joint"] = 1.0
        cfg.spawn.activate_contact_sensors = False
        self.assertEqual(LW_WHEEL_CFG.actuators["legs"].max_delay, 6)
        for other in (LW_LEG_CFG, LW_WHEEL_CFG, make_lw_cfg("wheel")):
            self.assertEqual(other.init_state.joint_pos["right_hip_joint"], 0.0)
            self.assertTrue(other.spawn.activate_contact_sensors)
            self.assertEqual(other.spawn.usd_path, LW_USD_PATH)
        with self.assertRaises(ValueError):
            make_lw_cfg("unknown")


class AssetConversionTests(unittest.TestCase):
    root = Path(__file__).resolve().parents[2]
    urdf = Path(LW_URDF_PATH)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.output = self.folder / "new output"
        self.mjcf = self.folder / "model.xml"
        self.mjcf.write_text(
            '<mujoco><worldbody><body><joint name="hinge"/><geom type="sphere" size=".1"/>'
            '</body></worldbody></mujoco>'
        )

    def reject(self, tool, args, message):
        errors = io.StringIO()
        with redirect_stderr(errors), redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as raised:
            tool.main(args)
        self.assertEqual(raised.exception.code, 2)
        self.assertIn(message, errors.getvalue())

    def test_standalone_and_module_help_without_site_packages(self):
        for tool in (convert_urdf, convert_mjcf):
            script = Path(tool.__file__)
            direct = subprocess.check_output([sys.executable, "-BS", str(script), "--help"], cwd=self.folder)
            module = subprocess.check_output(
                [sys.executable, "-BS", "-m", f"scripts.tools.{script.stem}", "--help"], cwd=self.root
            )
            self.assertEqual(direct, module)
            self.assertIn(b"--validate-only", direct)
            self.assertIn(b"--output_dir", direct)

    def test_lw_urdf_names_meshes_and_launcher_from_another_directory(self):
        root = ET.parse(self.urdf).getroot()
        self.assertCountEqual([node.get("name") for node in root.findall("link")], LW_BODY_NAMES)
        self.assertCountEqual([node.get("name") for node in root.findall("joint")], LW_JOINT_NAMES)
        meshes = {self.urdf.parent / node.attrib["filename"] for node in root.iter("mesh")}
        self.assertEqual(len(meshes), 11)
        self.assertTrue(all(p.is_file() and p.stat().st_size for p in meshes))
        env = dict(os.environ, PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
        output = subprocess.check_output(
            ["bash", str(self.root / "scripts/urdf_to_usd.sh"), "--validate-only", "--output_dir", self.output.name],
            cwd=self.folder, env=env, text=True, timeout=60,
        )
        for value in (str(self.urdf), str(self.output), "fix_base: False", "merge_fixed_joints: False",
                      "target_type: position", "stiffness: 0.0", "damping: 0.0", "No USD written"):
            self.assertIn(value, output)
        self.assertFalse(self.output.exists())

    def test_validate_only_needs_no_importer_or_simulation(self):
        with (
            patch.object(convert_urdf, "require_importer") as require,
            patch.object(converters, "UrdfConverter") as urdf,
            patch.object(converters, "MjcfConverter") as mjcf,
            patch("isaaclab.app.launch_simulation") as launch,
            redirect_stdout(io.StringIO()) as log,
        ):
            convert_urdf.main([str(self.urdf), "--validate-only"])
            convert_mjcf.main([str(self.mjcf), "--validate-only", "--output_dir", str(self.output)])
        for mock in (require, urdf, mjcf, launch):
            mock.assert_not_called()
        self.assertIn("stiffness: 100.0", log.getvalue())
        self.assertIn("damping: 1.0", log.getvalue())
        self.assertIn("MJCF bodies (including world)=2, joints=1", log.getvalue())
        self.assertFalse(self.output.exists())
        self.assertFalse(any(name == "omni.kit" or name.startswith("omni.kit.") for name in sys.modules))

    def test_invalid_models_and_unsupported_options(self):
        for flag in ("--import-sites", "--make-instanceable"):
            self.reject(convert_mjcf, [str(self.mjcf), flag, "--validate-only"], "does not support")
        for flag, value in (("--joint-stiffness", "-1"), ("--joint-damping", "nan")):
            self.reject(convert_urdf, [str(self.urdf), flag, value, "--validate-only"], "finite and nonnegative")
        self.reject(convert_mjcf, [str(self.urdf), "--validate-only"], "<mujoco>")
        self.reject(convert_urdf, [str(self.mjcf), "--validate-only"], "<robot>")
        self.mjcf.write_text('<mujoco><worldbody><geom type="bogus"/></worldbody></mujoco>')
        self.reject(convert_mjcf, [str(self.mjcf), "--validate-only"], "bogus")
        bad = self.folder / "bad.urdf"
        for fragment, message in (
            ('<link name="base"/>', "uniquely named"),
            ('<link name="other"/>', "one URDF root"),
            ('<joint name="j"><parent link="base"/><child link="unknown"/></joint>', "child link"),
            ('<link name="other"><visual><geometry><mesh filename="lost.stl"/></geometry></visual></link>'
             '<joint name="j" type="fixed"><parent link="base"/><child link="other"/></joint>', "lost.stl"),
        ):
            bad.write_text(f'<robot name="bad"><link name="base"/>{fragment}</robot>')
            self.reject(convert_urdf, [str(bad), "--validate-only"], message)

    def test_unsafe_output_rejected_before_importer(self):
        link = self.folder / "linked"
        link.symlink_to(self.folder, target_is_directory=True)
        paths = (self.folder, link / "out", self.folder / "sub" / ".." / "out", self.folder / "out.usd",
                 self.urdf.parent / "generated", Path(LW_USD_PATH))
        with patch.object(convert_urdf, "require_importer") as require:
            for tool, source in ((convert_urdf, self.urdf), (convert_mjcf, self.mjcf)):
                self.reject(tool, [str(source)], "--output_dir")
                for path in paths:
                    with self.subTest(path=path):
                        self.reject(tool, [str(source), "--output_dir", str(path)], "--output_dir")
            require.assert_not_called()

    def test_missing_importer_does_not_create_output(self):
        with patch("isaaclab.utils.version.standalone_importers_available", return_value=False):
            for tool, source in ((convert_urdf, self.urdf), (convert_mjcf, self.mjcf)):
                self.reject(tool, [str(source), "--output_dir", str(self.output)], "isaacsim-asset-isolated")
                self.assertFalse(self.output.exists())

    def test_directory_claimed_during_preflight_is_preserved(self):
        marker = self.output / "config.yaml"

        def reserve(kind):
            self.output.mkdir()
            marker.write_text("existing")

        with patch.object(convert_urdf, "require_importer", side_effect=reserve), patch.object(
            converters, "UrdfConverter"
        ) as converter:
            self.reject(convert_urdf, [str(self.urdf), "--output_dir", str(self.output)], str(self.output))
            converter.assert_not_called()
        self.assertEqual(marker.read_text(), "existing")

    def test_mock_importers_forward_options_and_report_actual_layers(self):
        cases = [
            (convert_urdf, self.urdf, "urdf", ["--merge-joints", "--joint-stiffness", "7",
             "--joint-damping", "0.25", "--joint-target-type", "velocity"],
             dict(merge_fixed_joints=True, override_joint_stiffness=7.0, override_joint_damping=0.25,
                  joint_target_type="velocity")),
            (convert_mjcf, self.mjcf, "mjcf", ["--merge-mesh", "--collision-from-visuals",
             "--self-collision", "--import-physics-scene"],
             dict(merge_mesh=True, collision_from_visuals=True, allow_self_collision=True, import_scene=True)),
        ]
        for tool, source, kind, options, expected in cases:
            folder = self.output / kind
            actual = folder / "nested" / "generated.usda"

            def emit():
                actual.parent.mkdir()
                actual.write_text('#usda 1.0\n\ndef Xform "Stub" {}\n')
                return str(actual)

            # Keep the real Isaac Lab converter, path selection and sidecars. Stub only the optional importer.
            module = MagicMock()
            importer = getattr(module, kind.upper() + "Importer")
            getattr(importer.return_value, "import_" + kind).side_effect = emit
            with (
                patch("isaaclab.utils.version.standalone_importers_available", return_value=True),
                patch.dict(sys.modules, {f"isaacsim.asset.importer.{kind}": module}),
                redirect_stdout(io.StringIO()) as log,
            ):
                path = tool.main([str(source), "--output_dir", str(folder), "--fix-base", *options])
            self.assertEqual(path, actual)
            self.assertIn(str(actual), log.getvalue())
            self.assertTrue((folder / "config.yaml").is_file())
            self.assertEqual(json.loads((folder / ".asset_hash").read_text())["generated"], "nested/generated.usda")
            kwargs = getattr(module, kind.upper() + "ImporterConfig").call_args.kwargs
            for key, value in dict(expected, fix_base=True, usd_path=str(folder)).items():
                self.assertEqual(kwargs[key], value)
            self.assertTrue({"import_sites", "make_instanceable"}.isdisjoint(kwargs))

    def test_refuse_missing_empty_or_escaped_result(self):
        outside = self.folder / "outside.usda"
        outside.write_text("original")
        with patch.object(convert_urdf, "require_importer"), patch.object(converters, "UrdfConverter") as converter:
            for case in ("missing", "empty", "escaped"):
                folder = self.folder / case
                result = folder / "result.usda"

                def fake_convert(cfg):
                    if case == "empty":
                        result.touch()
                    elif case == "escaped":
                        result.symlink_to(outside)
                    return MagicMock(usd_path=str(result))

                converter.side_effect = fake_convert
                error = "Unexpected USD output path" if case == "escaped" else "Expected a nonempty USD"
                self.reject(convert_urdf, [str(self.urdf), "--output_dir", str(folder)], error)
        self.assertEqual(outside.read_text(), "original")

    def _convert_and_open(self, command, source, root_body, collision_count):
        """Run the actual CLI, then open the reported root layer with all payloads."""
        import yaml
        from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils

        env = dict(os.environ, PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"])
        result = subprocess.run(
            [*command, "--output_dir", str(self.output)], cwd=self.folder, env=env,
            capture_output=True, text=True, timeout=180,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        record = json.loads((self.output / ".asset_hash").read_text())
        config = yaml.safe_load((self.output / "config.yaml").read_text())
        self.assertTrue(record["hash"])
        self.assertEqual(config["asset_path"], str(source))
        self.assertEqual(config["usd_dir"], str(self.output))
        self.assertFalse(config["fix_base"])
        layer = (self.output / record["generated"]).resolve(strict=True)
        self.assertTrue(layer.is_relative_to(self.output))
        self.assertIn(f"Generated USD file: {layer}", result.stdout)
        layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(layer))
        self.assertFalse(unresolved)
        for path in [item.realPath for item in layers] + list(assets):
            self.assertTrue(Path(path).resolve(strict=True).is_relative_to(self.output), path)

        stage = Usd.Stage.Open(str(layer))
        self.assertFalse(stage.GetCompositionErrors())
        self.assertEqual(UsdGeom.GetStageUpAxis(stage), "Z")
        self.assertEqual(UsdGeom.GetStageMetersPerUnit(stage), 1.0)
        variants = stage.GetDefaultPrim().GetVariantSet("Physics")
        self.assertEqual(variants.GetVariantSelection(), "physics")
        prims = list(stage.Traverse(Usd.TraverseInstanceProxies()))
        self.assertEqual([p.GetName() for p in prims if p.HasAPI(UsdPhysics.ArticulationRootAPI)], [root_body])
        self.assertEqual(sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in prims), collision_count)
        self.assertFalse(any(p.IsA(UsdPhysics.FixedJoint) for p in prims))
        return stage

    # The default CPU suite also runs on workstations without the optional wheels.
    if os.environ.get("ROBOT_LAB_TEST_IMPORTERS") == "1":

        def test_real_lw_urdf(self):
            from pxr import UsdPhysics

            stage = self._convert_and_open(["bash", self.root / "scripts/urdf_to_usd.sh"], self.urdf, "base_link", 11)
            bodies = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
            self.assertCountEqual([p.GetName() for p in bodies], LW_BODY_NAMES)
            source = ET.parse(self.urdf).getroot()
            masses = {
                link.get("name"): float(link.find("inertial/mass").get("value")) for link in source.findall("link")
            }
            for body in bodies:
                mass = UsdPhysics.MassAPI(body)
                self.assertAlmostEqual(mass.GetMassAttr().Get(), masses[body.GetName()], delta=1e-6)
                self.assertTrue(all(math.isfinite(v) and v > 0 for v in mass.GetDiagonalInertiaAttr().Get()))

            joints = [p for p in stage.Traverse() if p.IsA(UsdPhysics.Joint)]
            self.assertCountEqual([p.GetName() for p in joints], LW_JOINT_NAMES)
            for prim in joints:
                self.assertTrue(prim.IsA(UsdPhysics.RevoluteJoint))
                joint = UsdPhysics.RevoluteJoint(prim)
                spec = source.find(f"joint[@name='{prim.GetName()}']")
                for rel, role in ((joint.GetBody0Rel(), "parent"), (joint.GetBody1Rel(), "child")):
                    (target,) = rel.GetTargets()
                    self.assertEqual(stage.GetPrimAtPath(target).GetName(), spec.find(role).get("link"))
                bounds = (joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get())
                limits = spec.find("limit")
                if spec.get("type") == "continuous":
                    self.assertEqual(bounds, (-math.inf, math.inf))
                else:
                    for actual, attr in zip(bounds, ("lower", "upper"), strict=True):
                        self.assertAlmostEqual(math.radians(actual), float(limits.get(attr)), delta=1e-6)
                self.assertTrue(prim.HasAPI(UsdPhysics.DriveAPI, "angular"))
                drive = UsdPhysics.DriveAPI(prim, "angular")
                self.assertEqual(drive.GetMaxForceAttr().Get(), float(limits.get("effort")))
                self.assertEqual((drive.GetStiffnessAttr().Get(), drive.GetDampingAttr().Get()), (0.0, 0.0))

        def test_real_ant_mjcf(self):
            import mujoco
            import newton
            from pxr import Usd, UsdPhysics

            source = Path(newton.__file__).parent / "examples/assets/nv_ant.xml"
            model = mujoco.MjModel.from_xml_path(str(source))
            command = [sys.executable, "-B", convert_mjcf.__file__, source]
            stage = self._convert_and_open(command, source, "torso", model.ngeom)
            bodies = [p.GetName() for p in stage.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
            self.assertCountEqual(bodies, [model.body(i).name for i in range(1, model.nbody)])
            # The free joint becomes a floating articulation root in USD.
            hinges = [
                model.joint(i).name for i, kind in enumerate(model.jnt_type) if kind == mujoco.mjtJoint.mjJNT_HINGE
            ]
            joints = [p.GetName() for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)]
            self.assertCountEqual(joints, hinges)
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                self.assertTrue(stage.GetDefaultPrim().GetVariantSet("Physics").SetVariantSelection("mujoco"))
            self.assertFalse(stage.GetCompositionErrors())
            actuators = [p for p in stage.Traverse() if p.GetTypeName() == "MjcActuator"]
            self.assertEqual(len(actuators), model.nu)
            targets = []
            for actuator in actuators:
                (target,) = actuator.GetRelationship("mjc:target").GetTargets()
                self.assertTrue(stage.GetPrimAtPath(target).IsA(UsdPhysics.RevoluteJoint))
                targets.append(target.name)
            self.assertCountEqual(targets, hinges)


if __name__ == "__main__":
    unittest.main()
