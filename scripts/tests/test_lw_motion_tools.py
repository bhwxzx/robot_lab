# SPDX-License-Identifier: Apache-2.0
"""Isolated CPU coverage of LW sampling, CLI dispatch, publication and replay."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from robot_lab.assets.LW import LW_BODY_NAMES, LW_JOINT_NAMES
from robot_lab.tasks.manager_based.beyondmimic.mdp.motion_data import LWMotion
from scripts.tests.test_lw_motion_tools_runtime import REFERENCES, compare
from scripts.tools.beyondmimic import csv_to_npz_LW as convert, replay_npz_LW as replay

ROOT = Path(__file__).resolve().parents[2] / "source/robot_lab/robot_lab/datasets/LW/motion_beyondmimic/se3_trajopt"


def paths(robot):
    npz = ROOT / REFERENCES[robot]
    return npz.with_name(npz.name.replace("_50hz.npz", "_60hz.csv")), npz


def reference(robot):
    motion = replay.read_motion(paths(robot)[1], robot)
    return {k: getattr(motion, k).numpy() for k in replay.SHAPES}


class MotionToolTests(unittest.TestCase):
    def setUp(self):
        evidence = os.environ.get("LW_MOTION_TEST_EVIDENCE")
        if evidence:
            self.folder = Path(evidence) / self._testMethodName
            self.folder.mkdir()
        else:
            tmp = TemporaryDirectory()
            self.addCleanup(tmp.cleanup)
            self.folder = Path(tmp.name)

    def test_all_frames_against_both_historical_formats_and_source(self):
        for robot in REFERENCES:
            csv, npz = paths(robot)
            samples, source = convert.read_csv(csv)
            self.assertEqual((source["frames"], source["frame_range"], len(samples)), (204, [1, 204], 170))
            self.assertEqual(source["sha256"], convert.digest(csv))
            old = replay.Samples.from_motion(replay.read_motion(npz, robot))
            for key in ("joint_pos", "joint_vel"):
                np.testing.assert_allclose(getattr(samples, key), getattr(old, key),
                                           rtol=0, atol=2e-6 if key == "joint_pos" else 6e-5)
            np.testing.assert_allclose(samples.pose[:, :3], old.pose[:, :3], rtol=0, atol=1e-6)
            angle = Rotation.from_quat(samples.pose[:, 3:]) * Rotation.from_quat(old.pose[:, 3:]).inv()
            self.assertLess(angle.magnitude().max(), 2e-4)
            np.testing.assert_allclose(samples.velocity, old.velocity, rtol=0, atol=2e-3)
            data = np.loadtxt(csv, delimiter=",")
            expected = np.stack([np.interp(np.arange(170) / 50, np.arange(204) / 60, c) for c in data.T], axis=1)
            np.testing.assert_allclose(samples.pose[:, :3], expected[:, :3], atol=1e-6, rtol=0)
            np.testing.assert_allclose(samples.joint_pos, expected[:, 7:], atol=2e-6, rtol=0)
            np.testing.assert_allclose(samples.joint_vel, np.gradient(expected[:, 7:], 0.02, axis=0),
                                       atol=6e-5, rtol=0)

    def test_inclusive_source_crop_exclusive_time_grid_and_world_omega(self):
        csv = self.folder / "spin.csv"
        rows = np.zeros((13, 17))
        t = np.arange(13) / 60
        rows[:, 0] = 2 * t
        rows[:, 7:] = t[:, None] * np.arange(1, 11)
        # World Z rotation applied to a nontrivial initial tilt with alternating quaternion signs.
        spin = Rotation.from_euler("z", 3 * t[:, None]) * Rotation.from_euler("x", 0.7)
        rows[:, 3:7] = spin.as_quat()
        rows[1::2, 3:7] *= -1
        np.savetxt(csv, rows, delimiter=",")
        samples, source = convert.read_csv(csv, frame_range=(3, 9))
        self.assertEqual((len(samples), source["frame_range"]), (5, [3, 9]))
        np.testing.assert_allclose(samples.pose[:, 0], 2 * (2 / 60 + np.arange(5) / 50), atol=1e-6)
        np.testing.assert_allclose(samples.velocity, np.tile([2, 0, 0, 0, 0, 3], (5, 1)), atol=1e-5)
        np.testing.assert_allclose(samples.joint_vel, np.tile(np.arange(1, 11), (5, 1)), atol=1e-5)

    def test_legacy_small_angle_hold_and_antipodes(self):
        q = torch.tensor([[0, 0, 0, 1]], dtype=torch.float32)
        other = torch.tensor([[0.0005, 0, 0, 0.99999988]])
        np.testing.assert_array_equal(convert._interpolate_quats(q, other, torch.tensor([[0.75]])), q)
        np.testing.assert_array_equal(convert._interpolate_quats(q, -q, torch.tensor([[0.75]])), q)

    def test_rates_and_frame_ranges(self):
        csv, _ = paths("LW_Leg")
        for kwargs in [dict(input_fps=0), dict(input_fps=-60), dict(output_fps=60),
                       *(dict(frame_range=r) for r in ((0, 20), (20, 5), (3, 205), (7, 7), (1, 3)))]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                convert.read_csv(csv, **kwargs)

    def test_reject_invalid_csv(self):
        valid = np.loadtxt(paths("LW_Leg")[0], delimiter=",")[:10]
        for i, invalid in enumerate((valid[:, :-1], np.column_stack([valid, valid[:, 1]]), valid * np.nan,
                                     valid * 2, np.zeros_like(valid))):
            path = self.folder / f"invalid{i}.csv"
            np.savetxt(path, invalid, delimiter=",")
            with self.assertRaises(ValueError):
                convert.read_csv(path)
        for i, data in enumerate(("", "a,b,c\n", "1,2\n\n3,4\n")):
            path = self.folder / f"header{i}.csv"
            path.write_text(data)
            with self.assertRaises(ValueError):
                convert.read_csv(path)

    def test_publish_real_arrays_and_read_every_channel(self):
        for robot in REFERENCES:
            csv, npz = paths(robot)
            path = self.folder / robot / npz.name
            _, source = convert.read_csv(csv)
            states = reference(robot)
            manifest = convert.publish(path, states, source, robot, "ovphysx", convert.asset_hashes())
            self.assertEqual(manifest["output"]["sha256"], convert.digest(path))
            self.assertEqual(manifest["motion_format"]["npz_quaternion_order"], "wxyz")
            self.assertEqual(manifest["input"]["sha256"], convert.digest(csv))
            with np.load(npz, allow_pickle=False) as gold, np.load(path, allow_pickle=False) as written:
                self.assertEqual(set(gold.files), set(written.files))
                for key in gold.files:
                    np.testing.assert_array_equal(written[key], gold[key])
            motion = LWMotion(path, LW_BODY_NAMES[:9])
            np.testing.assert_array_equal(motion.body_pos_w, states["body_pos_w"][:, :9])

    def test_reject_changed_sources_or_invalid_snapshots_before_writing(self):
        robot = "LW_Leg"
        _, source = convert.read_csv(paths(robot)[0])
        arrays, assets = reference(robot), convert.asset_hashes()
        self.assertEqual(set(assets), {
            "LW.usda", "payloads/base.usda", "payloads/robot.usda", "payloads/geometries.usd",
            "payloads/instances.usda", "payloads/Physics/physics.usda", "payloads/Physics/physx.usda",
            "payloads/Physics/mujoco.usda",
        })
        out = self.folder / "new" / "bad.npz"
        for source_info, hashes in [(dict(source, sha256="x"), assets), (source, {}), (source, {**assets, "LW.usda": "changed"})]:
            with self.assertRaises(ValueError):
                convert.publish(out, arrays, source_info, robot, "ovphysx", hashes)
        for key, bad in [("joint_pos", arrays["joint_pos"].astype(np.float64)),
                         ("body_pos_w", arrays["body_pos_w"][:-1]), ("joint_vel", arrays["joint_vel"] * np.nan),
                         ("body_quat_w", arrays["body_quat_w"] * 0)]:
            with self.assertRaises(ValueError):
                convert.publish(out, {**arrays, key: bad}, source, robot, "ovphysx", assets)
        self.assertFalse(out.parent.exists())

    def test_no_overwrite_or_dataset_output(self):
        csv, npz = paths("LW_Wheel")
        reserved = self.folder / "collision"
        reserved.mkdir()
        marker = reserved / "conversion_manifest.json"
        marker.write_text("original")
        for path in [npz, ROOT / "new" / "motion.npz", reserved / "motion.npz",
                     self.folder / "bad" / "motion.txt", self.folder / ".." / "target" / "motion.npz"]:
            with self.assertRaises((ValueError, FileExistsError)):
                replay.check_destination(path)
        with patch.object(replay, "run") as fk, self.assertRaises(FileExistsError):
            convert.main(["--robot", "LW_Wheel", "--input_file", str(csv), "--output_name", str(npz)])
        fk.assert_not_called()
        self.assertEqual(marker.read_text(), "original")

    def test_reject_missing_or_tampered_manifest_and_robot(self):
        _, path = paths("LW_Wheel")
        with self.assertRaisesRegex(ValueError, "robot"):
            replay.read_motion(path, "LW_Leg")
        with self.assertRaisesRegex(ValueError, "robot"):
            replay.read_motion(paths("LW_Leg")[1], "LW_Wheel")
        new = self.folder / "orphan.npz"
        new.write_bytes(path.read_bytes())
        with self.assertRaises(FileNotFoundError):
            replay.read_motion(new, "LW_Wheel")
        manifest = json.loads(path.with_name("conversion_manifest.json").read_bytes())
        manifest["output"]["sha256"] = "0" * 64
        new.with_name("conversion_manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            replay.read_motion(new, "LW_Wheel")

    def test_conversion_and_replay_cli_share_real_published_reference(self):
        csv, npz = paths("LW_Wheel")
        dest = self.folder / "wheel" / npz.name
        arrays = reference("LW_Wheel")
        with patch.object(replay, "run", return_value=arrays) as fk:
            convert.main(["--input_file", str(csv), "--robot", "LW_Wheel", "--output_name", str(dest)])
            self.assertEqual(fk.call_args.args[2], "ovphysx")
            replay.main(["--motion_file", str(dest), "--robot", "LW_Wheel", "--physics", "newton_mjwarp"])
            self.assertEqual(fk.call_args.args[2], "newton_mjwarp")
            np.testing.assert_array_equal(fk.call_args.args[0].joint_vel, arrays["joint_vel"])
            with self.assertRaises(FileExistsError):
                convert.main(["--input_file", str(csv), "--robot", "LW_Wheel", "--output_name", str(dest)])
            self.assertEqual(fk.call_count, 2)

    def test_bounded_replay_starts_at_zero_and_copies_proxy_data(self):
        robot = "LW_Leg"
        samples = replay.Samples.from_motion(replay.read_motion(paths(robot)[1], robot))
        sim = SimpleNamespace(device="cpu", get_physics_step_count=lambda: 0)
        frame_ids = []
        proxy = {k: torch.empty(shape) for k, shape in replay.SHAPES.items()}

        def write(sim, scene, pose, velocity, position, speed):
            i = len(frame_ids) % 4
            torch.testing.assert_close(position, samples.joint_pos[i:i + 1])
            torch.testing.assert_close(pose, samples.pose[i:i + 1])
            frame_ids.append(i)
            for t in proxy.values():
                t.fill_(i)
            return proxy

        with patch.object(replay, "_scene") as ctx, patch.object(replay, "_write_frame", side_effect=write):
            ctx.return_value.__enter__.return_value = (sim, None)
            arrays = replay.run(samples, robot, "ovphysx", "cpu", frames=4, loops=2)
            self.assertEqual(frame_ids, list(range(4)) * 2)
            np.testing.assert_array_equal(arrays["joint_pos"][:, 0], np.arange(4))
            for kwargs in [dict(loops=0), dict(frames=0), dict(frames=171), dict(capture_dir=self.folder)]:
                with self.assertRaises(ValueError):
                    replay.run(samples, robot, "ovphysx", "cpu", **kwargs)

    def test_comparison_is_sensitive_to_order_velocity_and_quaternion_norm(self):
        gold = reference("LW_Leg")
        changed = {**gold, "body_quat_w": -gold["body_quat_w"]}
        self.assertTrue(all(r["passed"] for r in compare(changed, gold).values()))
        changed["joint_vel"] = gold["joint_vel"][:, ::-1]
        changed["body_quat_w"] *= 1.01
        changed["body_lin_vel_w"] = gold["body_lin_vel_w"] + 0.01
        errors = compare(changed, gold)
        for field in ("quaternion_norm", "joint_vel", "body_lin_vel_w"):
            self.assertFalse(errors[field]["passed"])
        self.assertEqual(len(LW_JOINT_NAMES), 10)
        self.assertEqual(len(LW_BODY_NAMES), 11)
