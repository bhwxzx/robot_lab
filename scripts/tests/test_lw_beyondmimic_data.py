# SPDX-License-Identifier: Apache-2.0
"""Check both historical LW mappings against the independent 60 Hz source data."""

import hashlib
import io
import json
import unittest
from importlib.resources import files
from pathlib import Path
from unittest.mock import patch

import numpy as np

from robot_lab.assets.LW import LW_BODY_NAMES
from robot_lab.tasks.manager_based.beyondmimic.mdp.motion_data import LWMotion

ROOT = files("robot_lab").joinpath("datasets/LW/motion_beyondmimic/se3_trajopt")
MOTIONS = {
    "leg": ROOT / "leg_to_wheel/2026-10-08/leg_to_wheel_transform_50hz.npz",
    "wheel": ROOT / "wheel_to_leg/2026-10-23/wheel_to_leg_transform_50hz.npz",
}
CSV_SHA256 = {
    "leg": "ef3ced90bda48a949c21e20cdc4e35cd105198746773471c424af171c1d7f4ad",
    "wheel": "791632a4bbd9d19da77fed85b0d291e65a992f941cf7a8484f15e2bb9519df1c",
}


class MotionDataTests(unittest.TestCase):
    def test_all_frames_and_public_columns(self):
        for kind, path in MOTIONS.items():
            with self.subTest(kind=kind), np.load(path, allow_pickle=False) as archive:
                motion = LWMotion(path, LW_BODY_NAMES)
                self.assertEqual((motion.time_step_total, motion.fps), (170, 50))
                joints = [1, 0, 3, 2, 5, 4, 8, 6, 9, 7]
                bodies = [0, 2, 1, 4, 3, 6, 5, 9, 7, 10, 8]
                for name in ("joint_pos", "joint_vel"):
                    np.testing.assert_array_equal(getattr(motion, name), archive[name][:, joints])
                for name in ("body_pos_w", "body_lin_vel_w", "body_ang_vel_w", "body_quat_w"):
                    expected = archive[name][:, bodies]
                    if name == "body_quat_w":
                        expected = expected[..., [1, 2, 3, 0]]
                    np.testing.assert_array_equal(getattr(motion, name), expected)
                tracked = LWMotion(path, (LW_BODY_NAMES[0], LW_BODY_NAMES[8], LW_BODY_NAMES[1]))
                np.testing.assert_array_equal(tracked.body_pos_w, motion.body_pos_w[:, [0, 8, 1]])

    def test_original_csv_interpolation_and_velocity(self):
        for kind, path in MOTIONS.items():
            with self.subTest(kind=kind):
                csv = path.with_name(path.name.replace("50hz.npz", "60hz.csv"))
                self.assertEqual(hashlib.sha256(csv.read_bytes()).hexdigest(), CSV_SHA256[kind])
                source = np.loadtxt(csv, delimiter=",")
                self.assertEqual(source.shape, (204, 17))
                samples = np.array([np.interp(np.arange(170) / 50, np.arange(204) / 60, col) for col in source.T]).T
                motion = LWMotion(path, LW_BODY_NAMES[:9])
                np.testing.assert_allclose(motion.joint_pos, samples[:, 7:], atol=2e-6, rtol=0)
                np.testing.assert_allclose(motion.joint_vel, np.gradient(samples[:, 7:], 0.02, axis=0), atol=4e-5, rtol=0)
                np.testing.assert_allclose(motion.body_pos_w[:, 0], samples[:, :3], atol=1e-6, rtol=0)
                # The 60 Hz CSV stores XYZW. Compare orientations modulo quaternion sign.
                quat = samples[:, 3:7]
                quat /= np.linalg.norm(quat, axis=1, keepdims=True)
                dot = np.sum(motion.body_quat_w[:, 0].numpy() * quat, axis=-1)
                np.testing.assert_allclose(np.abs(dot), 1.0, atol=2e-6, rtol=0)

    def test_untrusted_metadata_and_invalid_selectors(self):
        for path in MOTIONS.values():
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                with patch.object(Path, "read_bytes", return_value=b"bad"):
                    LWMotion(path, LW_BODY_NAMES)
            for names in ((), ("other",), ("base_link", "base_link"), LW_BODY_NAMES[::-1]):
                with self.assertRaises(ValueError):
                    LWMotion(path, names)
            with self.assertRaisesRegex(ValueError, "50 Hz"):
                LWMotion(path, LW_BODY_NAMES, step_dt=0.01)
            manifest = json.loads(path.with_name("conversion_manifest.json").read_text())
            for key in manifest["motion_format"]:
                if key.startswith("npz_") and key.endswith("order"):
                    changed = json.loads(json.dumps(manifest))
                    changed["motion_format"][key] = changed["motion_format"][key][::-1]
                    with self.subTest(key=key), patch.object(Path, "read_text", return_value=json.dumps(changed)):
                        with self.assertRaises(ValueError):
                            LWMotion(path, LW_BODY_NAMES)

    def test_corrupt_arrays_rejected_even_with_matching_digest(self):
        path = MOTIONS["leg"]
        manifest = json.loads(path.with_name("conversion_manifest.json").read_text())
        with np.load(path, allow_pickle=False) as archive:
            data = dict(archive)
        for key, value in (
            ("joint_pos", data["joint_pos"][:, :-1]), ("fps", np.array([60])),
            ("body_pos_w", data["body_pos_w"][:-1]), ("joint_vel", np.full_like(data["joint_vel"], np.nan)),
            ("body_quat_w", np.zeros_like(data["body_quat_w"])), ("extra", np.zeros(1)), ("body_ang_vel_w", None),
        ):
            payload = io.BytesIO()
            arrays = {**data, key: value}
            np.savez(payload, **{k: v for k, v in arrays.items() if v is not None})
            manifest["output"]["sha256"] = hashlib.sha256(payload.getvalue()).hexdigest()
            with self.subTest(key=key), patch.object(Path, "read_text", return_value=json.dumps(manifest)), \
                    patch.object(Path, "read_bytes", return_value=payload.getvalue()):
                with self.assertRaises(ValueError):
                    LWMotion(path, LW_BODY_NAMES)
