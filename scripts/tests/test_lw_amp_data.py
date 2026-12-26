# SPDX-License-Identifier: BSD-3-Clause
"""Check the real paired releases and synthetic AMP boundary cases on CPU."""

import hashlib
import json
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import torch

import robot_lab.tasks  # noqa: F401
from robot_lab.rl.amp_data import AmpExpert, motion_segment
from robot_lab.rl.amp_rsi_data import AmpReferenceStates, rsi_settings
from robot_lab.tasks.manager_based.locomotion.velocity.config.LW.LW_Leg.agents.rsl_rl_amp_cfg import LWFlatAmpRunnerCfg


class ExpertTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(42)
        cls.cfg = LWFlatAmpRunnerCfg().to_dict()
        cls.expert = AmpExpert(cls.cfg, 0.02, "cpu")
        cls.root = Path(cls.cfg["amp_motion_files"][0]).parent.parent
        cls.paths = sorted((cls.root / "motion_amp_expert").glob("motion_*.txt"))

    def test_reference_path_override_and_corruption(self):
        local = rsi_settings(self.cfg)
        cfg = rsi_settings({**self.cfg, "amp_rsi_dataset_version": "missing", "amp_rsi_path": local["package"]})
        self.assertEqual(cfg, local)
        missing = {**cfg, "package": "/missing/lw_rsi"}
        with self.assertRaisesRegex(FileNotFoundError, "amp_rsi_path"):
            AmpReferenceStates(missing, .02, "cpu")
        original = Path.read_bytes
        for extension in (".txt", ".npz", ".json"):
            def damaged(path):
                raw = original(path)
                return raw + b"!" if path.suffix == extension else raw

            with self.subTest(extension=extension), patch.object(Path, "read_bytes", damaged):
                with self.assertRaisesRegex(ValueError, "checksum"):
                    AmpReferenceStates(cfg, .02, "cpu")

    def test_pairing_and_feature_projection(self):
        rsi = self.root.with_name(self.root.name + "_rsi")
        manifest = json.loads((rsi / "manifest.json").read_bytes())
        self.assertEqual(manifest["source_sha256sums"], self.expert.identity["sha256"])
        self.assertEqual(manifest["format_version"], "lw_rsi_v1")
        self.assertEqual(len(self.paths), 153)
        records = {r["amp_file"]: r for r in manifest["trajectories"]}
        self.assertEqual(set(records), {p.name for p in self.paths})
        frames = 0
        for i, path in enumerate(self.paths):
            raw, record = path.read_bytes(), records[path.name]
            self.assertEqual(hashlib.sha256(raw).hexdigest(), record["amp_sha256"])
            self.assertEqual(hashlib.sha256((rsi / record["file"]).read_bytes()).hexdigest(), record["sha256"])
            clip = json.loads(raw)
            self.assertEqual(len(clip["Frames"]), record["frames"])
            frames += record["frames"]
            first = round(clip.get("CruiseStart", 0) / 0.02)
            count = int(self.expert.counts[i])
            start = int(self.expert.starts[i])
            if clip["ClipType"] == "episode":
                self.assertEqual(first + count + 9, round(clip["BrakeStart"] / 0.02))
            else:
                self.assertEqual(count, 41)
            expected = torch.tensor(clip["Frames"])[first : first + count + 9, 6:28]
            if clip["ClipType"] == "stand":
                expected = torch.cat((expected, expected[:9]))
            torch.testing.assert_close(self.expert.frames[start : start + count + 9], expected)
            self.assertAlmostEqual(self.expert.weights[i].item(), clip["MotionWeight"], places=7)
        self.assertEqual(frames, 109353)

    def test_weighted_phase_balanced_starts(self):
        expert = self.expert
        self.assertEqual(expert.identity["sampling"], "motion_weight")
        source = torch.tensor([json.loads(path.read_bytes())["MotionWeight"] for path in self.paths])
        torch.testing.assert_close(expert.weights / expert.weights.sum(), source / source.sum())
        self.assertGreater(source.max(), source.min())
        starts = expert.preloaded
        self.assertEqual(len(starts), 200000)
        self.assertEqual(expert.counts.sum().item(), 39953)
        ids = torch.searchsorted(expert.starts, starts, right=True) - 1
        offsets = starts - expert.starts[ids]
        self.assertTrue(((offsets >= 0) & (offsets < expert.counts[ids])).all())
        self.assertEqual(len(ids.unique()), 153)
        stand = expert.weights.argmax()
        self.assertAlmostEqual((ids == stand).float().mean().item(), 0.05, delta=0.003)
        self.assertEqual(expert.phases[stand].item(), 1)
        for period in expert.phases.unique().tolist():
            if period > 1:
                mask = expert.phases[ids] == period
                counts = (offsets[mask] % period).bincount(minlength=period).float()
                self.assertLess((counts / counts.mean() - 1).abs().max().item(), 0.15)
        self.assertEqual(expert.sample(97).shape, (97, 220))

    def test_interpolation_and_seam(self):
        path = next(p for p in self.paths if "stand" in p.name)
        clip = json.loads(path.read_bytes())
        clip["Frames"] = [[float(i)] * 28 for i in range(5)]
        frames, wrap = motion_segment(clip, 0.01)
        self.assertFalse(wrap)
        np.testing.assert_allclose(frames[:, 0], np.arange(9) * 0.5)
        clip["Frames"] = [[1.0] * 28] * 5
        self.assertTrue(motion_segment(clip, 0.02)[1])

    def test_bad_release_fails_closed(self):
        clip = json.loads(self.paths[0].read_bytes())
        for key, value in (
            ("FrameLayout", []), ("JointNames", list(reversed(clip["JointNames"]))),
            ("FootNames", list(reversed(clip["FootNames"]))), ("RootVelocityFrame", "world"),
            ("FrameDuration", 0), ("Frames", [[0.0] * 22]), ("Frames", [[float("nan")] * 28]),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                motion_segment({**clip, key: value}, 0.02)
        with self.assertRaisesRegex(ValueError, "complete"):
            AmpExpert({**self.cfg, "amp_motion_files": [str(self.paths[0])]}, 0.02, "cpu")


if __name__ == "__main__":
    unittest.main()
