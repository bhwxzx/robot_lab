# SPDX-License-Identifier: Apache-2.0
"""Recompute deployed LW tracking actions and errors from serialized CPU modules."""

import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from scripts.tests.test_lw_motion_export import pair
from scripts.tests import test_lw_motion_evaluation_telemetry as fixture
from evaluation.artifacts import Artifact, digest
from policy_evaluation_evidence import EvaluationEvidenceError, validate_motion_telemetry


class MotionArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.root = Path(folder.name)
        cls.actor, cls.contract, cls.profile, cls.payloads, _ = pair()
        path = cls.root / "model_0.pt"
        torch.save({"actor_state_dict": cls.actor.state_dict()}, path)
        cls.checkpoint = fixture.reference(path)
        cls.case = fixture.MotionTelemetryTests.short_scenario()

    def test_hash_and_bad_tensor(self):
        for kind, payload in self.payloads.items():
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                Artifact(kind, payload, "0"*64, self.contract, self.profile)
            module = Artifact(kind, payload, digest(payload), self.contract, self.profile)
            for x in (torch.zeros(1, 59), torch.zeros(1, 590).double(), torch.full((1, 590), torch.nan)):
                with self.assertRaises(ValueError):
                    module(x)

    def test_replay_and_tamper_both_kinds(self):
        for kind, payload in self.payloads.items():
            path = self.root / kind
            path.write_bytes(payload)
            module = Artifact(kind, payload, digest(payload), self.contract, self.profile)
            result, data = fixture.MotionTelemetryTests.cpu_rollout(self.checkpoint, module)
            result["inputs"]["artifact"] = dict(kind=kind, **fixture.reference(path))
            validate_motion_telemetry(result, data, self.case)
            for name in ("action_error", "native_action", "policy_action", "max_abs_action_error_all_envs",
                         "binding", "limit", "peak", "source", "sample"):
                r, t, case = copy.deepcopy((result, data, self.case))
                if name == "binding":
                    t["deployment"]["artifact_sha256"] = "0"*64
                elif name == "limit":
                    r["deployment"]["limit"] = 1.
                elif name == "peak":
                    r["metrics"]["max_abs_action_error"] = 2.
                elif name == "source":
                    r["inputs"]["artifact"]["sha256"] = "1"*64
                elif name == "sample":
                    case["scenario_overrides"]["evaluation.motion_action_mode"] = "sample"
                    t["motion_diagnostics"]["action_sampling"]["mode"] = "sample"
                elif name == "max_abs_action_error_all_envs":
                    t["samples"][0][name] = 1.
                else:
                    t["samples"][1][name][0] += .01
                with self.subTest(kind=kind, name=name), self.assertRaises(EvaluationEvidenceError):
                    validate_motion_telemetry(r, t, case)
