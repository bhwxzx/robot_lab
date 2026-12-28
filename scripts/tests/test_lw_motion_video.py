# SPDX-License-Identifier: Apache-2.0
"""Check motion frame indices and camera binding across an automatic reset."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts.tests.test_lw_evaluation_video import camera_fixture
from scripts.tests import test_lw_motion_evaluation_telemetry as fixture
from scripts.tests.test_lw_motion_evaluation_cfg import make_models, resolve
from evaluation import motion, video
from policy_evaluation_evidence import EvaluationEvidenceError, validate_lw_video, validate_motion_telemetry


class MotionVideoTests(unittest.TestCase):
    def test_pre_reset_camera_and_readback(self):
        import torch

        with TemporaryDirectory() as directory:
            path = Path(directory) / "video.mp4"
            model = Path(directory) / "model_0.pt"
            torch.save(make_models(resolve("leg", "ovphysx")[2]), model)
            checkpoint = fixture.reference(model)
            case = fixture.MotionTelemetryTests.short_scenario()
            raw = camera_fixture()
            term = SimpleNamespace(video=None)
            raw.recorder_manager.get_term = Mock(return_value=term)
            offset = video.parse_offset(None)

            def transitions(*args):
                result, telemetry = fixture.MotionTelemetryTests.cpu_rollout(checkpoint, video=True)
                for row in telemetry["samples"]:
                    term.video.capture(row["step"] + 1, row["root_position_w"])
                return result, telemetry

            with patch.object(motion, "rollout", transitions):
                result, telemetry = motion.record_rollout(SimpleNamespace(unwrapped=raw), None, None,
                                                          case, checkpoint["sha256"], path, offset)
            raw.recorder_manager.get_term.assert_called_once_with("tracking")
            self.assertIsNone(term.video)
            self.assertEqual([c.args[1] for c in raw.sim.set_camera_view.call_args_list],
                             [row["root_position_w"] for row in telemetry["samples"]])
            result["inputs"]["resource_mode"].update(follow_robot_camera=True, camera_offset_m=offset, device="cuda:0")
            result.update(video_path=str(path), outputs=dict(video=fixture.reference(path)))
            validate_lw_video(result, telemetry, case)
            validate_motion_telemetry(result, telemetry, case)
            telemetry["samples"][2]["video_frame"] = 0
            with self.assertRaisesRegex(EvaluationEvidenceError, "video frame"):
                validate_motion_telemetry(result, telemetry, case)
            result["video"]["frames"] = 4
            with self.assertRaises(EvaluationEvidenceError):
                validate_lw_video(result, telemetry, case)
