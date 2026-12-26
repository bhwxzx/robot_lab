# SPDX-License-Identifier: BSD-3-Clause
"""CPU checks for the streaming encoder, transition camera and fail-closed behavior."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts.reinforcement_learning.rsl_rl.evaluation import video


def camera_fixture():
    viewer = Mock()
    viewer.cfg = SimpleNamespace(headless=True, backend=SimpleNamespace(visualizer_type="newton"))
    viewer.render_rgb_array.side_effect = [np.full((384, 640, 3), value, np.uint8) for value in (60, 120, 180)]
    term = SimpleNamespace(video=None)
    return SimpleNamespace(sim=SimpleNamespace(visualizers=[viewer], set_camera_view=Mock()), num_envs=1, step_dt=.02,
                           recorder_manager=SimpleNamespace(get_term=lambda key: term))


class VideoTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "video.mp4"
        self.raw = camera_fixture()
        self.offset = video.parse_offset(None)

    def test_camera_offset(self):
        self.assertEqual(video.parse_offset("[1,2,3]"), [1., 2., 3.])
        for value in ([], [1, 2], [1, 2, 3, 4], [0, 0, 1], [1, True, 2], [1, None, 3],
                      [1, float("nan"), 1], [float("inf"), 1, 1], {}, "123"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                video.parse_offset(json.dumps(value))

    def test_follow_and_decode_then_reject_overwrite_and_truncation(self):
        term = self.raw.recorder_manager.get_term("transition")
        with video.FollowVideo(self.raw, self.path, self.offset, 3) as writer:
            for index, x in enumerate([0., 5., -3.], 1):
                term.video.capture(index, [x, 0., 1.])
                self.raw.sim.set_camera_view.assert_called_with([x + 2, -2., 2.2], [x, 0., 1.])
        self.assertIsNone(term.video)
        self.assertEqual(writer.metadata["frames"], 3)
        with self.assertRaises(FileExistsError), video.FollowVideo(self.raw, self.path, self.offset, 3):
            self.fail()
        with self.assertRaises(ValueError):
            video.inspect_video(self.path, self.offset, 50, 4)
        damaged = self.path.with_name("partial.mp4")
        damaged.write_bytes(self.path.read_bytes()[:64])
        with self.assertRaises((OSError, RuntimeError, ValueError)):
            video.inspect_video(damaged, self.offset, 50, 3)

    def test_failed_encoder_and_dropped_frame_detach_callback(self):
        term = self.raw.recorder_manager.get_term("transition")
        for code, step in ((1, 1), (0, 2)):
            proc = Mock()
            proc.wait.return_value = code
            proc.stdin.write.side_effect = len
            with (patch("imageio_ffmpeg.get_ffmpeg_exe", return_value=video.sys.executable),
                  patch.object(video.subprocess, "Popen", return_value=proc), self.assertRaises(ValueError),
                  video.FollowVideo(self.raw, self.path, self.offset, 1) as writer):
                writer.capture(step, [1., 2., 3.])
            self.assertIsNone(term.video)
            proc.stdin.close.assert_called_once()
            proc.wait.assert_called_once()

    def test_blank_and_frozen_frames(self):
        viewer = self.raw.sim.visualizers[0]
        for value in (0, 30):
            viewer.render_rgb_array.side_effect = None
            viewer.render_rgb_array.return_value = np.full((384, 640, 3), value, np.uint8)
            with (self.assertRaises(ValueError),
                  video.FollowVideo(self.raw, self.path.with_name(f"{value}.mp4"), self.offset, 2) as writer):
                for step in [1, 2]:
                    writer.capture(step, [0., 1., 2.])
