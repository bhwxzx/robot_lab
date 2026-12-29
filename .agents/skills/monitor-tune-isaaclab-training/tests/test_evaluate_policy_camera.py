#!/usr/bin/env python3
"""Exercise the native follow camera and both pre-reset recorder callbacks on CPU."""

from contextlib import contextmanager
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts/reinforcement_learning/rsl_rl"))
from evaluation import motion_telemetry, telemetry, video  # noqa: E402


class NativeCameraTests(unittest.TestCase):
    @contextmanager
    def camera(self, duration):
        self.events = []
        self.frame = np.ones((video.SIZE[1], video.SIZE[0], 3), dtype=np.uint8)

        def render():
            self.events.append("render")
            return self.frame

        def write(data):
            self.events.append("write")
            return len(data)

        viewer = SimpleNamespace(
            cfg=SimpleNamespace(headless=True, backend=SimpleNamespace(visualizer_type="newton")),
            render_rgb_array=render,
        )
        # No simulation step or reset is available to the camera.
        sim = SimpleNamespace(visualizers=[viewer], set_camera_view=lambda eye, target: self.events.append((eye, target)))
        term = SimpleNamespace(video=None)
        raw = SimpleNamespace(num_envs=1, sim=sim, step_dt=0.02,
                              recorder_manager=SimpleNamespace(get_term=lambda name: term))
        with (TemporaryDirectory() as tmp, patch.object(video, "encoder_binary", return_value="encoder"),
              patch.object(video.subprocess, "Popen") as start, patch.object(video, "inspect_video")):
            start.return_value.stdin.write.side_effect = write
            start.return_value.wait.return_value = 0
            with video.FollowVideo(raw, Path(tmp) / "video.mp4", [1., -1., 2.], duration) as writer:
                self.assertIs(term.video, writer)
                yield writer
            self.assertIsNone(term.video)

    def test_view_precedes_each_frame_without_warmup(self):
        with self.camera(2) as writer:
            self.assertEqual(self.events, [])
            writer.capture(1, [1., 2., 3.])
            writer.capture(2, [-1., 0., 1.])
        self.assertEqual(self.events, [
            ([2., 1., 5.], [1., 2., 3.]), "render", "write",
            ([0., -1., 3.], [-1., 0., 1.]), "render", "write",
        ])

    def test_rejects_bad_input_before_publishing_a_frame(self):
        with self.camera(1) as writer:
            target = [1., 2., 3.]
            for step, position in ((2, target), (1, [0., float("nan"), 0.])):
                with self.assertRaises(ValueError):
                    writer.capture(step, position)
            self.assertEqual(self.events, [])
            image = self.frame
            for frame in (None, image[..., :2], image.astype(float), np.zeros_like(image)):
                self.frame = frame
                with self.assertRaisesRegex(ValueError, "RGB frame"):
                    writer.capture(1, target)
                self.assertEqual(writer.count, 0)
            self.assertNotIn("write", self.events)
            self.frame = image
            writer.capture(1, target)

    def test_velocity_tracks_env_zero_at_termination(self):
        robot = Mock()
        root = torch.tensor([[1., 2., 3.], [10., 20., 30.]])
        robot.data.root_link_pos_w.torch = root
        raw = SimpleNamespace(
            scene={"robot": robot}, common_step_counter=7, action_manager=Mock(),
            termination_manager=SimpleNamespace(active_terms=[]), episode_length_buf=torch.tensor([7, 3]),
            reset_terminated=torch.tensor([True, False]), reset_time_outs=torch.tensor([False, False]),
        )
        # Bypass USD sole setup. The real recorder must snapshot the final pose before reset.
        term = telemetry.Transition.__new__(telemetry.Transition)
        term._env, term.ground, term.video = raw, Mock(), Mock()
        term.record_post_step()
        root.zero_()
        term.video.capture.assert_called_once_with(7, [1., 2., 3.])
        self.assertEqual(term.state["root_position_w"][0].tolist(), [1., 2., 3.])

    def test_tracking_records_one_terminal_frame_before_reset(self):
        position = torch.tensor([[1., 2., 3.]])
        quaternion = torch.tensor([[1., 0., 0., 0.]])
        joints = torch.zeros(1, 10)
        raw = SimpleNamespace(
            step_dt=0.02, action_manager=SimpleNamespace(action=joints),
            reward_buf=torch.zeros(1), reset_buf=torch.tensor([True]),
            termination_manager=SimpleNamespace(active_terms=[], time_outs=torch.tensor([False])),
        )
        term = motion_telemetry.TrackingRecorder(None, raw)
        term.motion = SimpleNamespace(
            time_steps=torch.tensor([4]), command=joints, joint_pos=joints, joint_vel=joints,
            robot_joint_pos=joints, robot_joint_vel=joints, robot_anchor_pos_w=position, anchor_pos_w=position,
            robot_anchor_quat_w=quaternion, anchor_quat_w=quaternion,
            body_pos_w=position[:, None], body_quat_w=quaternion[:, None],
            robot_body_pos_w=position[:, None], robot_body_quat_w=quaternion[:, None],
        )
        term.robot = Mock()
        term.robot.data.root_link_pos_w.torch = position
        term.video, term.physical, term.window = Mock(), Mock(return_value={}), None
        with patch.object(motion_telemetry, "delay_steps", return_value=[0] * 10):
            term.begin(step=3, episode=0, start_frame=1)
            term.record_post_step()
            position.zero_()
            term.record_post_step()  # No new transition has begun.
        term.video.capture.assert_called_once_with(4, [1., 2., 3.])
        self.assertEqual((term.row["video_frame"], term.row["done"]), (3, True))


if __name__ == "__main__":
    unittest.main()
