# SPDX-License-Identifier: Apache-2.0
"""Exercise the actuator CSV input on CPU without training or opening saved weights."""

import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch

from scripts.tools.actuator_net import actuator_net_train as actuator


# Reversed motor order, a quoted metadata field and a UTF-8 byte order mark.
HEADER = ("\ufefftau_est_1,tau_est_0,note,joint_vel_1,joint_vel_0,joint_pos_1,joint_pos_0,"
          "joint_pos_target_1,joint_pos_target_0,tau_cal_1,tau_cal_0\n")
ROWS = (
    '20,10,"a,b",40,30,4,3,8,4,60,50\n'
    '21,11,"a,b",41,31,4,3,9,5,61,51\n'
    '22,12,"a,b",42,32,4,3,10,6,62,52\n'
    '23,13,"a,b",43,33,4,3,11,7,63,53\n'
)


class ActuatorInputTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.path = self.folder / "motor log.csv"
        self.config = actuator.Config()
        self.config.train_indices = [0, 1]

    def test_help(self):
        result = subprocess.run([sys.executable, "-B", actuator.__file__, "--help"], check=True,
                                text=True, capture_output=True, timeout=30)
        self.assertIn("--mode {train,play}", result.stdout)

    def test_motor_order_and_history(self):
        self.path.write_text(HEADER + ROWS, encoding="utf-8")
        data, count = actuator.load_data(self.path)
        self.assertEqual(count, 2)
        np.testing.assert_array_equal(data["tau_cal_"], [[50, 60], [51, 61], [52, 62], [53, 63]])
        xs, ys, indices = actuator.process_data(data, count, 2, self.config)
        self.assertEqual(indices, [0, 1])
        torch.testing.assert_close(xs, torch.tensor([
            [3., 2., 1., 32., 31., 30.], [4., 3., 2., 33., 32., 31.],
            [6., 5., 4., 42., 41., 40.], [7., 6., 5., 43., 42., 41.],
        ]))
        torch.testing.assert_close(ys, torch.tensor([[12.], [13.], [22.], [23.]]))

    def test_folder_keeps_history_within_each_recording(self):
        files = [self.folder / name for name in ("empty.csv", "short.csv", "first.csv", "second.csv")]
        for path, rows in zip(files, ("", ROWS.splitlines()[0], ROWS, ROWS.replace("12,", "112,")), strict=True):
            path.write_text(HEADER + rows, encoding="utf-8")
        with patch.object(actuator.glob, "glob", return_value=files), contextlib.redirect_stdout(io.StringIO()):
            xs, ys = actuator.load_and_process_folder(self.folder, 2, self.config)
        self.assertEqual(xs.shape, (8, 6))
        torch.testing.assert_close(xs[:4], xs[4:])
        torch.testing.assert_close(ys[:, 0], torch.tensor([12., 13., 22., 23., 112., 13., 22., 23.]))

    def test_no_usable_samples(self):
        with patch.object(torch.jit, "load") as load, contextlib.redirect_stdout(io.StringIO()):
            for contents in ("", HEADER, HEADER + ROWS.splitlines()[0]):
                self.path.write_text(contents, encoding="utf-8")
                for path in (self.path, self.folder):
                    with self.subTest(path=path, contents=contents), self.assertRaisesRegex(ValueError, "no CSV"):
                        actuator.train_actuator_network_and_plot_predictions(path, "unused.pt", True, self.config)
            load.assert_not_called()

    def test_play_skips_short_recording_before_plotting(self):
        short = self.folder / "short.csv"
        short.write_text(HEADER + ROWS.splitlines()[0], encoding="utf-8")
        self.path.write_text(HEADER + ROWS, encoding="utf-8")
        axes = [Mock(), Mock()]
        with (
            patch.object(actuator.glob, "glob", return_value=[short, self.path]),
            patch.object(torch.jit, "load") as load,
            patch.object(actuator, "train_actuator_network", side_effect=AssertionError("unexpected training")),
            patch.object(actuator, "plt") as plot,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            predict = load.return_value.eval.return_value.to.return_value
            predict.return_value = torch.zeros(4, 1)
            plot.subplots.return_value = None, Mock(flatten=Mock(return_value=axes))
            actuator.train_actuator_network_and_plot_predictions(self.folder, "fixture.pt", True, self.config)
        self.assertEqual(predict.call_args.args[0].shape, (4, 6))
        for axis, expected in zip(axes, ([12., 13.], [22., 23.]), strict=True):
            real, = [item for item in axis.plot.call_args_list if item.kwargs["label"] == "Real"]
            np.testing.assert_array_equal(real.args[1], expected)

    def test_invalid_data(self):
        for contents, message in (
            (HEADER.replace("joint_vel_1", "extra") + ROWS, "joint_vel_1"),
            (HEADER.replace("tau_est_1", "tau_est_2") + ROWS, "tau_est_1"),
            (HEADER.replace("note", "tau_cal_0") + ROWS, "tau_cal_0"),
            (HEADER + "1,2\n", "fields"),
            (HEADER + ROWS.replace("30,", "bad,"), "bad"),
            (HEADER + ROWS.replace("30,", "nan,"), "non-finite"),
        ):
            self.path.write_text(contents, encoding="utf-8")
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                actuator.load_data(self.path)


if __name__ == "__main__":
    unittest.main()
