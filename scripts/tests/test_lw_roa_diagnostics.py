# SPDX-License-Identifier: BSD-3-Clause
"""Verify the physical-unit velocity metrics and one count per non-augmented observation."""

import unittest

import torch

from robot_lab.rl.velocity_diagnostics import CriticDiagnosticTerm, GroupedVelocityDiagnostics, VelocityDiagnosticConfig

if __package__:
    from .test_lw_roa_cfg import resolve
    from .test_lw_roa_storage import rollout
else:
    from test_lw_roa_cfg import resolve
    from test_lw_roa_storage import rollout


class VelocityDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.config = VelocityDiagnosticConfig(**resolve()[1].velocity_diagnostics)

    def test_grouped_bias_and_rmse(self):
        acc = GroupedVelocityDiagnostics(self.config)
        cmd = torch.zeros(5, 3)
        cmd[1, 0] = 0.05
        cmd[2, 2] = 0.3
        actual = torch.zeros_like(cmd)
        actual[1:3, 0] = 0.5
        pred = actual.clone()
        pred[:3, 0] += torch.tensor([0.5, -0.5, 1.5])
        pred[3, 0] = float("nan")
        acc.add(cmd, actual, pred, torch.zeros(5), clipped=torch.arange(5) == 4)
        report = acc.report()
        self.assertEqual(report["sample_count"], 5)
        self.assertEqual(report["invalid_sample_count"], 2)
        self.assertEqual(report["clipped_sample_count"], 1)
        for key in ("command_zero", "command_low", "command_other", "state_near_stationary"):
            self.assertEqual(report[f"{key}/sample_count"], 1)
        self.assertEqual(report["state_moving/sample_count"], 2)
        self.assertAlmostEqual(report["all/bias_vx_m_s"], 0.5)
        self.assertAlmostEqual(report["all/rmse_vx_m_s"], (2.75 / 3) ** 0.5)

    def test_physical_scale_and_clip_boundary(self):
        term = CriticDiagnosticTerm(1, torch.tensor([2.0]), (-100, 100))
        actual, clipped = term.decode(torch.tensor([[0, 4, 0, -8], [0, 0, 0, -200.0]]))
        torch.testing.assert_close(actual[0], torch.tensor([2, 0, -4], dtype=torch.float64))
        self.assertEqual(clipped.tolist(), [False, True])

    def test_count_before_replay(self):
        alg, _ = rollout()
        layout = {key: CriticDiagnosticTerm(offset, torch.tensor([scale]), None) for key, offset, scale in (
            ("base_ang_vel", 0, 0.25), ("velocity_commands", 6, 1.0), ("base_lin_vel", 41, 2.0)
        )}
        alg.diagnostics = self.config, layout
        stats = alg.rollout_stats()
        self.assertEqual(stats["VelocityDiagnostics/teacher/sample_count"], 96)
        self.assertEqual(stats["VelocityCurriculum/sample_count"], 96)
        self.assertNotIn("VelocityDiagnostics/student/sample_count", stats)
        self.assertEqual(sum(len(b.observations) for b in alg.storage.mini_batch_generator(4, 5)), 480)
        self.assertEqual(alg.rollout_stats(), stats)


if __name__ == "__main__":
    unittest.main()
