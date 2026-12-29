# SPDX-License-Identifier: BSD-3-Clause
"""Verify the physical-unit velocity metrics and one count per non-augmented observation."""

import math
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch

from robot_lab.rl.velocity_diagnostics import (
    CriticDiagnosticTerm,
    GroupedVelocityDiagnostics,
    VelocityDiagnosticConfig,
    critic_diagnostic_layout,
)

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

    def test_command_and_motion_boundaries_are_independent(self):
        cfg = self.config
        command = torch.zeros(4, 3, dtype=torch.float64)
        command[0] = cfg.zero_command_epsilon
        command[1, 0] = cfg.low_command_xy
        command[2, 2] = -cfg.low_command_yaw
        command[3, :2] = cfg.low_command_xy  # Vector norm exceeds the threshold.
        actual = torch.zeros_like(command)
        actual[0, 0] = 2 * cfg.near_stationary_xy
        actual[1, 0] = cfg.near_stationary_xy
        actual[1, 2] = 4.0
        yaw = torch.tensor([0, cfg.near_stationary_yaw, 2 * cfg.near_stationary_yaw, 0], dtype=torch.float64)
        acc = GroupedVelocityDiagnostics(cfg)
        acc.add(command, actual, actual, yaw)
        report = acc.report()
        for group, count in (("command_zero", 1), ("command_low", 2), ("command_other", 1),
                             ("state_near_stationary", 2), ("state_moving", 2)):
            self.assertEqual(report[f"{group}/sample_count"], count)
            self.assertEqual(report[f"{group}/fraction_valid"], count / 4)
        self.assertEqual(report["command_zero/near_stationary_fraction"], 0)

    def test_empty_and_invalid_samples_have_no_error_metrics(self):
        acc = GroupedVelocityDiagnostics(self.config)
        batch = torch.empty(0, 3)
        acc.add(batch, batch, batch, torch.empty(0))
        empty = acc.report()
        self.assertEqual(empty["sample_count"], 0)
        self.assertNotIn("valid_fraction", empty)
        command, actual, predicted = torch.zeros(3, 5, 3).unbind()
        command[0, 0] = math.nan
        actual[1, 1] = math.inf
        predicted[2, 2] = -math.inf
        # The first row is both clipped and nonfinite. Count it once.
        acc.add(command, actual, predicted, torch.tensor([0., 0., 0., math.nan, 0.]),
                clipped=torch.tensor([True, False, False, False, True]))
        invalid = acc.report()
        self.assertEqual(invalid["invalid_sample_count"], 5)
        self.assertEqual(invalid["clipped_sample_count"], 2)
        self.assertEqual(invalid["valid_sample_count"], 0)
        self.assertEqual(invalid["valid_fraction"], 0)
        for report in (empty, invalid):
            self.assertFalse(any("rmse" in k or "bias" in k or "fraction_valid" in k for k in report))
            self.assertTrue(all(math.isfinite(v) for v in report.values()))

    def test_chunking_and_unequal_rank_sizes_match_one_pass(self):
        actual = torch.randn(11, 3, dtype=torch.float64)
        command = torch.zeros_like(actual)
        command[2:, 0] = 1.0
        error = torch.arange(11)[:, None] * torch.tensor([1., -2., 3.])
        inputs = (command, actual, actual + error, torch.zeros(11))

        def accumulate(*chunks):
            acc = GroupedVelocityDiagnostics(self.config)
            for chunk in chunks:
                acc.add(*(x[chunk] for x in inputs))
            return acc

        full = accumulate(slice(None)).report()
        self.assertAlmostEqual(full["all/bias_vy_m_s"], -10.0)
        self.assertAlmostEqual(full["all/rmse_vz_m_s"], 3 * math.sqrt(35))
        chunked = accumulate(*(slice(i, i + 3) for i in range(0, 11, 3)))
        local, remote = accumulate(slice(2)), accumulate(slice(2, None))
        before = local.report()

        def reduce(packed, op):
            self.assertEqual(op, torch.distributed.ReduceOp.SUM)
            packed.add_(torch.cat((remote.counts, remote.stats.flatten())))

        with patch("torch.distributed.all_reduce", side_effect=reduce) as collective:
            reduced = local.report(distributed=True)
            collective.assert_called_once()
        for report in (chunked.report(), reduced):
            self.assertEqual(report.keys(), full.keys())
            for key, value in full.items():
                self.assertAlmostEqual(report[key], value, places=12, msg=key)
        self.assertEqual(local.report(), before)

    def test_reject_invalid_config_and_samples(self):
        for changes in ({"chunk_size": 0}, {"chunk_size": True}, {"near_stationary_xy": math.inf},
                        {"zero_command_epsilon": self.config.low_command_xy}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(self.config, **changes)
        acc = GroupedVelocityDiagnostics(self.config)
        x = torch.zeros(2, 3)
        with self.assertRaises(ValueError):
            acc.add(x, x[:, :2], x, torch.zeros(2))
        with self.assertRaises(ValueError):
            acc.add(x, x, x, torch.zeros(2), clipped=torch.zeros(2))

    def test_critic_layout_uses_resolved_scales_and_offsets(self):
        for mode, offset in (("leg", 41), ("wheel", 39)):
            with self.subTest(mode=mode):
                cfg, agent = resolve(mode)
                group = cfg.observations.critic
                names = [name for name, term in vars(group).items() if getattr(term, "func", None)]
                widths = dict(joint_pos=10, joint_vel=10, actions=10, gait_phase=2,
                              base_mass=1, feet_material=6, actuator_gains=20)
                manager = SimpleNamespace(
                    active_terms={"critic": names},
                    cfg={"critic": group},
                    group_obs_term_dim={"critic": [(widths.get(n, 3),) for n in names]},
                )
                env = SimpleNamespace(unwrapped=SimpleNamespace(observation_manager=manager))
                layout = critic_diagnostic_layout(env, agent.actor)
                self.assertEqual(layout["base_lin_vel"].offset, offset)
                self.assertEqual(layout["base_lin_vel"].scale.item(), 2.0)
                self.assertEqual(layout["base_ang_vel"].scale.item(), 0.25)
                group.base_lin_vel.scale = (0.1, 2.0, 3.0)
                group.base_lin_vel.clip = (-0.7, 0.7)
                group.velocity_commands.scale = None
                layout = critic_diagnostic_layout(env, agent.actor)
                self.assertEqual(layout["velocity_commands"].scale.item(), 1.0)
                critic = torch.zeros(3, offset + 3)
                values = torch.tensor([[.7, 0., 0.], [0., -.7, 0.], [.1, .2, .3]])
                critic[:, offset:] = values * torch.tensor(group.base_lin_vel.scale)
                actual, clipped = layout["base_lin_vel"].decode(critic)
                self.assertEqual(clipped.tolist(), [True, True, False])
                torch.testing.assert_close(actual, values.double())
                with self.assertRaises(ValueError):
                    critic_diagnostic_layout(env, SimpleNamespace(vel_offset=offset + 1))
                group.enable_corruption = True
                with self.assertRaises(ValueError):
                    critic_diagnostic_layout(env, agent.actor)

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
