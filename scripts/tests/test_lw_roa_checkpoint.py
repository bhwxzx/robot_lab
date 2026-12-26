# SPDX-License-Identifier: BSD-3-Clause
"""Round-trip fresh ROA runner state in memory, without an optimizer update."""

import io
import unittest
from unittest.mock import patch

import torch

if __package__:
    from .test_lw_roa_model import build_runner
else:
    from test_lw_roa_model import build_runner


def checkpoint(runner, completed):
    runner.current_learning_iteration = completed
    runner.alg.counter = completed + 1
    buffer = io.BytesIO()
    with patch.object(runner.logger, "save_model"):
        runner.save(buffer, infos={"synthetic": True})
    buffer.seek(0)
    return buffer


class RoaCheckpointTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    @torch.no_grad()
    def test_next_controller_and_both_optimizers(self):
        original, obs = build_runner()
        expected = original.get_inference_policy()(obs)
        original.alg.optimizer.param_groups[0]["lr"] = 0.0007
        original.alg.history_optimizer.param_groups[0]["lr"] = 0.0008
        for completed in (0, 18, 19, 20, 39):
            with self.subTest(completed=completed):
                runner, _ = build_runner()
                infos = runner.load(checkpoint(original, completed), map_location="cpu")
                self.assertTrue(infos["synthetic"])
                self.assertEqual(runner.current_learning_iteration, completed + 1)
                self.assertEqual(runner.alg.counter, completed + 1)
                self.assertEqual(runner.alg.student_rollout, completed in (19, 39))
                self.assertEqual(runner.alg.learning_rate, 0.0007)
                self.assertEqual(runner.alg.history_optimizer.param_groups[0]["lr"], 0.0008)
                self.assertFalse(runner.alg.optimizer.state or runner.alg.history_optimizer.state)
                torch.testing.assert_close(runner.get_inference_policy()(obs), expected, rtol=0, atol=0)

    def test_schedule_override_and_actor_only(self):
        source, _ = build_runner()
        source.alg.priv_reg_coef_schedule = [0, 0.2, 2000, 3000]
        source.alg.estimated_velocity_schedule = [0.5, 1, 2000, 3000]
        source.alg.history_optimizer.param_groups[0]["lr"] = 0.0002
        runner, _ = build_runner()
        resume = {**runner.alg.get_default_load_cfg(), "optimizer": False}
        runner.load(checkpoint(source, 3500), load_cfg=resume)
        self.assertEqual(runner.alg.priv_reg_coef_schedule, source.alg.priv_reg_coef_schedule)
        self.assertEqual(runner.alg.estimated_velocity_schedule, source.alg.estimated_velocity_schedule)
        self.assertEqual(runner.alg.history_optimizer.param_groups[0]["lr"], 0.001)
        runner, _ = build_runner(overrides=[
            "agent.algorithm.priv_reg_coef_schedule_resume=[0.0,0.5,1000,2000]",
            "agent.algorithm.estimated_velocity_schedule_resume=[0.0,0.8,1000,2000]",
        ])
        runner.load(checkpoint(source, 3500))
        self.assertEqual(runner.alg.counter, 3501)
        self.assertEqual(runner.alg.priv_reg_coef, 0.5)
        self.assertEqual(runner.alg.estimated_probability, 0.8)
        runner.load(checkpoint(source, 19), load_cfg={"actor": True})
        self.assertEqual(runner.alg.counter, 3501)
        self.assertEqual(runner.current_learning_iteration, 3501)

    def test_reject_ambiguous_state(self):
        runner, _ = build_runner()
        disabled, _ = build_runner(enabled=False)
        with self.assertRaisesRegex(ValueError, "architecture"):
            disabled.load(checkpoint(runner, 19), load_cfg={"actor": True})
        with self.assertRaisesRegex(ValueError, "Legacy"):
            runner.alg.load({"model_state_dict": {}})
        state = runner.alg.save()
        with self.assertRaisesRegex(ValueError, "iteration"):
            runner.alg.load({**state, "next_iteration": 5})
        with self.assertRaisesRegex(ValueError, "frequency"):
            runner.alg.load({**state, "dagger_update_freq": 7})
        with self.assertRaisesRegex(ValueError, "optimizer"):
            runner.alg.load({k: v for k, v in state.items() if k != "hist_encoder_optimizer_state_dict"})


if __name__ == "__main__":
    unittest.main()
