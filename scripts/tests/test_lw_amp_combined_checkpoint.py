# SPDX-License-Identifier: BSD-3-Clause
"""In-memory composite resumes, model compatibility and student-only inference exports."""

import unittest

import torch

from scripts.tests.test_lw_amp_checkpoint import check_policy_exports, checkpoint
from scripts.tests.test_lw_amp_combined_cfg import combined


class CombinedCheckpointTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_full_resume_including_policy_specific_state(self):
        for kind, velocity in (("Dwaq", True), ("Roa", True), ("Roa", False)):
            with self.subTest(kind=kind, velocity=velocity):
                source, obs = combined(kind, rough=True, velocity=velocity)
                src = source.alg
                src.train_mode()
                if kind == "Roa":
                    src.counter = 20
                    src.priv_reg_coef_schedule = [0, .17, 2, 4]
                special = "history_optimizer" if kind == "Roa" else "vae_optimizer"
                getattr(src, special).param_groups[0]["lr"] = .00035
                src.disc_optimizer.param_groups[0]["lr"] = .00008
                src.optimizer.param_groups[0]["lr"] = .00075
                src.discriminator.normalizer.update(torch.randn(8, 220), src.expert.sample(8))
                target, _ = combined(kind, rough=True, velocity=velocity)
                dst = target.alg
                dst.train_mode()
                for _ in range(10):
                    dst.replay.advance(obs["amp"], torch.zeros(4), None)
                self.assertEqual(dst.replay.size, 4)
                self.assertEqual(target.load(checkpoint(source), map_location="cpu"), {"synthetic": True})
                self.assertEqual(dst.replay.size, 0)
                self.assertFalse(dst.replay.lengths.any())
                self.assertEqual(dst.learning_rate, .00075)
                self.assertEqual(getattr(dst, special).param_groups[0]["lr"], .00035)
                self.assertEqual(dst.disc_optimizer.param_groups[0]["lr"], .00008)
                for name in ("actor", "critic", "discriminator"):
                    torch.testing.assert_close(getattr(src, name).state_dict(), getattr(dst, name).state_dict())
                if kind == "Roa":
                    self.assertEqual(target.current_learning_iteration, 20)
                    self.assertTrue(dst.student_rollout)
                    self.assertEqual(dst.priv_reg_coef_schedule, src.priv_reg_coef_schedule)
                    self.assertEqual(dst.estimated_velocity_schedule, src.estimated_velocity_schedule)
                else:
                    self.assertEqual(target.current_learning_iteration, 17)

    def test_invalid_modes_are_rejected_before_loading_weights(self):
        source, _ = combined("Roa")
        source.alg.train_mode()
        state = source.alg.save()
        for kind, rough, velocity in (("Roa", True, True), ("Roa", False, False), ("Dwaq", False, True)):
            target, _ = combined(kind, rough, velocity=velocity)
            snapshot = [p.detach().clone() for p in target.alg.actor.parameters()]
            with self.assertRaisesRegex(ValueError, "layout"):
                target.alg.load(state)
            for before, after in zip(snapshot, target.alg.actor.parameters(), strict=True):
                torch.testing.assert_close(before, after, rtol=0, atol=0)
        for key in ("hist_encoder_optimizer_state_dict", "amp_optimizer_state_dict", "amp_discriminator_state_dict"):
            target, _ = combined("Roa")
            with self.assertRaises(ValueError):
                target.alg.load({k: v for k, v in state.items() if k != key})
        target, _ = combined("Roa")
        with self.assertRaisesRegex(ValueError, "motion release"):
            target.alg.load({**state, "amp_data": {}})

    def test_actor_only_jit_and_onnx(self):
        for kind, velocity in (("Dwaq", True), ("Roa", True), ("Roa", False)):
            for rough in (False, True):
                with self.subTest(kind=kind, velocity=velocity, rough=rough):
                    source, obs = combined(kind, rough, velocity=velocity)
                    target, _ = combined(kind, rough, velocity=velocity, inference=True)
                    check_policy_exports(self, source, target, obs)
