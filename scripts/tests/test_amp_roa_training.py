# SPDX-License-Identifier: BSD-3-Clause
"""Check native AMP-ROA controller scheduling and likelihoods without policy updates."""

import unittest
from unittest.mock import patch

import torch

from robot_lab.rl.storage.roa_storage import ESTIMATED, VELOCITY
from scripts.tests.test_lw_amp_combined_cfg import combined


class AmpRoaTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    @torch.no_grad()
    def test_curriculum_cached_inputs_and_exact_log_probability_replay(self):
        runner, obs = combined("Roa")
        alg = runner.alg
        alg.train_mode()
        for iteration, probability in ((1, 0.), (3501, 1501 / 3000), (5001, 1.)):
            alg.counter = iteration
            self.assertFalse(alg.student_rollout)
            self.assertAlmostEqual(alg.estimated_probability, probability)
            actions = alg.act(obs)
            old = alg.transition.actions_log_prob.clone()
            saved = alg.transition.observations
            self.assertNotIn(VELOCITY, obs)
            _, predicted = alg.actor.history_encoder(obs["policy"])
            actual = alg.actor.true_velocity(obs)
            torch.testing.assert_close(saved[VELOCITY], torch.where(saved[ESTIMATED], predicted, actual))
            if probability in (0., 1.):
                self.assertTrue((saved[ESTIMATED] == bool(probability)).all())
            obs["critic"].zero_()
            obs["policy"].normal_()
            with patch.object(alg.actor.history_encoder, "forward", side_effect=AssertionError("stale velocity")):
                mean, _ = alg.actor.teacher_output(saved, saved[VELOCITY])
                alg.actor.distribution.update(mean)
                torch.testing.assert_close(alg.actor.get_output_log_prob(actions), old)
            alg.process_env_step(obs, torch.ones(4), torch.zeros(4, dtype=torch.bool), {})

    @torch.no_grad()
    def test_disabled_estimator_and_minibatch_losses(self):
        runner, obs = combined("Roa", velocity=False)
        alg = runner.alg
        alg.train_mode()
        for counter in (0, 1):
            alg.counter = counter
            for _ in range(24):
                alg.act(obs)
                self.assertNotIn(VELOCITY, alg.transition.observations)
                alg.process_env_step(obs, torch.ones(4), torch.zeros(4, dtype=torch.bool), {})
            alg.compute_returns(obs)
            batch = next(alg.storage.mini_batch_generator(4, 1))
            if alg.student_rollout:
                losses = alg.student_losses(batch.observations)
                self.assertEqual(set(losses), {"hist_latent"})
                self.assertEqual(alg.replay.size, 0)
            else:
                losses, kl = alg.teacher_losses(batch)
                self.assertLess(kl.abs().max(), 2e-5)
                self.assertGreater(alg.replay.size, 0)
            self.assertTrue(all(t.isfinite().all() for t in losses.values()))
            alg.storage.clear()
        self.assertFalse(alg.history_optimizer.state or alg.optimizer.state or alg.disc_optimizer.state)

    def test_optimizers_and_schedules(self):
        runner, _ = combined("Roa")
        alg = runner.alg
        alg.train_mode()
        groups = [{id(p) for group in opt.param_groups for p in group["params"]}
                  for opt in (alg.optimizer, alg.history_optimizer, alg.disc_optimizer)]
        self.assertEqual(len(set.union(*groups)), sum(map(len, groups)))
        self.assertEqual(groups[1], {id(p) for p in alg.actor.history_encoder.parameters()})
        self.assertEqual(groups[2], {id(p) for p in alg.discriminator.parameters()})
        self.assertEqual(alg.dagger_update_freq, 20)
        for counter, expected in ((0, 0.), (2000, 0.), (3500, .05), (5000, .1)):
            alg.counter = counter
            self.assertAlmostEqual(alg.priv_reg_coef, expected)
