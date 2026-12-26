# SPDX-License-Identifier: BSD-3-Clause
"""Forward-only checks of ROA scheduling, objectives and gradient destinations."""

import unittest
from unittest.mock import patch

import torch

from robot_lab.rl.algorithms.roa_ppo import scheduled_value, validate_schedule
from robot_lab.rl.storage.roa_storage import ESTIMATED, VELOCITY

if __package__:
    from .test_lw_dwaq_algorithm import parameter_ids
    from .test_lw_roa_model import build_runner
    from .test_lw_roa_storage import rollout
else:
    from test_lw_dwaq_algorithm import parameter_ids
    from test_lw_roa_model import build_runner
    from test_lw_roa_storage import rollout


class RoaAlgorithmTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_curriculum(self):
        alg = build_runner()[0].alg
        for counter, probability in ((0, 0), (2000, 0), (2750, 0.25), (3500, 0.5), (4250, 0.75), (5000, 1)):
            alg.counter = counter
            self.assertEqual(scheduled_value(alg.estimated_velocity_schedule, counter), probability)
            self.assertAlmostEqual(alg.priv_reg_coef, probability * 0.1)
            self.assertEqual(alg.estimated_probability, 1 if counter % 20 == 0 else probability)
        wheel = build_runner("wheel")[0].alg
        for i in (0, 1, 19, 20, 21, 40, 5001):
            wheel.counter = alg.counter = i
            self.assertEqual(wheel.estimated_probability, 1)
            self.assertEqual(alg.student_rollout, i in (0, 20, 40))
        self.assertIsNone(validate_schedule(None, probability=True))
        for invalid in ([0, 2, 1, 3], [0, 1, 2, 0], [0, 1, 0.5, 4], [0, 1, 0], [0, float("nan"), 0, 1]):
            with self.assertRaises(ValueError):
                validate_schedule(invalid, probability=True)

    def test_parameter_isolation_and_losses(self):
        for enabled in (True, False):
            with self.subTest(enabled=enabled):
                alg, _ = rollout(terrain="Rough", enabled=enabled)
                batch = next(alg.storage.mini_batch_generator(4, 5))
                obs = batch.observations
                history = {id(p) for group in alg.history_optimizer.param_groups for p in group["params"]}
                rl = {id(p) for group in alg.optimizer.param_groups for p in group["params"]}
                self.assertTrue(rl.isdisjoint(history))
                self.assertEqual(rl | history, {id(p) for net in (alg.actor, alg.critic) for p in net.parameters()})
                self.assertEqual(history, {id(p) for p in alg.actor.history_encoder.parameters()})
                hist, pred = alg.actor.history_encoder(obs["policy"])
                teacher = alg.actor.priv_encoder(obs["privileged"])
                target_norm = (teacher - hist).norm(dim=-1).mean()
                student = alg.student_losses(obs)
                self.assertEqual(parameter_ids(sum(student.values())), history)
                torch.testing.assert_close(student["hist_latent"], target_norm)
                self.assertEqual("vel_loss" in student, enabled)
                if enabled:
                    torch.testing.assert_close(student["vel_loss"], (pred - obs["critic"][:, 41:44]).square().mean())
                losses, kl = alg.teacher_losses(batch)
                torch.testing.assert_close(losses["priv_reg"], target_norm)
                self.assertEqual(parameter_ids(sum(losses.values())), rl)
                torch.testing.assert_close(kl, torch.zeros_like(kl), rtol=0, atol=2e-6)
                self.assertTrue(all(p.grad is None for p in alg.history_parameters + alg.rl_parameters))
                if not enabled:
                    self.assertIsNone(alg.estimated_velocity_schedule)
                    self.assertFalse(any(k.startswith("Velocity") for k in alg.rollout_stats()))

    def test_replay_uses_saved_velocity(self):
        alg, _ = rollout(terrain="Rough")
        for batch in alg.storage.mini_batch_generator(4, 5):
            obs = batch.observations
            obs["policy"][:, :-alg.actor.frame_dim].zero_()
            obs["critic"][:, 41:44] = -9
            with patch.object(alg, "_teacher_velocity", side_effect=AssertionError("velocity reselected")):
                _, kl = alg.teacher_losses(batch)
            log_prob = alg.actor.get_output_log_prob(batch.actions)
            torch.testing.assert_close(log_prob, batch.old_actions_log_prob.squeeze(-1), rtol=0, atol=1e-5)
            torch.testing.assert_close(kl, torch.zeros_like(kl), rtol=0, atol=2e-6)
        obs.del_(VELOCITY)
        with self.assertRaises(KeyError):
            alg.teacher_losses(batch)

    def test_velocity_source_endpoints(self):
        for mode, counter, estimated in (("leg", 0, True), ("leg", 1, False), ("wheel", 1, True), ("leg", 5001, True)):
            alg, _ = rollout(mode, counter=counter)
            self.assertTrue((alg.storage.observations[ESTIMATED] == estimated).all())
            stats = alg.rollout_stats()
            self.assertEqual(stats["VelocityCurriculum/sample_count"], 96)
            self.assertEqual(stats["VelocityCurriculum/estimated_fraction"], float(estimated))

    def test_no_velocity_course_keeps_the_student_head(self):
        runner, obs = build_runner("wheel", overrides=["agent.algorithm.estimated_velocity_schedule=null"])
        alg = runner.alg
        self.assertIsNone(alg.estimated_velocity_schedule)
        self.assertIsNotNone(alg.actor.history_encoder.velocity)
        for index in (0, 1, 20, 5001):
            alg.counter = index
            alg.act(obs)
            saved = alg.transition.observations
            expected_student = index in (0, 20)
            self.assertTrue((saved[ESTIMATED] == expected_student).all())
            actual = alg.actor.true_velocity(obs)
            _, predicted = alg.actor.history_encoder(obs["policy"])
            torch.testing.assert_close(saved[VELOCITY], predicted if expected_student else actual)
            alg.process_env_step(obs, torch.ones(4), torch.zeros(4), {})
            alg.storage.clear()


if __name__ == "__main__":
    unittest.main()
