# SPDX-License-Identifier: BSD-3-Clause
"""AMP-ROA velocity curriculum, VAE-free student and teacher-only replay."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from robot_lab.rl.storage.roa_storage import ESTIMATED, VELOCITY
from robot_lab.rl.velocity_diagnostics import critic_diagnostic_layout
from scripts.tests.test_lw_amp_combined_cfg import combined


class AmpRoaTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    @torch.no_grad()
    def test_privileged_teacher_and_student_inputs(self):
        for velocity in (True, False):
            runner, obs = combined("Roa", rough=True, velocity=velocity)
            alg = runner.alg
            self.assertEqual(alg.actor.obs_dim, 62 if velocity else 59)
            self.assertEqual(alg.actor.vel_offset, 471)
            self.assertEqual(alg.critic.obs_dim, 697)
            torch.testing.assert_close(alg.actor.true_velocity(obs), obs["critic"][:, 471:474])
            self.assertEqual(alg.actor.priv_encoder(obs["privileged"]).shape, (4, 20))
            alg.act(obs)
            self.assertTrue(alg.student_rollout)
            for key in (VELOCITY, ESTIMATED):
                self.assertEqual(key in alg.transition.observations, velocity)
            self.assertEqual(alg.discriminator.penalty_batch, 4096)
            self.assertIsNone(alg.symmetry)
            self.assertEqual(alg.estimated_probability, float(velocity))

    @torch.no_grad()
    def test_teacher_to_student_does_not_bridge_the_gap(self):
        runner, obs = combined("Roa")
        alg = runner.alg
        alg.train_mode()
        def collect(counter, frame):
            alg.counter = counter
            obs["amp"].fill_(frame)
            alg.act(obs)
            return alg.process_env_step(obs, torch.ones(4), torch.zeros(4, dtype=torch.bool), {})
        for _ in range(10):
            collect(19, 1.)
        self.assertEqual(alg.replay.size, 4)
        before = alg.replay.windows[:4].clone()
        with patch.object(alg.discriminator, "mix", side_effect=AssertionError("student received style")):
            info = collect(20, 2.)
        self.assertFalse(any(key.startswith("AMP/") for key in info))
        self.assertEqual(alg.replay.size, 4)
        self.assertFalse(alg.replay.lengths.any())
        torch.testing.assert_close(alg.storage.rewards[10], torch.ones(4, 1))
        for _ in range(9):
            self.assertFalse(collect(21, 3.)["AMP/valid_windows"].any())
        self.assertTrue(collect(21, 3.)["AMP/valid_windows"].all())
        self.assertEqual(alg.replay.size, 8)
        torch.testing.assert_close(alg.replay.windows[:4], before)
        self.assertTrue((alg.replay.windows[4:8] == 3).all())

    def test_diagnostics_decode_the_current_unscaled_heading_velocity(self):
        runner, obs = combined("Roa")
        names = ["base_ang_vel", "projected_gravity", "velocity_commands", "joint_pos", "joint_vel",
                 "actions", "base_lin_vel_heading", "feet_pos_in_body"]
        widths = [3, 3, 3, 10, 10, 10, 3, 6]
        group = SimpleNamespace(
            enable_corruption=False, concatenate_terms=True, concatenate_dim=-1,
            history_length=10, history_order="time", history_newest_first=False, flatten_history_dim=True,
        )
        for name in names:
            setattr(group, name, SimpleNamespace(history_length=10, scale=.25 if name == "base_ang_vel" else 1.))
        manager = SimpleNamespace(active_terms={"critic": names}, cfg={"critic": group},
                                  group_obs_term_dim={"critic": [(w * 10,) for w in widths]})
        env = SimpleNamespace(unwrapped=SimpleNamespace(observation_manager=manager))
        layout = critic_diagnostic_layout(env, runner.alg.actor)
        for name, offset, scale in (("base_ang_vel", 432, .25), ("velocity_commands", 438, 1.), ("base_lin_vel", 471, 1.)):
            actual, clipped = layout[name].decode(obs["critic"])
            torch.testing.assert_close(actual, obs["critic"][:, offset:offset + 3].double() / scale)
            self.assertFalse(clipped.any())
        group.history_newest_first = True
        with self.assertRaises(ValueError):
            critic_diagnostic_layout(env, runner.alg.actor)

    @torch.no_grad()
    def test_inference_is_independent_of_privileged_inputs(self):
        runner, obs = combined("Roa", inference=True)
        policy = runner.get_inference_policy()
        before = policy(obs)
        obs["privileged"].fill_(float("nan"))
        torch.testing.assert_close(policy(obs), before)
        self.assertIsNone(runner.alg.discriminator)
