# SPDX-License-Identifier: BSD-3-Clause
"""DWAQ B behavior replay, labels and terminal masking with AMP enabled."""

import unittest
from unittest.mock import patch

import torch

from robot_lab.rl.storage.dwaq_storage import CODE, LIVE
from scripts.tests.test_lw_amp_combined_cfg import combined


class AmpDwaqTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_last_frame_supervision_and_terminal_mask(self):
        runner, obs = combined("Dwaq", rough=True)
        alg = runner.alg
        obs[LIVE] = torch.tensor([[True], [False], [True], [False]])
        obs["critic"].fill_(99)
        obs["critic"][:, 471:474] = 2
        history = obs["policy"].clone()
        history[:, -39:] = 1
        obs["policy"] = history
        with patch.object(alg.actor.vae, "sample", return_value=(
            torch.zeros(4, 19), torch.zeros(4, 16), torch.zeros(4, 16)
        )), patch.object(alg.actor.vae.decoder, "forward", return_value=torch.zeros(4, 39)):
            losses = alg.vae_losses(obs)
            self.assertEqual(losses["velocity_loss"].item(), 2.)
            self.assertEqual(losses["reconstruction"].item(), .5)
            self.assertEqual(losses["autoencoder"].item(), 2.5)

    @torch.no_grad()
    def test_behavior_code_reused_and_optimizers_disjoint(self):
        runner, obs = combined("Dwaq")
        alg = runner.alg
        alg.train_mode()
        opts = [alg.optimizer, alg.vae_optimizer, alg.disc_optimizer]
        groups = [{id(p) for g in opt.param_groups for p in g["params"]} for opt in opts]
        self.assertEqual(sum(map(len, groups)), len(set.union(*groups)))
        self.assertEqual(groups[1], {id(p) for p in alg.actor.vae.parameters()})
        self.assertEqual(alg.actor.obs_dim, 58)
        self.assertIsNone(alg.symmetry)
        for i in range(24):
            alg.act(obs)
            self.assertNotIn(CODE, obs)
            code = alg.transition.observations[CODE].clone()
            done = torch.tensor([i == 11, False, False, False])
            alg.process_env_step(obs, torch.ones(4), done, {"final_obs": obs})
            torch.testing.assert_close(alg.storage.observations[CODE][i], code)
            torch.testing.assert_close(alg.storage.observations[LIVE][i, :, 0], ~done)
        alg.compute_returns(obs)
        batch = next(alg.storage.mini_batch_generator(4, 1))
        with patch.object(alg.actor.vae, "sample", side_effect=AssertionError("resampled VAE code")):
            _, kl = alg.policy_losses(batch)
        torch.testing.assert_close(kl, torch.zeros_like(kl), atol=2e-5, rtol=0)
        self.assertFalse(any(o.state for o in opts))
