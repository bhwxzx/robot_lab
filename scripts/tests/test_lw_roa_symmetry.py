# SPDX-License-Identifier: BSD-3-Clause
"""Observe the actual teacher mirror objective and its velocity conditioning."""

import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from robot_lab.rl.storage.roa_storage import ESTIMATED, VELOCITY
from robot_lab.tasks.manager_based.locomotion.velocity.mdp.symmetry.lw_leg import compute_roa_symmetric_states

if __package__:
    from .test_lw_roa_storage import rollout
else:
    from test_lw_roa_storage import rollout


class RoaSymmetryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_involution_and_stored_velocity(self):
        alg, _ = rollout()
        batch = next(alg.storage.mini_batch_generator(4, 5))
        obs = batch.observations
        n = len(obs)
        augmented, actions = compute_roa_symmetric_states(alg.symmetry.env, obs, batch.actions)
        mirrored = augmented[n:]
        for key in obs.keys():
            torch.testing.assert_close(augmented[key][:n], obs[key])
        torch.testing.assert_close(mirrored[ESTIMATED], obs[ESTIMATED])
        torch.testing.assert_close(mirrored[VELOCITY], obs[VELOCITY] * torch.tensor([1, -1, 1]))
        original = obs["policy"].unflatten(1, (10, 41))
        reflected = mirrored["policy"].unflatten(1, (10, 41))
        torch.testing.assert_close(reflected[..., 39:41], -original[..., 39:41])
        torch.testing.assert_close(reflected[..., 6], original[..., 6])
        torch.testing.assert_close(reflected[..., 9:19:2], -original[..., 10:19:2])
        torch.testing.assert_close(mirrored["critic"][:, 42], -obs["critic"][:, 42])
        for key, start in (("privileged", 0), ("critic", 44)):
            torch.testing.assert_close(mirrored[key][:, start+1:start+4], obs[key][:, start+4:start+7])
            torch.testing.assert_close(mirrored[key][:, start+28], -obs[key][:, start+28])
            for base in (start + 7, start + 17):
                torch.testing.assert_close(mirrored[key][:, base:base+10:2], obs[key][:, base+1:base+10:2])
        restored, act = compute_roa_symmetric_states(alg.symmetry.env, mirrored, actions[n:])
        for key in obs.keys():
            torch.testing.assert_close(restored[key][n:], obs[key])
        torch.testing.assert_close(act[n:], batch.actions)

    def test_mirror_uses_teacher_on_both_halves(self):
        alg, _ = rollout()
        batch = next(alg.storage.mini_batch_generator(4, 5))
        n = len(batch.observations)
        with patch.object(alg.actor, "forward", side_effect=AssertionError("student inference in teacher mirror")):
            losses, kl = alg.teacher_losses(batch)
        obs = batch.observations
        self.assertEqual(len(kl), n)
        self.assertEqual(len(obs), 2 * n)
        privileged = alg.actor.priv_encoder(obs["privileged"])
        current = obs["policy"][:, -alg.actor.frame_dim :]
        teacher = alg.actor.mlp(torch.cat((current, obs[VELOCITY], privileged), dim=-1))
        _, target = compute_roa_symmetric_states(alg.symmetry.env, actions=teacher[:n].detach())
        torch.testing.assert_close(losses["symmetry"], F.mse_loss(teacher[n:], target[n:]))
        self.assertTrue(losses["symmetry"].requires_grad)
        self.assertEqual(alg.symmetry.mirror_loss_coeff, 0.1)


if __name__ == "__main__":
    unittest.main()
