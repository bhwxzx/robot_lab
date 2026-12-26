# SPDX-License-Identifier: BSD-3-Clause
"""Forward-only velocity supervision checks for both native AMP variants."""

import unittest
from types import SimpleNamespace

import torch

from scripts.tests.test_lw_amp_algorithm import build


class CommandAmpVelocityTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(153)

    def test_detached_estimate_and_actor_input_isolation(self):
        for rough, command in ((False, False), (True, False), (False, True)):
            for enabled in (False, True):
                runner, obs = build(rough, command=command, velocity=enabled)
                alg = runner.alg
                actor = alg.actor
                policy = obs["policy"]
                latent = actor.get_latent(obs)
                self.assertFalse(latent.requires_grad)
                self.assertEqual(latent.shape, (4, 393 if enabled else 390))
                torch.testing.assert_close(latent[:, :390], policy)
                if enabled:
                    predicted = actor.estimate_velocity(obs)
                    self.assertTrue(predicted.requires_grad)
                    torch.testing.assert_close(latent[:, 390:], predicted)
                    self.assertTrue(alg.velocity_loss(obs).requires_grad)
                    params = {id(p) for g in alg.optimizer.param_groups for p in g["params"]}
                    self.assertTrue(all(id(p) in params for p in actor.estimator.parameters()))
                else:
                    self.assertIsNone(actor.estimator)
                    with self.assertRaisesRegex(RuntimeError, "disabled"):
                        actor.estimate_velocity(obs)
                reference = actor(obs)
                for name in obs.keys():
                    if name != "policy":
                        obs[name].fill_(torch.nan)
                torch.testing.assert_close(actor(obs), reference)

    @torch.inference_mode()
    def test_pre_action_labels_and_symmetric_minibatch(self):
        for command in (True, False):
            runner, obs = build(command=command)
            alg = runner.alg
            for t in range(24):
                obs["critic"].unflatten(1, (10, 48))[:, -1, 39:42] = torch.tensor([t, t + 1, -t])
                alg.act(obs)
                post = obs.clone()
                post["critic"].unflatten(1, (10, 48))[:, -1, 39:42] = 1000
                alg.process_env_step(post, torch.ones(4), torch.zeros(4, dtype=torch.bool), {})
                obs = post
            alg.compute_returns(obs)
            batch = next(alg.storage.mini_batch_generator(alg.num_mini_batches, 1))
            n = len(batch.actions)
            pre = batch.observations["critic"].unflatten(1, (10, 48))[:, -1, 39:42].clone()
            self.assertTrue((pre.abs() <= 24).all())
            loss, terms, kl = alg.policy_losses(batch)
            self.assertTrue(torch.isfinite(loss) and torch.isfinite(kl))
            target = torch.cat([pre, pre * torch.tensor([1., -1., 1.])])
            actual = batch.observations["critic"].unflatten(1, (10, 48))[:, -1, 39:42]
            self.assertEqual(len(actual), 2 * n)
            torch.testing.assert_close(actual, target)
            predicted = alg.actor.estimate_velocity(batch.observations)
            torch.testing.assert_close(terms["velocity"], (predicted - target).square().mean())
            self.assertFalse(alg.optimizer.state or alg.disc_optimizer.state)
            self.assertTrue(all(p.grad is None for p in alg.actor.parameters()))

    def test_estimator_requires_named_critic_label_at_expected_offset(self):
        policy = ["base_ang_vel", "projected_gravity", "velocity_commands", "joint_pos", "joint_vel", "actions"]
        critic = [*policy, "base_lin_vel_heading", "feet_pos_in_body"]
        group = SimpleNamespace(
            concatenate_terms=True, concatenate_dim=-1, history_length=10, flatten_history_dim=True,
            history_order="time", history_newest_first=False,
        )
        manager = SimpleNamespace(
            cfg={"policy": group, "critic": group},
            active_terms={"policy": policy, "critic": critic},
            group_obs_term_dim={"critic": [(30,), (30,), (30,), (100,), (100,), (100,), (30,), (60,)]},
        )
        build(command=True, manager=manager)
        for field, value in (("history_order", "term"), ("history_newest_first", True), ("flatten_history_dim", False)):
            original = getattr(group, field)
            setattr(group, field, value)
            with self.assertRaisesRegex(ValueError, "history_order"):
                build(command=True, manager=manager)
            setattr(group, field, original)
        manager.group_obs_term_dim["critic"][2] = (40,)
        with self.assertRaisesRegex(ValueError, "base_lin_vel_heading"):
            build(command=True, manager=manager)
        critic[-2] = "other_velocity"
        with self.assertRaisesRegex(ValueError, "observation order"):
            build(command=True, manager=manager)


if __name__ == "__main__":
    unittest.main()
