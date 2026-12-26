# SPDX-License-Identifier: BSD-3-Clause
"""DWAQ objectives and checkpoint tests without backward passes or optimizer steps."""

import io
import unittest
from unittest.mock import patch

import torch

from robot_lab.rl.storage.dwaq_storage import CODE, LIVE

if __package__:
    from .test_lw_dwaq_model import build_runner
    from .test_lw_dwaq_storage import collect_marked_rollout
else:
    from test_lw_dwaq_model import build_runner
    from test_lw_dwaq_storage import collect_marked_rollout


def parameter_ids(loss):
    """Read autograd graph leaves without calculating gradients."""
    stack, visited, ids = [loss.grad_fn], set(), set()
    while stack:
        node = stack.pop()
        if node is None or node in visited:
            continue
        visited.add(node)
        if hasattr(node, "variable"):
            ids.add(id(node.variable))
        stack.extend(parent for parent, _ in node.next_functions)
    return ids


class DwaqAlgorithmTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_conditional_ratio_and_optimizer_partition(self):
        for mode in ("leg-Dwaq", "wheel-Dwaq"):
            with self.subTest(mode=mode):
                alg, _ = collect_marked_rollout(mode)
                batch = next(alg.storage.mini_batch_generator(4, 5))
                obs = batch.observations
                # Only the current frame and recorded code may influence the conditional policy.
                obs["policy"][:, :-alg.actor.frame_dim].zero_()
                with patch.object(alg.actor.vae, "sample", side_effect=AssertionError("resampled")), patch.object(
                    alg.actor.vae, "mean_code", side_effect=AssertionError("substituted mean")
                ):
                    losses, kl = alg.policy_losses(batch)
                torch.testing.assert_close(kl, torch.zeros_like(kl), rtol=0, atol=1e-6)
                log_p = alg.actor.get_output_log_prob(batch.actions)
                ratio = (log_p - batch.old_actions_log_prob.squeeze(-1)).exp()
                torch.testing.assert_close(ratio, torch.ones_like(ratio), rtol=0, atol=1e-5)
                ppo = {id(p) for group in alg.optimizer.param_groups for p in group["params"]}
                vae = {id(p) for group in alg.vae_optimizer.param_groups for p in group["params"]}
                self.assertTrue(ppo.isdisjoint(vae))
                self.assertEqual(vae, {id(p) for p in alg.actor.vae.parameters()})
                self.assertEqual(ppo | vae, {id(p) for m in (alg.actor, alg.critic) for p in m.parameters()})
                self.assertEqual(parameter_ids(sum(losses.values())), ppo)
                self.assertEqual(parameter_ids(alg.vae_losses(obs)["autoencoder"]), vae)
                self.assertFalse(alg.optimizer.state or alg.vae_optimizer.state)
                self.assertTrue(all(p.grad is None for p in alg.rl_parameters + alg.vae_parameters))
                obs.del_(CODE)
                with self.assertRaisesRegex(ValueError, "Missing sampled"):
                    alg.policy_losses(batch)

    def test_masked_vae_targets(self):
        for mode, start in (("leg-Dwaq", 41), ("wheel-Dwaq", 39)):
            with self.subTest(mode=mode):
                runner, obs = build_runner(mode)
                alg = runner.alg
                obs.set(LIVE, torch.tensor([[True], [False], [True], [False]]))
                obs["critic"][:, start : start + 3] = torch.tensor([2.0, -1.0, 0.5])
                torch.manual_seed(7)
                code, mean, logvar = alg.actor.vae.sample(obs["policy"])
                rec = alg.actor.vae.decoder(code)
                valid = obs[LIVE].squeeze(-1)
                v_error = code[valid, :3] - obs["critic"][valid, start : start + 3]
                v_loss = v_error.square().sum() / (4 * 3)
                recon = (rec[valid] - obs["policy"][valid, -start:]).square().sum() / (4 * start)
                kl = 0.5 * (logvar.exp() + mean.square() - logvar - 1)[valid].sum() / 4
                torch.manual_seed(7)
                actual = alg.vae_losses(obs)
                torch.testing.assert_close(actual["velocity_loss"], v_loss)
                torch.testing.assert_close(actual["reconstruction"], recon)
                torch.testing.assert_close(actual["latent_kl"], kl)
                torch.testing.assert_close(actual["autoencoder"], v_loss + recon + alg.vae_beta * kl)
                obs[LIVE].zero_()
                for loss in alg.vae_losses(obs).values():
                    self.assertEqual(loss.item(), 0)

    def test_runner_checkpoint_in_memory(self):
        for mode in ("leg-normal-ppo", "leg-Dwaq", "wheel-Dwaq"):
            with self.subTest(mode=mode), torch.no_grad():
                runner, obs = build_runner(mode)
                runner.current_learning_iteration = 7
                expected = runner.get_inference_policy()(obs)
                memory = io.BytesIO()
                with patch.object(runner.logger, "save_model"):
                    runner.save(memory, infos={"source": "synthetic"})
                loaded, _ = build_runner(mode)
                if mode.endswith("Dwaq"):
                    loaded.alg.vae_optimizer.param_groups[0]["lr"] = 0.0
                memory.seek(0)
                self.assertEqual(loaded.load(memory, map_location="cpu"), {"source": "synthetic"})
                self.assertEqual(loaded.current_learning_iteration, 7)
                torch.testing.assert_close(loaded.get_inference_policy()(obs), expected, rtol=0, atol=0)
                self.assertFalse(loaded.alg.optimizer.state)
                if mode.endswith("Dwaq"):
                    self.assertEqual(loaded.alg.vae_optimizer.param_groups[0]["lr"], 1e-3)
                    self.assertFalse(loaded.alg.vae_optimizer.state)
                    actor_only = {"actor_state_dict": runner.alg.save()["actor_state_dict"]}
                    self.assertFalse(loaded.alg.load(actor_only, load_cfg={"actor": True}))
                    with self.assertRaisesRegex(ValueError, "VAE optimizer"):
                        loaded.alg.load(actor_only)
                    with self.assertRaisesRegex(ValueError, "Legacy DWAQ"):
                        loaded.alg.load({"model_state_dict": {}})


if __name__ == "__main__":
    unittest.main()
