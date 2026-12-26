# SPDX-License-Identifier: BSD-3-Clause
"""Verify pre-step snapshots, done handling and native shuffled batches on CPU."""

import unittest

import torch

from robot_lab.rl.storage.dwaq_storage import CODE, LIVE, extend_storage, rollout_observations

if __package__:
    from .test_lw_dwaq_model import build_runner
else:
    from test_lw_dwaq_model import build_runner


@torch.no_grad()
def collect_marked_rollout(mode):
    runner, obs = build_runner(mode)
    alg = runner.alg
    recorded = []
    for t in range(24):
        marker = torch.arange(4) + 4 * t
        obs["policy"][:, 0] = marker.float()
        obs["critic"][:, -1] = marker.float()
        alg.act(obs)
        recorded.append(alg.transition.observations[CODE].clone())
        # Reuse the environment buffers, including at reset boundaries.
        obs["policy"].normal_()
        obs["critic"].normal_()
        timeouts = marker % 7 == 0
        failures = marker % 7 == 1
        alg.process_env_step(obs, torch.ones(4), timeouts | failures, {"time_outs": timeouts})
    alg.compute_returns(obs)
    return alg, torch.cat(recorded)


class DwaqStorageTests(unittest.TestCase):
    def test_alignment_and_termination(self):
        torch.manual_seed(42)
        for mode in ("leg-Dwaq", "wheel-Dwaq"):
            with self.subTest(mode=mode):
                alg, expected = collect_marked_rollout(mode)
                storage = alg.storage
                self.assertEqual(storage.step, 24)
                self.assertFalse(storage.observations[CODE].requires_grad)
                markers = torch.arange(96).reshape(24, 4, 1)
                timeout, done = markers % 7 == 0, markers % 7 < 2
                torch.testing.assert_close(storage.observations[LIVE], ~done)
                torch.testing.assert_close(storage.dones.bool(), done)
                torch.testing.assert_close(storage.rewards, 1 + timeout * alg.gamma * storage.values)
                torch.testing.assert_close(storage.returns[done], storage.rewards[done])
                self.assertTrue(torch.isfinite(storage.advantages).all())
                batches = storage.mini_batch_generator(alg.num_mini_batches, alg.num_learning_epochs)
                for _ in range(alg.num_learning_epochs):
                    seen = []
                    for _ in range(alg.num_mini_batches):
                        batch = next(batches)
                        obs = batch.observations
                        idx = obs["policy"][:, 0].long()
                        seen.append(idx)
                        torch.testing.assert_close(obs["critic"][:, -1], idx.float())
                        torch.testing.assert_close(obs[CODE], expected[idx], rtol=0, atol=0)
                        torch.testing.assert_close(obs[LIVE], ~done.flatten(0, 1)[idx])
                        torch.testing.assert_close(batch.actions, storage.actions.flatten(0, 1)[idx])
                    torch.testing.assert_close(torch.cat(seen).sort().values, torch.arange(96))
                self.assertIsNone(next(batches, None))

    def test_reserved_fields(self):
        runner, obs = build_runner()
        with self.assertRaisesRegex(ValueError, "collide"):
            extend_storage(runner.alg.storage, 19)
        code = torch.randn(4, 19, requires_grad=True)
        self.assertFalse(rollout_observations(obs, code)[CODE].requires_grad)
        self.assertNotIn(CODE, obs)
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            rollout_observations(obs.set(CODE, code), code)


if __name__ == "__main__":
    unittest.main()
