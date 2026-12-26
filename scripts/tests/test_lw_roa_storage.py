# SPDX-License-Identifier: BSD-3-Clause
"""Check identity of pre-action history, velocity and selection across native shuffled batches."""

import unittest

import torch

from robot_lab.rl.storage.roa_storage import ESTIMATED, VELOCITY, extend_storage, snapshot

if __package__:
    from .test_lw_roa_model import build_runner
else:
    from test_lw_roa_model import build_runner


@torch.no_grad()
def rollout(mode="leg", terrain="Flat", counter=3501, *, enabled=True):
    runner, obs = build_runner(mode, terrain, enabled=enabled)
    alg = runner.alg
    alg.counter = counter
    selected = []
    for t in range(24):
        idx = torch.arange(4) + 4 * t
        obs["policy"][:, 0] = idx.float()
        alg.act(obs)
        if enabled:
            record = alg.transition.observations
            mask = record[ESTIMATED]
            _, estimate = alg.actor.history_encoder(obs["policy"])
            actual = alg.actor.true_velocity(obs)
            torch.testing.assert_close(record[VELOCITY], torch.where(mask, estimate, actual))
            selected.append((record[VELOCITY].clone(), mask.clone()))
        # Simulate in-place reuse of all three observation buffers, including on reset.
        for value in obs.values():
            value.normal_()
        alg.process_env_step(obs, torch.ones(4), idx % 7 < 2, {"time_outs": idx % 7 == 0})
    alg.compute_returns(obs)
    return alg, selected


class RoaStorageTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_velocity_identity(self):
        alg, selected = rollout()
        velocity, mask = map(torch.cat, zip(*selected))
        self.assertTrue(mask.any() and (~mask).any())
        storage = alg.storage
        self.assertFalse(storage.observations[VELOCITY].requires_grad)
        idx = torch.arange(96).reshape(24, 4, 1)
        torch.testing.assert_close(storage.dones.bool(), idx % 7 < 2)
        torch.testing.assert_close(storage.rewards, 1 + (idx % 7 == 0) * alg.gamma * storage.values)
        batches = storage.mini_batch_generator(4, 5)
        for _ in range(5):
            seen = []
            for _ in range(4):
                batch = next(batches)
                obs = batch.observations
                ids = obs["policy"][:, 0].long()
                seen.append(ids)
                torch.testing.assert_close(obs[VELOCITY], velocity[ids], atol=0, rtol=0)
                torch.testing.assert_close(obs[ESTIMATED], mask[ids])
                torch.testing.assert_close(batch.actions, storage.actions.flatten(0, 1)[ids])
            torch.testing.assert_close(torch.cat(seen).sort().values, torch.arange(96))

    def test_disabled_storage_and_key_collisions(self):
        alg, _ = rollout(enabled=False)
        for key in (VELOCITY, ESTIMATED):
            self.assertNotIn(key, alg.storage.observations)
        runner, obs = build_runner()
        with self.assertRaisesRegex(ValueError, "Reserved"):
            extend_storage(runner.alg.storage, 3)
        velocity = torch.randn(4, 3, requires_grad=True)
        copy = snapshot(obs, velocity, torch.zeros(4, 1, dtype=torch.bool))
        self.assertNotIn(VELOCITY, obs)
        self.assertFalse(copy[VELOCITY].requires_grad)
        with self.assertRaisesRegex(ValueError, "Reserved"):
            snapshot(copy, velocity, None)


if __name__ == "__main__":
    unittest.main()
