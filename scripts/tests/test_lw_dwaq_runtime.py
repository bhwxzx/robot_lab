# SPDX-License-Identifier: BSD-3-Clause
"""Run a single real Leg or Wheel DWAQ rollout and check stored behavior probabilities."""

import argparse

from test_lw_ppo_runtime import check_finite, run

import torch

from robot_lab.rl.storage.dwaq_storage import CODE, LIVE


def check_batch(alg, batch):
    assert not alg.vae_optimizer.state
    assert batch.observations[CODE].shape[-1] == 19
    assert batch.observations[LIVE].dtype == torch.bool
    torch.testing.assert_close(alg.storage.observations[LIVE], ~alg.storage.dones.bool())
    frames = alg.storage.observations["policy"].unflatten(-1, (alg.actor.history_length, alg.actor.frame_dim))
    done = alg.storage.dones[:-1, :, 0].bool()
    prev, curr = frames[:-1][~done], frames[1:][~done]
    torch.testing.assert_close(curr[:, :-1], prev[:, 1:])
    fresh = frames[1:][done]
    torch.testing.assert_close(fresh, fresh[:, -1:].expand_as(fresh))
    losses, kl = alg.policy_losses(batch)
    auxiliary = alg.vae_losses(batch.observations)
    check_finite(kl, *losses.values(), *auxiliary.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--mode", choices=("leg", "wheel"), required=True)
    mode, remaining = parser.parse_known_args()
    width = 41 if mode.mode == "leg" else 39

    def check_obs(env, obs):
        assert obs["policy"].shape == (4, 5 * width)
        current = obs["policy"][:, -width:]
        torch.testing.assert_close(current[:, 29:39], env.unwrapped.action_manager.action)
        assert obs["critic"].ndim == 2
        velocity = env.unwrapped.scene["robot"].data.root_lin_vel_b.torch
        torch.testing.assert_close(obs["critic"][:, width : width + 3], velocity.clamp(-100, 100) * 2.0)

    run(f"{mode.mode}-Dwaq", check_obs, check_batch, remaining)
