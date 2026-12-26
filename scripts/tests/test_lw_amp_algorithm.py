# SPDX-License-Identifier: BSD-3-Clause
"""Forward-only checks for AMP replay, rewards, symmetry and PPO bookkeeping."""

import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner
from tensordict import TensorDict

import robot_lab.tasks  # noqa: F401
from robot_lab.rl.models.amp_discriminator import AmpDiscriminator
from robot_lab.rl.storage.amp_replay import AmpReplay
from robot_lab.tasks.manager_based.locomotion.velocity.config.LW.LW_Leg.agents.rsl_rl_amp_cfg import (
    LWFlatAmpRunnerCfg,
    LWFlatCommandAmpRunnerCfg,
    LWRoughAmpRunnerCfg,
)
from robot_lab.tasks.manager_based.locomotion.velocity.mdp.rewards import feet_distance_y_exp, foot_landing_vel
from robot_lab.tasks.manager_based.locomotion.velocity.mdp.symmetry.lw_leg import compute_amp_symmetric_states


def build(rough=False, inference=False, *, command=False, velocity=True, rsi=0.0, manager=None, reset=None, cfg=None):
    if cfg is None:
        cfg = LWRoughAmpRunnerCfg() if rough else LWFlatAmpRunnerCfg()
        if command:
            cfg = LWFlatCommandAmpRunnerCfg()
    cfg.amp_rsi_probability = rsi
    if hasattr(cfg, "resolve_amp_policy"):
        cfg.use_velocity_estimation = velocity
        cfg.resolve_amp_policy()
    cfg.device = "cpu"
    if inference:
        cfg.amp_motion_files = ["/nonexistent/actor-only/*.txt"]
    obs = TensorDict({
        "policy": torch.randn(4, 390), "critic": torch.randn(4, 480),
        "amp": torch.randn(4, 28 if command else 22),
    }, batch_size=[4])
    if cfg.critic.privileged_dim:
        obs["privileged"] = torch.randn(4, cfg.critic.privileged_dim)
    if cfg.critic.terrain_dim:
        obs["terrain"] = torch.randn(4, 187)
    if command:
        obs["amp_command"] = torch.tensor([[0., 0., 0.], [.5, 0., .1], [-.1, 0., -.3], [.8, 0., -.35]])
        obs["policy"][:, -39:][:, 6:9] = obs["amp_command"]
    env = SimpleNamespace(
        get_observations=lambda: obs, cfg={}, num_actions=10, num_envs=4,
        unwrapped=SimpleNamespace(step_dt=0.02, observation_manager=manager, amp_rsi=reset),
    )
    with contextlib.redirect_stdout(io.StringIO()):
        runner = create_rsl_rl_runner(env, cfg, inference=inference)
    return runner, obs


class AmpAlgorithmTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_history_and_terminal_filter(self):
        replay = AmpReplay(4, 3, 1, 4, "cpu")
        live = torch.zeros(4, dtype=torch.bool)
        for t in (1, 2):
            ready, _ = replay.advance(torch.full((4, 1), float(t)), live, None)
            self.assertFalse(ready.any())
        terminal = {"amp": torch.tensor([[3.0], [float("nan")], [0.0], [0.0]])}
        ready, windows = replay.advance(torch.full((4, 1), 4.0), torch.tensor([1, 1, 0, 0]), terminal)
        self.assertEqual(ready.tolist(), [True, False, True, True])
        self.assertEqual(windows.tolist(), [[1, 2, 3], [1, 2, 4], [1, 2, 4]])
        self.assertEqual(replay.lengths.tolist(), [0, 0, 3, 3])
        for missing in (None, {}, {"amp": torch.ones(2, 1)}):
            ready, _ = replay.advance(torch.full((4, 1), 5.0), torch.tensor([0, 0, 1, 0]), missing)
            self.assertFalse(ready[2])
        self.assertEqual(replay.size, 4)
        self.assertTrue(torch.isfinite(replay.sample(12)).all())
        self.assertTrue((replay.windows[:, -1] == 5.0).all())
        replay.clear()
        with self.assertRaises(RuntimeError):
            replay.sample(1)

    def test_mirror_every_term_and_height(self):
        for rough, command in ((False, False), (True, False), (False, True)):
            _, obs = build(rough, command=command)
            actions = torch.randn(4, 10)
            both, act = compute_amp_symmetric_states(None, obs, actions)
            mirrored = both[4:]
            torch.testing.assert_close(act[4:], -actions.view(4, 5, 2).flip(-1).flatten(1))
            policy, reflected = (x["policy"].unflatten(1, (10, 39)) for x in (obs, mirrored))
            critic, reflected_critic = (x["critic"].unflatten(1, (10, 48)) for x in (obs, mirrored))
            torch.testing.assert_close(reflected[..., 0], -policy[..., 0])
            torch.testing.assert_close(reflected[..., 6], policy[..., 6])
            torch.testing.assert_close(reflected[..., 9:19:2], -policy[..., 10:19:2])
            torch.testing.assert_close(reflected_critic[..., 40], -critic[..., 40])
            torch.testing.assert_close(reflected_critic[..., 43], -critic[..., 46])
            torch.testing.assert_close(mirrored["amp"][:, -6], obs["amp"][:, -3])
            torch.testing.assert_close(mirrored["amp"][:, -5], -obs["amp"][:, -2])
            if command:
                torch.testing.assert_close(mirrored["amp_command"][:, 2], -obs["amp_command"][:, 2])
                torch.testing.assert_close(mirrored["amp"][:, 1], -obs["amp"][:, 1])
            if rough:
                grid = obs["terrain"].view(4, 11, 17)
                torch.testing.assert_close(mirrored["terrain"], grid.flip(1).flatten(1))
            original, act2 = compute_amp_symmetric_states(None, mirrored, act[4:])
            for key in obs.keys():
                torch.testing.assert_close(original[key][4:], obs[key])
            torch.testing.assert_close(act2[4:], actions)

    def test_side_specific_rewards(self):
        # Body storage is right then left, contact storage left then right.
        pos = torch.tensor([[[0.0, -0.21, 0.10], [0.0, 0.21, 0.10]]])
        vel = torch.tensor([[[0.0, 0.0, -2.0], [0.0, 0.0, -3.0]]])
        data = SimpleNamespace(
            body_link_pos_w=SimpleNamespace(torch=pos), root_link_pos_w=SimpleNamespace(torch=torch.zeros(1, 3)),
            root_link_quat_w=SimpleNamespace(torch=torch.tensor([[0.0, 0.0, 0.0, 1.0]])),
            body_pos_w=pos, body_lin_vel_w=vel,
        )
        sensor = SimpleNamespace(data=SimpleNamespace(net_forces_w=torch.tensor([[[0., 0., 5.], [0., 0., 0.]]])))

        class Scene(dict):
            sensors = {"contact": sensor}

        env = SimpleNamespace(scene=Scene(robot=SimpleNamespace(data=data)), num_envs=1, device="cpu")
        lr = SimpleNamespace(name="robot", body_ids=[1, 0])
        rl = SimpleNamespace(name="robot", body_ids=[0, 1])
        self.assertAlmostEqual(feet_distance_y_exp(env, 0.42, 0.2, lr).item(), 1.0)
        self.assertAlmostEqual(feet_distance_y_exp(env, 0.42, 0.2, rl).item(), 0.000148, places=6)
        contact = SimpleNamespace(name="contact", body_ids=[1, 0])
        # The left foot has contact. Only the right foot's downward speed contributes.
        with patch(f"{foot_landing_vel.__module__}.terrain_height_below", return_value=torch.zeros(1, 2)):
            self.assertAlmostEqual(foot_landing_vel(env, rl, contact, 0.071, 0.08).item(), 4.0)
            # Reversing both selectors preserves the result. Swapping the sensor alone changes it.
            contact.body_ids = [0, 1]
            self.assertAlmostEqual(foot_landing_vel(env, lr, contact, 0.071, 0.08).item(), 4.0)
            self.assertAlmostEqual(foot_landing_vel(env, rl, contact, 0.071, 0.08).item(), 9.0)

    @torch.no_grad()
    def test_discriminator_and_normalizer(self):
        disc = AmpDiscriminator(LWFlatAmpRunnerCfg().to_dict(), 22, 0.02)
        disc.head.weight.zero_()
        disc.head.bias.fill_(1.0)
        task = torch.tensor([1.0, 2.0])
        ready = torch.tensor([True, False])
        windows = torch.randn(1, 220)
        mixed, style = disc.mix(task, ready, windows)
        torch.testing.assert_close(style, torch.tensor([0.04]))
        torch.testing.assert_close(mixed, torch.tensor([0.328, 2.0]))
        disc.head.bias.fill_(-2.0)
        self.assertEqual(disc.mix(task, ready, windows)[1].item(), 0.0)
        self.assertEqual(disc.least_squares(-task, task).item(), 0.5)
        disc.normalizer.update(torch.ones(3, 220), torch.full((3, 220), 3.0))
        self.assertAlmostEqual(disc.normalizer.count.item(), 60.0001)
        torch.testing.assert_close(disc.normalizer.mean, torch.full((22,), 2.0), atol=1e-5, rtol=0)
        self.assertEqual(disc.normalizer(torch.full_like(windows, 100.0)).max().item(), 10.0)

    @torch.inference_mode()
    def test_single_timeout_correction_and_rollout(self):
        runner, obs = build()
        alg = runner.alg
        self.assertIsNone(alg.discriminator)
        for i in range(24):
            alg.act(obs)
            done = torch.tensor([i == 10, False, False, False])
            extras = {"time_outs": done, "final_obs": {"amp": torch.full_like(obs["amp"], 4.0)}}
            values = alg.transition.values.flatten().clone()
            task = torch.ones(4)
            info = alg.process_env_step(obs, task, done, extras)
            expected = info["Training/mean_reward"] + done * alg.gamma * values
            torch.testing.assert_close(alg.storage.rewards[i, :, 0], expected)
            if i == 10:
                torch.testing.assert_close(alg.replay.windows[4, -22:], extras["final_obs"]["amp"][0])
        self.assertFalse(alg.discriminator.head.weight.is_inference())
        self.assertEqual(alg.replay.size, 51)
        alg.compute_returns(obs)
        self.assertTrue(torch.isfinite(alg.storage.returns).all())
        self.assertFalse(alg.optimizer.state or alg.disc_optimizer.state)
        self.assertEqual([g["weight_decay"] for g in alg.disc_optimizer.param_groups], [1e-4, 1e-2])
        self.assertTrue(all(p.grad is None for p in alg.discriminator.parameters()))


if __name__ == "__main__":
    unittest.main()
