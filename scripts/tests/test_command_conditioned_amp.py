# SPDX-License-Identifier: BSD-3-Clause
"""CPU checks for the native command-conditioned AMP loader, rewards and replay."""

import ast
import json
import math
import unittest
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from robot_lab.rl.amp_data import motion_segment
from robot_lab.rl.command_amp_data import CommandAmpExpert, CommandGridSampler
from robot_lab.rl.storage.amp_replay import AmpReplay
from robot_lab.tasks.manager_based.locomotion.velocity.config.LW.LW_Leg.agents.rsl_rl_amp_cfg import (
    LWFlatCommandAmpRunnerCfg,
)
from scripts.tests.test_lw_amp_algorithm import build


def load_reward_terms(*names, **dependencies):
    """Load the requested reward terms without starting Isaac Sim for the CPU tests."""
    path = Path(__file__).resolve().parents[2] / (
        "source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/mdp/rewards.py"
    )
    tree = ast.parse(path.read_text(), filename=str(path))
    terms = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
    namespace = {
        "torch": torch,
        "ManagerBasedRLEnv": SimpleNamespace,
        "SceneEntityCfg": lambda name: SimpleNamespace(name=name),
        **dependencies,
    }
    exec(compile(ast.Module(body=terms, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def robot(data):
    """Mirror Isaac Lab 3.1 array views without copying the tensors updated by each fixture."""
    return SimpleNamespace(data=SimpleNamespace(**{k: SimpleNamespace(torch=v) for k, v in vars(data).items()}))


class TermBase:
    def __init__(self, cfg, env):
        self.cfg, self._env = cfg, env


class WindowedTrackingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def inverse_heading(quat, velocity):
            # The fixtures face either world +X or world +Y.
            x, y, z = velocity.unbind(dim=1)
            return torch.where(quat[:, 3:] != 0, torch.stack((y, -x, z), dim=1), velocity)

        terms = load_reward_terms(
            "_velocity_tracking_target", "WindowedLinearVelocityTracking",
            ManagerTermBase=TermBase, RewardTermCfg=SimpleNamespace,
            yaw_quat=lambda q: q, quat_apply_inverse=inverse_heading,
        )
        cls.term_type = terms["WindowedLinearVelocityTracking"]

    def setUp(self):
        self.params = dict(command_name="base_velocity", std=.5, average_std=.18, window_s=.8,
                           average_ratio=.8, transition_s=.4)
        self.commands = torch.tensor([[.2, 0., 0.]]).repeat(3, 1)
        self.velocity = torch.zeros(3, 3)
        self.quat = torch.tensor([[1., 0., 0., 0.]]).repeat(3, 1)
        data = SimpleNamespace(root_quat_w=self.quat, root_lin_vel_w=self.velocity)
        self.env = SimpleNamespace(num_envs=3, device="cpu", step_dt=.02, scene={"robot": robot(data)},
                                   command_manager=SimpleNamespace(get_command=lambda name: self.commands))
        self.term = self.term_type(SimpleNamespace(params=self.params), self.env)

    def test_heading_frame_mean_ramp_and_repeated_wraps(self):
        # Alternate lateral sway and heading. Every 40-frame mean in the heading frame is (0.3, 0).
        instant = math.exp(-(.1**2 + .2**2) / .5**2)
        average = math.exp(-.1**2 / .18**2)
        self.velocity[1, 0] = .2
        for step in range(1, 131):
            if step % 2:
                self.quat[0] = torch.tensor([1., 0., 0., 0.])
                self.velocity[0] = torch.tensor([.3, .2, 1.])
            else:
                self.quat[0] = torch.tensor([1., 0., 0., 1.]) / math.sqrt(2)
                self.velocity[0] = torch.tensor([.2, .3, -1.])
            alpha = .8 * min(1., max(0., (step * .02 - .8) / .4))
            expected = torch.tensor([
                (1 - alpha) * instant + alpha * average,
                1.,
                (1 - alpha) * math.exp(-.2**2 / .5**2) + alpha * math.exp(-.2**2 / .18**2),
            ])
            torch.testing.assert_close(self.term(self.env, **self.params), expected)

    def test_yaw_switch_and_same_command_reset_leave_other_windows_intact(self):
        self.velocity[:, 0] = .3
        for _ in range(67):
            self.term(self.env, **self.params)
        self.commands[0, 2] = .3
        self.term.reset(env_ids=torch.tensor([1]))
        self.velocity[:, 0] = .1
        instant = math.exp(-.1**2 / .5**2)
        for step in range(1, 61):
            alpha = .8 * min(1., max(0., (step - 40) / 20))
            fresh = (1 - alpha) * instant + alpha * math.exp(-.1**2 / .18**2)
            # Only the third environment retains the old samples, dropping one on every step.
            error = .1 - .2 * min(step, 40) / 40
            continuous = .2 * instant + .8 * math.exp(-error**2 / .18**2)
            torch.testing.assert_close(self.term(self.env, **self.params), torch.tensor([fresh, fresh, continuous]))

        self.commands[0, 0] = -.2
        self.assertAlmostEqual(self.term(self.env, **self.params)[0].item(), math.exp(-.3**2 / .5**2), places=6)
        self.term.reset()
        torch.testing.assert_close(self.term(self.env, **self.params),
                                   torch.tensor([math.exp(-.3**2 / .5**2), instant, instant]))

    def test_stand_and_pure_yaw_stay_instantaneous_at_a_different_control_rate(self):
        self.env.step_dt = .04
        term = self.term_type(SimpleNamespace(params=self.params), self.env)
        self.commands[:] = torch.tensor([[.1, 0., 0.], [0., 0., -.3], [.08, 0., .08]])
        original = self.commands.clone()
        self.velocity[:, 0] = .15
        for _ in range(30):
            reward = term(self.env, **self.params)
        rest = math.exp(-.15**2 / .5**2)
        moving = .2 * math.exp(-.07**2 / .5**2) + .8 * math.exp(-.07**2 / .18**2)
        torch.testing.assert_close(reward, torch.tensor([rest, rest, moving]))
        torch.testing.assert_close(self.commands, original)


class WindowedYawRateTrackingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        terms = load_reward_terms(
            "_velocity_tracking_target", "track_ang_vel_z_world_exp", "WindowedYawRateTracking",
            ManagerTermBase=TermBase, RewardTermCfg=SimpleNamespace,
        )
        cls.term_type = terms["WindowedYawRateTracking"]
        cls.instantaneous = staticmethod(terms["track_ang_vel_z_world_exp"])

    def setUp(self):
        self.params = dict(command_name="base_velocity", std=.3, average_std=.1, window_s=.8,
                           average_ratio=.3, transition_s=.4, yaw_cmd_threshold=.1, min_linear_speed=.1)
        self.commands = torch.tensor([[.2, 0., 0.]]).repeat(4, 1)
        data = SimpleNamespace(root_ang_vel_w=torch.zeros(4, 3))
        self.yaw_rate = data.root_ang_vel_w[:, 2]
        self.env = SimpleNamespace(num_envs=4, device="cpu", step_dt=.02, scene={"robot": robot(data)},
                                   command_manager=SimpleNamespace(get_command=lambda name: self.commands))

    def make_term(self):
        return self.term_type(SimpleNamespace(params=self.params), self.env)

    def test_signed_mean_ramp_and_repeated_wraps(self):
        term = self.make_term()
        # Equal instantaneous magnitudes, but only the alternating rate cancels over a stride.
        rates = torch.zeros(137, 4)
        rates[:, 0] = .1
        rates[:, 1] = .1
        rates[::2, 1] = -.1
        rates[:, 2] = torch.linspace(-.2, .2, len(rates))
        for step, rate in enumerate(rates, 1):
            self.yaw_rate.copy_(rate)
            mean = rates[max(0, step - 40):step].mean(dim=0)
            alpha = .3 * min(1., max(0., (step - 40) / 20))
            expected = (1 - alpha) * torch.exp(-(rate / .3).square()) + alpha * torch.exp(-(mean / .1).square())
            torch.testing.assert_close(term(self.env, **self.params), expected)

    def test_reverse_yaw_change_and_partial_reset_are_independent(self):
        term = self.make_term()
        self.yaw_rate.fill_(.15)
        for _ in range(67):
            term(self.env, **self.params)
        self.commands[0, 0] = -.2
        self.commands[1, 2] = .05
        term.reset(env_ids=torch.tensor([2]))
        self.yaw_rate.fill_(-.05)
        instant = self.instantaneous(self.env, "base_velocity", .3)
        for step in range(1, 62):
            # Only environment 3 retains pre-switch samples while its window slides.
            mean = self.yaw_rate.clone()
            mean[3] = .15 - .2 * min(step, 40) / 40
            ramp = min(1., max(0., (step - 40) / 20))
            alpha = torch.tensor([.3 * ramp, .15 * ramp, .3 * ramp, .3])
            average = torch.exp(-((mean - self.commands[:, 2]) / .1).square())
            torch.testing.assert_close(term(self.env, **self.params), (1 - alpha) * instant + alpha * average)
        term.reset()
        torch.testing.assert_close(term(self.env, **self.params), instant)

    def test_stand_turn_and_speed_boundaries_match_world_rate_reward(self):
        self.yaw_rate.fill_(.16)
        for commands in (
            [[0., 0., 0.], [0., 0., .1], [0., 0., -.35], [.1, 0., .05]],
            [[.2, 0., -.1], [-.2, 0., .1], [.2, 0., .25], [.08, 0., -.08]],
        ):
            self.commands.copy_(torch.tensor(commands))
            expected = self.instantaneous(self.env, "base_velocity", .3)
            term = self.make_term()
            for _ in range(65):
                torch.testing.assert_close(term(self.env, **self.params), expected)
            torch.testing.assert_close(self.commands, torch.tensor(commands))

    def test_turn_taper_at_different_control_rate(self):
        self.env.step_dt = .04
        self.commands[:] = torch.tensor([[.2, 0., .05], [-.2, 0., -.05], [.2, 0., .025], [0., -.2, 0.]])
        self.yaw_rate.copy_(self.commands[:, 2] + .1)
        term = self.make_term()
        for step in range(1, 32):
            alpha = torch.tensor([.15, .15, .225, .3]) * min(1., max(0., (step - 20) / 10))
            expected = (1 - alpha) * math.exp(-(.1 / .3)**2) + alpha * math.exp(-1.)
            torch.testing.assert_close(term(self.env, **self.params), expected)

    def test_invalid_window_parameters(self):
        for key, value in (("window_s", 0.), ("transition_s", 0.), ("std", 0.), ("average_std", -.1),
                           ("average_ratio", 1.1), ("yaw_cmd_threshold", 0.), ("min_linear_speed", -.1)):
            with self.subTest(key=key), patch.dict(self.params, {key: value}), self.assertRaises(ValueError):
                self.make_term()


class CommandAmpTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(153)

    def test_standing_rewards_use_the_same_inclusive_command_radius(self):
        rewards = load_reward_terms(
            "stand_still", "stop_motion",
            mdp=SimpleNamespace(joint_deviation_l1=lambda env, cfg: env.deviation.clone()),
        )
        commands = torch.tensor([
            [0., 0., 0.], [-.1, 0., 0.], [0., 0., .1], [.06, 0., -.08],
            [0., -.1, 0.], [.03, .04, .02], [.08, 0., .08], [-.2, 0., 0.],
            [0., 0., -.2], [0., .2, 0.], [.06, .08, .001],
        ])
        data = SimpleNamespace(
            root_lin_vel_w=torch.tensor([[5., 0., 0.]]).repeat(len(commands), 1),
            root_ang_vel_w=torch.tensor([[0., 0., -4.]]).repeat(len(commands), 1),
        )
        data.root_lin_vel_w[1] = torch.tensor([3., 4., 1.])
        data.root_lin_vel_w[2] = torch.tensor([0., -5., -1.])
        env = SimpleNamespace(scene={"robot": robot(data)}, deviation=torch.full((len(commands),), .25),
                              command_manager=SimpleNamespace(get_command=lambda name: commands))
        standing = torch.tensor([True] * 6 + [False] * 5)
        torch.testing.assert_close(rewards["stop_motion"](env), 9. * standing)
        torch.testing.assert_close(rewards["stand_still"](env, "base_velocity"), .25 * standing)

    def test_tracking_rewards_target_rest_within_the_command_radius(self):
        linear_terms = ("track_lin_vel_xy_exp", "track_lin_vel_xy_yaw_frame_exp")
        yaw_terms = ("track_ang_vel_z_exp", "track_ang_vel_z_world_exp")
        # All base orientations in this test are the identity.
        rewards = load_reward_terms(
            "_velocity_tracking_target", *linear_terms, *yaw_terms,
            yaw_quat=lambda quat: quat, quat_apply_inverse=lambda quat, vec: vec,
        )
        commands = torch.tensor([
            [0., 0., 0.], [0., 0., .1], [-.1, 0., 0.], [.06, 0., -.08], [0., -.1, 0.],
            [.03, .04, .02], [.08, 0., .08], [.06, .08, .001], [-.10001, 0., 0.], [0., 0., -.10001],
        ])
        original = commands.clone()
        target = commands.clone()
        target[:6] = 0.
        measured = commands.clone()
        measured[::2] = 0.
        data = SimpleNamespace(
            root_quat_w=torch.tensor([[1., 0., 0., 0.]]).repeat(len(commands), 1),
            root_lin_vel_b=measured, root_lin_vel_w=measured,
            root_ang_vel_b=measured, root_ang_vel_w=measured,
        )
        env = SimpleNamespace(scene={"robot": robot(data)},
                              command_manager=SimpleNamespace(get_command=lambda name: commands))
        std = .3
        error = ((measured - target) / std).square()
        for name in linear_terms:
            torch.testing.assert_close(rewards[name](env, command_name="base_velocity", std=std),
                                       torch.exp(-error[:, :2].sum(dim=1)))
        for name in yaw_terms:
            torch.testing.assert_close(rewards[name](env, command_name="base_velocity", std=std),
                                       torch.exp(-error[:, 2]))
        torch.testing.assert_close(commands, original)

    def test_grid_endpoints_duplicates_and_origin_exclusion(self):
        coords = list(product((-.4, 0., .4), (-.2, 0., .2))) + [(.4, .2)]
        grid = CommandGridSampler(coords, torch.tensor([1.] * 9 + [3.]), .1)
        query = torch.tensor([[-.4, -.2], [0., 0.], [.06, -.08], [0., .1], [-.1, 0.]])
        saved = query.clone()
        self.assertEqual(grid.sample_clip_ids(query).tolist(), [0, 4, 4, 4, 4])
        torch.testing.assert_close(query, saved)
        # Equal bilinear probabilities. Discard the origin, then split the duplicate corner 1:3.
        ids = grid.sample_clip_ids(torch.tensor([[.2, .1]]).expand(60000, -1))
        self.assertEqual(set(ids.tolist()), {5, 7, 8, 9})
        torch.testing.assert_close(ids.bincount()[[5, 7, 8, 9]] / len(ids),
                                   torch.tensor([1/3, 1/3, 1/12, 1/4]), rtol=0, atol=.009)
        for invalid in ([.41, 0.], [0., -.21], [0., float("nan")], [0., 0., .1]):
            with self.assertRaises(ValueError):
                grid.sample_clip_ids(torch.tensor([invalid]))
        with self.assertRaisesRegex(ValueError, "rectangular"):
            CommandGridSampler(coords[1:], torch.ones(9), .1)
        for invalid in (-1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                CommandGridSampler(coords, torch.ones(10), invalid)

    def test_full_release_heading_and_cruise_window(self):
        cfg = LWFlatCommandAmpRunnerCfg().to_dict()
        expert = CommandAmpExpert(cfg, .02, "cpu")
        self.assertEqual([len(x) for x in expert.grid.axes], [17, 9])
        self.assertEqual(expert.grid.scale, (.8, .35))
        self.assertIsNone(expert.preloaded)
        with self.assertRaises(ValueError):
            expert.sample(8)
        with self.assertRaisesRegex(ValueError, "zero preload"):
            CommandAmpExpert({**cfg, "amp_num_preload_transitions": 1}, .02, "cpu")
        files = sorted(Path(cfg["amp_motion_files"][0]).parent.glob("motion_*.txt"))
        self.assertEqual(len(files), 153)
        for i, path in enumerate(files):
            segment, wrap = motion_segment(json.loads(path.read_bytes()), .02, conditioned=True)
            self.assertFalse(wrap)
            first, count = expert.starts[i].item(), expert.counts[i].item()
            self.assertEqual(count + 10, len(segment))
            torch.testing.assert_close(expert.frames[first:first + len(segment)], torch.from_numpy(segment))
        query = torch.tensor([[0., 0.], [.8, .35], [-.8, -.35]])
        clips = expert.grid.sample_clip_ids(query)
        for starts in (expert.starts[clips], expert.starts[clips] + expert.counts[clips] - 1):
            with patch.object(expert, "window_starts", return_value=starts):
                sample = expert.sample_for_commands(query)
            self.assertEqual(sample.shape, (3, 280))
            torch.testing.assert_close(sample.view(3, 10, 28), expert.frames[starts[:, None] + torch.arange(1, 11)])
        self.assertEqual(expert.phases[clips].tolist(), [1, 40, 40])
        repeated = clips[1].expand(100000)
        offsets = expert.window_starts(repeated) - expert.starts[repeated]
        self.assertEqual(len(offsets.unique()), expert.counts[clips[1]].item())
        freq = (offsets % 40).bincount().float()
        self.assertLess((freq / freq.mean() - 1).abs().max(), .1)

    def test_replay_keeps_labels_after_wrap_and_oversized_insert(self):
        replay = AmpReplay(5, 1, 1, 3, "cpu", conditioned=True)
        frames = torch.arange(5.).unsqueeze(1)
        ready = torch.ones(5, dtype=torch.bool)
        for n in (1, 5, 2):
            frames = frames + 5
            replay.advance(frames, ~ready, None, command=torch.cat([frames, -frames], 1),
                           reward_mask=ready, replay_mask=torch.arange(5) < n)
        self.assertCountEqual(replay.windows.flatten().tolist(), [14., 15., 16.])
        windows, labels = replay.sample_batch(128)
        torch.testing.assert_close(labels, torch.cat((windows, -windows), 1))

    @torch.inference_mode()
    def test_pre_action_condition_switch_and_terminal(self):
        runner, obs = build(command=True)
        alg = runner.alg
        alg.train_mode()
        disc = alg.discriminator
        self.assertEqual(disc.trunk[0].in_features, 282)
        raw = obs["amp_command"][:, (0, 2)].clone()
        cond = disc.condition(torch.ones(4, 280), raw)
        torch.testing.assert_close(cond[:, -2:], raw / torch.tensor([.8, .35]))
        torch.testing.assert_close(cond[:, :-2], torch.ones(4, 280))
        with self.assertRaises(ValueError):
            disc.condition(torch.ones(4, 280), None)
        for t in range(22):
            alg.act(obs)
            before = obs["amp_command"][:, (0, 2)].clone()
            if t == 10:
                obs["amp_command"][1, 0] = -.5
            done = torch.tensor([t == 10, False, False, False])
            terminal = torch.full_like(obs["amp"], 4.)
            obs["amp"].fill_(float(t))
            extras = {"time_outs": done, "final_obs": {"amp": terminal}}
            info = alg.process_env_step(obs, torch.ones(4), done, extras)
            valid = info["AMP/valid_windows"].bool()
            self.assertEqual(valid.tolist(), [t in (10, 21), *([t >= 10] * 3)])
            mixed = .3 + .7 * info["AMP/style_reward"]
            torch.testing.assert_close(info["Training/mean_reward"], mixed)
            torch.testing.assert_close(alg.step_command, before)
            if t == 10:
                torch.testing.assert_close(alg.replay.commands[:4], raw)
                torch.testing.assert_close(alg.replay.windows[0, -28:], terminal[0])
                self.assertEqual(alg.command_steps.tolist(), [0, 11, 11, 11])
            if 11 <= t <= 20:
                self.assertEqual(alg.replay.size, 4 + 2 * (t - 10))
                self.assertEqual(alg.replay.history[1, 0, 0], t - 9)
        self.assertEqual(alg.replay.size, 28)
        torch.testing.assert_close(alg.replay.commands[24:28], before)
        self.assertFalse(alg.optimizer.state or alg.disc_optimizer.state)

    def test_invalid_commands_and_rsi_guard(self):
        runner, obs = build(command=True, rsi=.5)
        with self.assertRaisesRegex(NotImplementedError, "amp_rsi_probability"):
            runner.alg.train_mode()
        self.assertIsNone(runner.alg.expert)
        runner, obs = build(command=True)
        for row in ([.5, .1, 0.], [.81, 0., 0.], [0., 0., float("nan")]):
            obs["amp_command"][0] = torch.tensor(row)
            with self.assertRaises(ValueError):
                runner.alg.act(obs)
            self.assertFalse(runner.alg.episode_steps.any())


if __name__ == "__main__":
    unittest.main()
