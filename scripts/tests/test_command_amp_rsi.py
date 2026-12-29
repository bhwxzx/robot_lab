# SPDX-License-Identifier: BSD-3-Clause
"""CPU reference state, terrain and partial reset checks with the local LW data."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from isaaclab.utils import math as math_utils

import robot_lab.tasks  # noqa: F401
from robot_lab.rl.amp_data import phase_offsets
from robot_lab.rl.amp_rsi_data import AmpReferenceStates, _checked_bytes, rsi_settings
from robot_lab.rl.command_amp_data import CommandAmpExpert
from robot_lab.tasks.manager_based.locomotion.velocity.config.LW.LW_Leg.agents.rsl_rl_amp_cfg import (
    LWFlatCommandAmpRunnerCfg,
)
from robot_lab.tasks.manager_based.locomotion.velocity.mdp import amp_rsi as rsi


def sample(commands):
    n = len(commands)
    return {
        "root_pos": torch.tensor([[2., 3., .68]]).repeat(n, 1),
        "root_quat": torch.tensor([[0., 0., 0., 1.]]).repeat(n, 1),
        "root_lin_vel": torch.tensor([[.4, 0., .01]]).repeat(n, 1),
        "root_ang_vel": torch.tensor([[0., .1, -.2]]).repeat(n, 1),
        "joint_pos": torch.arange(8).float().repeat(n, 1) / 10,
        "joint_vel": torch.full((n, 8), -.3),
        "foot_pos": torch.tensor([[[2., 3.2, -.002], [2., 2.8, .08]]]).repeat(n, 1, 1),
        "foot_quat": torch.tensor([[[0., 0., 0., 1.]]]).repeat(n, 2, 1),
        "foot_contact": torch.tensor([[True, False]]).repeat(n, 1),
    }


SOLES = [SimpleNamespace(vertices=torch.tensor([[0., 0., 0.], [.1, 0., 0.]]), round_shapes=[]) for _ in range(2)]


def flat(points):
    return torch.zeros_like(points[..., 2])


def make_env():
    n = 5
    legs = [1, 0, 3, 2, 5, 4, 8, 6]
    wheels = [9, 7]
    data = SimpleNamespace(
        root_link_pose_w=SimpleNamespace(torch=torch.tensor([[7., -2., .72, 0., 0., 0., 1.]]).repeat(n, 1)),
        default_joint_pos=SimpleNamespace(torch=torch.zeros(n, 10)),
        default_joint_vel=SimpleNamespace(torch=torch.zeros(n, 10)),
    )
    data.default_joint_pos.torch[:, legs] = .04
    robot = Mock(data=data)
    terms = {}
    for name, ids, scale in [("joint_pos", legs, .25), ("joint_vel", wheels, 1.)]:
        terms[name] = SimpleNamespace(
            action_dim=len(ids), cfg=SimpleNamespace(scale=scale),
            raw_actions=torch.zeros(n, len(ids)), processed_actions=torch.zeros(n, len(ids)),
        )
    actions = SimpleNamespace(
        action=torch.zeros(n, 10), prev_action=torch.zeros(n, 10), active_terms=list(terms), get_term=terms.get,
    )
    command = SimpleNamespace(
        is_standing_env=torch.tensor([False, False, True, False, False]),
        command=torch.tensor([[.8, 0., 0.], [.35, 0., .2], [.4, 0., .2], [.1, 0., 0.], [0., 0., -.25]]),
    )
    env = SimpleNamespace(
        num_envs=n, device="cpu", step_dt=.02, common_step_counter=0, extras={"log": {}},
        scene=SimpleNamespace(env_origins=torch.zeros(n, 3)), sim=Mock(), action_manager=actions,
        termination_manager=SimpleNamespace(terminated=torch.zeros(n, dtype=torch.bool),
                                            time_outs=torch.zeros(n, dtype=torch.bool)),
    )
    reset = object.__new__(rsi.AmpRsi)
    reset.data = SimpleNamespace(grid=SimpleNamespace(stand_threshold=.1), sample=Mock(side_effect=sample))
    reset.command, reset.robot, reset.leg_ids = command, robot, legs
    reset.soles, reset.terrain_height = SOLES, flat
    reset.cfg = dict(probability=1., max_resample_attempts=3, ground_clearance=.001,
                     max_support_gap=.01, terrain_step_threshold=.03)
    reset.action_ids = {"joint_pos": legs, "joint_vel": wheels}
    reset.stats = rsi.ResetStatistics(env)
    return env, reset


class ResetTests(unittest.TestCase):
    def test_restore_yaw_world_velocities_and_highest_terrain_corner(self):
        state = sample([0])
        pose = torch.tensor([[7., -2., .72, 0., 0., 1., 1.]])
        pose[:, 3:] /= 2**.5

        def terrain(points):
            return torch.where(points[..., 1] > -1.95, .02, 0.)

        root, dz, valid = rsi.place_reference(state, pose, torch.zeros(1), SOLES, terrain, .001, .01, .03)
        self.assertTrue(valid.item())
        torch.testing.assert_close(dz, torch.tensor([.023]))
        torch.testing.assert_close(root[0, :3], torch.tensor([7., -2., .703]))
        torch.testing.assert_close(root[0, 3:7], pose[0, 3:])
        torch.testing.assert_close(root[0, 7:], torch.tensor([0., .4, .01, -.1, 0., -.2]))

    def test_partial_reset_matches_command_and_writes_only_selected_rows(self):
        env, reset = make_env()
        ids = torch.tensor([4, 3, 2, 1])
        reset.apply(env, ids)
        torch.testing.assert_close(reset.data.sample.call_args.args[0], torch.tensor([[0., -.25], [.35, .2]]))
        torch.testing.assert_close(reset.command.command[2], torch.zeros(3))
        torch.testing.assert_close(reset.command.command[3], torch.tensor([.1, 0., 0.]))
        torch.testing.assert_close(reset.command.command[1], torch.tensor([.35, 0., .2]))
        call = reset.robot.write_joint_position_to_sim_index.call_args
        torch.testing.assert_close(call.kwargs["env_ids"], torch.tensor([4, 1]))
        pos = call.kwargs["position"]
        vel = reset.robot.write_joint_velocity_to_sim_index.call_args.kwargs["velocity"]
        torch.testing.assert_close(pos[:, reset.leg_ids], sample([0, 0])["joint_pos"])
        torch.testing.assert_close(vel[:, reset.leg_ids], torch.full((2, 8), -.3))
        torch.testing.assert_close(vel[:, [7, 9]], torch.zeros(2, 2))
        actions = env.action_manager
        torch.testing.assert_close(actions.action, actions.prev_action)
        torch.testing.assert_close(actions.action[[0, 2, 3]], torch.zeros(3, 10))
        torch.testing.assert_close(actions.action[1, :8], (pos[1, reset.leg_ids] - .04) / .25)
        torch.testing.assert_close(actions.action[1, 8:], torch.zeros(2))
        reset.robot.set_joint_position_target_index.assert_called_once()
        self.assertFalse(env.sim.mock_calls)
        self.assertEqual(env.extras["log"]["RSI/reset_fraction"], .5)

    def test_rejection_misses_and_exhausted_retries_preserve_default(self):
        env, reset = make_env()
        ids = torch.tensor([1, 4])
        reset.terrain_height = lambda p: torch.full_like(p[..., 2], -torch.inf)
        reset.apply(env, ids)
        self.assertEqual(reset.data.sample.call_count, 3)
        reset.robot.write_root_link_pose_to_sim_index.assert_not_called()
        reset.robot.write_joint_position_to_sim_index.assert_not_called()
        self.assertEqual(env.extras["log"]["RSI/fallback_fraction"], 1.)
        state = sample([0])
        state["foot_contact"][:] = True
        _, _, valid = rsi.place_reference(
            state, reset.robot.data.root_link_pose_w.torch[:1], torch.zeros(1), SOLES, flat, .001, .01, .03
        )
        self.assertFalse(valid.item())

    def test_mixed_probability_and_retry_only_rejected_rows(self):
        env, reset = make_env()
        reset.cfg["probability"] = .5
        initial = sample([0, 4])
        initial["foot_contact"][1] = True  # planned double support with the second foot too high
        reset.data.sample.side_effect = [initial, sample([4])]
        with patch.object(torch, "rand", return_value=torch.tensor([.1, .8, .3])):
            reset.apply(env, torch.tensor([0, 1, 4]))
        first, retry = reset.data.sample.call_args_list
        torch.testing.assert_close(first.args[0], torch.tensor([[.8, 0.], [0., -.25]]))
        torch.testing.assert_close(retry.args[0], torch.tensor([[0., -.25]]))
        reset.robot.write_root_link_pose_to_sim_index.assert_called_once()
        written = reset.robot.write_root_link_pose_to_sim_index.call_args.kwargs["env_ids"]
        torch.testing.assert_close(written, torch.tensor([0, 4]))
        self.assertEqual(env.extras["log"]["RSI/fallback_fraction"], 0.)
        self.assertAlmostEqual(env.extras["log"]["RSI/reset_fraction"].item(), 2 / 3)

    def test_no_moving_command_and_early_failure_accounting(self):
        env, reset = make_env()
        reset.apply(env, torch.tensor([2, 3]))
        reset.data.sample.assert_not_called()
        reset.apply(env, torch.tensor([1, 4]))
        env.common_step_counter = 20
        env.termination_manager.terminated[[1, 2]] = True
        env.termination_manager.time_outs[3] = True
        reset.apply(env, torch.tensor([1, 2, 3]))
        env.common_step_counter = 51
        env.termination_manager.terminated[4] = True
        reset.apply(env, torch.tensor([4]))
        self.assertEqual(env.extras["log"]["RSI/early_failure_rate"], .5)
        self.assertEqual(env.extras["log"]["RSI/default_early_failure_rate"], 1.)


class TerrainTests(unittest.TestCase):
    def test_swing_inside_higher_step_and_support_threshold(self):
        state = sample(range(5))
        # Left support already has 1 mm clearance. A right swing above a raised tread
        # needs 0/7/9/9.1/60 mm more lift to clear the higher side.
        state["foot_pos"][:, 0, 2] = .001
        state["foot_pos"][:, 1, 2] = torch.tensor([.09, .074, .072, .0719, .021])
        pose = torch.tensor([[0., 0., .72, 0., 0., 0., 1.]]).repeat(5, 1)
        terrain = lambda p: torch.where(p[..., 1] < 0, .08, 0.)
        _, dz, valid = rsi.place_reference(state, pose, torch.zeros(5), SOLES, terrain, .001, .01, .03)
        torch.testing.assert_close(dz, torch.tensor([0., .007, .009, .0091, .06]))
        self.assertEqual(valid.tolist(), [True, True, True, False, False])

    def test_interior_riser_miss_and_gentle_slope(self):
        # The two hull endpoints see the same floor. The tread between them is higher.
        points = torch.tensor([[[0., 0., .08], [.1, 0., .08]]])
        terrain = lambda p: torch.where((p[..., 0] - .05).abs() < .02, .03, 0.)
        self.assertTrue(torch.equal(terrain(points), torch.zeros(1, 2)))
        self.assertFalse(rsi._foot_gap(points, terrain, .03)[1].item())
        self.assertTrue(rsi._foot_gap(points, lambda p: .3 * p[..., 0], .03)[1].item())

    def test_riser_under_swing_retries_before_writing(self):
        env, reset = make_env()
        reset.terrain_height = lambda p: torch.where((p[..., 0] > 7.04) & (p[..., 1] < -2.), .05, 0.)
        reset.apply(env, torch.tensor([1, 4]))
        self.assertEqual(reset.data.sample.call_count, 3)
        reset.robot.write_root_link_pose_to_sim_index.assert_not_called()
        self.assertEqual(env.extras["log"]["RSI/fallback_fraction"], 1.)

    def test_invalid_settings(self):
        agent = LWFlatCommandAmpRunnerCfg().to_dict()
        for key, value in (("probability", 2.), ("ground_clearance", -.001), ("max_support_gap", .0001),
                           ("max_resample_attempts", 0), ("terrain_step_threshold", float("nan"))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                rsi_settings({**agent, "amp_rsi_" + key: value})


class PairedDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        agent = LWFlatCommandAmpRunnerCfg().to_dict()
        cls.cfg = rsi_settings(agent)
        cls.data = AmpReferenceStates(cls.cfg, .02, "cpu")
        cls.amp = CommandAmpExpert(agent, .02, "cpu")

    def test_exact_cruise_and_source_alignment(self):
        db, amp = self.data, self.amp
        torch.testing.assert_close(db.starts, amp.starts)
        torch.testing.assert_close(db.lengths, amp.counts + 10)
        self.assertEqual(db.lengths[db.phases == 40].sum(), 41280)
        self.assertEqual(db.lengths[db.phases == 1].sum(), 41)
        x = db.states
        q = x["root_quat"]
        heading = math_utils.yaw_quat(q)
        nominal = torch.tensor([0., 0., -.4363, .4363, -2.234, 2.234, -.4712, .4712])
        rel_feet = math_utils.quat_apply_inverse(
            q[:, None].expand(-1, 2, -1), x["foot_pos"] - x["root_pos"][:, None],
        )
        restored = torch.cat((
            math_utils.quat_apply_inverse(heading, x["root_lin_vel"]),
            math_utils.quat_apply_inverse(heading, x["root_ang_vel"]),
            x["joint_pos"] - nominal, x["joint_vel"], rel_feet.flatten(1),
        ), dim=1)
        torch.testing.assert_close(restored, amp.frames, rtol=0, atol=1e-5)

    def test_real_swing_over_step_edge(self):
        from pxr import Usd, UsdGeom

        from robot_lab.assets.LW import LW_USD_PATH, lw_body_prims
        from robot_lab.tasks.manager_based.locomotion.velocity.mdp.foot_rewards import _Sole

        stage = Usd.Stage.Open(str(LW_USD_PATH))
        links = lw_body_prims(stage.GetDefaultPrim())
        cache = UsdGeom.XformCache()
        soles = [_Sole(links[name], cache, "cpu") for name in self.data.foot_names]
        # Frame 125 is five frames into cruise. On the narrow platform the right toe crosses
        # the 8 cm riser at y=-0.75 while the left foot remains on the lower tread.
        start = int(self.data.starts[self.amp.commands.index((.4, 0.))]) + 5
        frame = {k: v[start:start + 1] for k, v in self.data.states.items()}
        self.assertEqual(frame["foot_contact"].tolist(), [[True, False]])
        pose = torch.tensor([[0., -.48, .72, 0., 0., 0., 1.]])
        args = (frame, pose, torch.zeros(1), soles)
        cfg = self.cfg
        limits = (cfg["ground_clearance"], cfg["max_support_gap"], cfg["terrain_step_threshold"])
        _, floor_shift, good = rsi.place_reference(*args, flat, *limits)
        self.assertTrue(good.item())

        def step(points):
            return torch.where(points[..., 1] < -.75, .08, 0.)

        _, step_shift, valid = rsi.place_reference(*args, step, *limits)
        self.assertFalse(valid.item())
        self.assertAlmostEqual((step_shift - floor_shift).item(), .06028, places=4)

    def test_clip_probabilities_match_and_reset_includes_last_frame(self):
        query = torch.tensor([[.35, .2], [0., -.35], [-.8, 0.], [.05, .05]]).repeat(500, 1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(12)
            expected = self.amp.grid.sample_clip_ids(query)
            torch.manual_seed(12)
            torch.testing.assert_close(self.data.grid.sample_clip_ids(query), expected)
            offsets = phase_offsets(torch.full((40000,), 200), torch.full((40000,), 40))
        self.assertEqual(offsets.max(), 199)
        self.assertTrue(torch.all((torch.bincount(offsets % 40) - 1000).abs() < 150))

    def test_reject_incompatible_package(self):
        with self.assertRaisesRegex(ValueError, "version"):
            AmpReferenceStates({**self.cfg, "dataset_version": "other"}, .02, "cpu")
        with self.assertRaisesRegex(ValueError, "timestep"):
            AmpReferenceStates(self.cfg, .01, "cpu")
        with self.assertRaisesRegex(ValueError, "checksum"):
            _checked_bytes(Path(self.cfg["package"]) / "manifest.json", "0" * 64)


if __name__ == "__main__":
    unittest.main()
