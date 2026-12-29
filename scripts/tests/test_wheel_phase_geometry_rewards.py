"""Check LW wheel geometry in the robot and world frames without running physics."""

import copy
import inspect
import math
import unittest
from types import SimpleNamespace

import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab_tasks.utils import resolve_task_config

from robot_lab.tasks.manager_based.beyondmimic.mdp.rewards import (
    wheel_phase_feet_distance_penalize,
    wheel_phase_leg_symmetry,
    wheel_phase_same_feet_x_position,
)
from robot_lab.tasks.manager_based.beyondmimic.tracking_env_cfg import RewardsCfg

WHEELS = ["right_wheel_link", "left_wheel_link"]
BODY_NAMES = ["base_link", "left_wheel_link", "right_foot_link", "left_foot_link", "right_wheel_link"]
TERMS = {
    "leg_symmetry": wheel_phase_leg_symmetry,
    "feet_distance_penalize": wheel_phase_feet_distance_penalize,
}


def make_env(count=4):
    root = torch.zeros(count, 13, dtype=torch.float64)
    root[:, 6] = 1.0  # Isaac Lab 3.1 stores quaternions as (x, y, z, w).
    data = SimpleNamespace(
        body_link_pos_w=torch.zeros(count, len(BODY_NAMES), 3, dtype=torch.float64),
        root_link_state_w=root,
        root_link_quat_w=root[:, 3:7],
    )
    # Non-wheel links have a deliberately incompatible spacing.
    data.body_link_pos_w[:, 2, 1] = -5.
    data.body_link_pos_w[:, 3, 1] = 5.

    def find_bodies(names):
        return [i for i, name in enumerate(BODY_NAMES) if name in names], [n for n in BODY_NAMES if n in names]

    views = SimpleNamespace(**{name: SimpleNamespace(torch=tensor) for name, tensor in vars(data).items()})
    asset = SimpleNamespace(data=views, find_bodies=find_bodies)
    command = SimpleNamespace(time_steps=torch.zeros(count, dtype=torch.long),
                              motion=SimpleNamespace(fps=torch.tensor(50.)))
    env = SimpleNamespace(
        scene={"robot": asset},
        command_manager=SimpleNamespace(get_term={"motion": command}.__getitem__),
        episode_length_buf=torch.arange(count) * 100,
    )
    cfg = SceneEntityCfg("robot", body_names=WHEELS.copy(), body_ids=[4, 1], preserve_order=True)
    data.body_link_pos_w[:, 4, 1] = -0.258
    data.body_link_pos_w[:, 1, 1] = 0.258
    return env, data, command, cfg


def reward(env, cfg, name, **overrides):
    params = {"std": 0.05} if name == "leg_symmetry" else {
        "min_feet_distance": 0.496, "max_feet_distance": 0.536,
    }
    return TERMS[name](
        env, **{"command_name": "motion", "asset_cfg": cfg, "start_time_s": 0.,
                "end_time_s": 1.25, "ramp_time_s": 0., **params, **overrides},
    )


class WheelGeometryTests(unittest.TestCase):
    def setUp(self):
        self.env, self.data, self.command, self.cfg = make_env()

    def test_distance_band_bounds_and_linear_violations(self):
        d = torch.tensor([0.496, 0.536, 0.444, 0.55], dtype=torch.float64)
        self.data.body_link_pos_w[:, 4, 1] = -d / 2
        self.data.body_link_pos_w[:, 1, 1] = d / 2
        torch.testing.assert_close(
            reward(self.env, self.cfg, "feet_distance_penalize"),
            torch.tensor([0., 0., 0.052, 0.014], dtype=torch.float64), atol=1e-12, rtol=1e-12,
        )

    def test_symmetry_uses_base_lateral_distance_with_meter_scale(self):
        self.data.body_link_pos_w[:, 1, 1] += torch.tensor([0., 0.02, 0.05, 0.1])
        expected = torch.tensor([1., math.exp(-0.16), math.exp(-1), math.exp(-4)], dtype=torch.float64)
        torch.testing.assert_close(reward(self.env, self.cfg, "leg_symmetry"), expected)

    def test_symmetric_inward_motion_keeps_symmetry_but_is_penalized_for_distance(self):
        self.data.body_link_pos_w[:, 4, 1] = -0.222
        self.data.body_link_pos_w[:, 1, 1] = 0.222
        torch.testing.assert_close(reward(self.env, self.cfg, "leg_symmetry"), torch.ones(4, dtype=torch.float64))
        torch.testing.assert_close(reward(self.env, self.cfg, "feet_distance_penalize"),
                                   torch.full((4,), 0.052, dtype=torch.float64))

    def test_distance_preserves_world_xy_definition_and_clipping(self):
        self.data.body_link_pos_w[:, 4] = 0.
        self.data.body_link_pos_w[:, 1] = torch.tensor([0.4, 0.3, 10.])
        torch.testing.assert_close(reward(self.env, self.cfg, "feet_distance_penalize"),
                                   torch.zeros(4, dtype=torch.float64))
        self.data.body_link_pos_w[:, 1, 0] = 3.
        torch.testing.assert_close(reward(self.env, self.cfg, "feet_distance_penalize"),
                                   torch.ones(4, dtype=torch.float64))

    def test_translation_and_yaw_do_not_change_either_geometry_value(self):
        self.data.body_link_pos_w[:, 1, 1] = 0.23
        before = {n: reward(self.env, self.cfg, n) for n in TERMS}
        pos = self.data.body_link_pos_w.clone()
        shift = torch.tensor([2., -3., 4.], dtype=torch.float64)
        self.data.body_link_pos_w[:, :, 0] = -pos[:, :, 1] + shift[0]
        self.data.body_link_pos_w[:, :, 1] = pos[:, :, 0] + shift[1]
        self.data.body_link_pos_w[:, :, 2] = pos[:, :, 2] + shift[2]
        self.data.root_link_state_w[:, :3] = shift
        self.data.root_link_quat_w[:] = torch.tensor([0., 0., math.sqrt(0.5), math.sqrt(0.5)], dtype=torch.float64)
        for name in TERMS:
            torch.testing.assert_close(reward(self.env, self.cfg, name), before[name])

    def test_roll_changes_horizontal_distance_but_not_base_frame_symmetry(self):
        angle = math.pi / 3
        for index, y in ((4, -0.258), (1, 0.258)):
            self.data.body_link_pos_w[:, index, 1] = math.cos(angle) * y + math.sin(angle) * 0.5
            self.data.body_link_pos_w[:, index, 2] = math.sin(angle) * y - math.cos(angle) * 0.5
        quat = self.data.root_link_quat_w
        quat[:] = quat.new_tensor([math.sin(angle / 2), 0., 0., math.cos(angle / 2)])
        torch.testing.assert_close(reward(self.env, self.cfg, "leg_symmetry"), torch.ones(4, dtype=torch.float64))
        torch.testing.assert_close(reward(self.env, self.cfg, "feet_distance_penalize"),
                                   torch.full((4,), 0.238, dtype=torch.float64))

    def test_reference_frame_window_and_reset_are_independent_of_episode_age_or_contact(self):
        self.data.body_link_pos_w[:, 4, 1] = -0.22
        self.data.body_link_pos_w[:, 1, 1] = 0.22
        self.command.time_steps[:] = torch.tensor([0, 62, 63, 100])
        # No contact sensor is present: unloading cannot switch these terms off.
        for name, value in (("leg_symmetry", 1.), ("feet_distance_penalize", 0.056)):
            torch.testing.assert_close(reward(self.env, self.cfg, name),
                                       torch.tensor([value, value, 0., 0.], dtype=torch.float64))
        self.command.time_steps[2] = 0
        self.env.episode_length_buf[:] = 10000
        torch.testing.assert_close(reward(self.env, self.cfg, "feet_distance_penalize"),
                                   torch.tensor([0.056, 0.056, 0.056, 0.], dtype=torch.float64))

    def test_nonzero_start_and_exact_end_at_another_fps(self):
        self.command.motion.fps = torch.tensor(100.)
        self.command.time_steps[:] = torch.tensor([24, 25, 124, 125])
        torch.testing.assert_close(reward(self.env, self.cfg, "leg_symmetry", start_time_s=0.25),
                                   torch.tensor([0., 1., 1., 0.], dtype=torch.float64))

    def test_reversing_pair_order_does_not_change_geometry(self):
        before = {n: reward(self.env, self.cfg, n) for n in TERMS}
        self.cfg.body_names.reverse()
        self.cfg.body_ids.reverse()
        for name in TERMS:
            torch.testing.assert_close(reward(self.env, self.cfg, name), before[name])

    def test_invalid_scales_distance_bounds_selection_and_window_fail(self):
        for std in (0., -1., math.nan, math.inf):
            with self.subTest(std=std), self.assertRaises(ValueError):
                reward(self.env, self.cfg, "leg_symmetry", std=std)
        for low, high in ((0., 0.5), (-1., 0.5), (0.5, 0.5), (0.6, 0.5),
                          (math.nan, 0.5), (0.5, math.inf)):
            with self.subTest(bounds=(low, high)), self.assertRaises(ValueError):
                reward(self.env, self.cfg, "feet_distance_penalize", min_feet_distance=low, max_feet_distance=high)
        for name in TERMS:
            for names, ids in ((["right_foot_link", "left_foot_link"], [2, 3]),
                               (WHEELS, [4]), ([WHEELS[0], WHEELS[0]], [4, 4]),
                               (".*_wheel_link", [4, 1])):
                cfg = SceneEntityCfg("robot", body_names=names, body_ids=ids)
                with self.subTest(term=name, bodies=names, ids=ids), self.assertRaises(ValueError):
                    reward(self.env, cfg, name)
            for overrides in ({"start_time_s": -1.}, {"end_time_s": 0.},
                              {"ramp_time_s": -1.}, {"end_time_s": math.inf}):
                with self.subTest(term=name, overrides=overrides), self.assertRaises(ValueError):
                    reward(self.env, self.cfg, name, **overrides)

    def test_calls_do_not_mutate_feedback_config_or_reference_progress(self):
        before = {k: v.clone() for k, v in vars(self.data).items()}
        frames = self.command.time_steps.clone()
        config = copy.deepcopy(vars(self.cfg))
        for name in TERMS:
            reward(self.env, self.cfg, name)
        for key, value in before.items():
            torch.testing.assert_close(getattr(self.data, key), value)
        torch.testing.assert_close(self.command.time_steps, frames)
        self.assertEqual(vars(self.cfg), config)


class WheelGeometryConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rewards = {}
        for mode in ("leg", "wheel"):
            task = f"RobotLab-Isaac-BeyondMimic-Flat-LW-{mode}-v0"
            cfg, _ = resolve_task_config(task, None, overrides=[])
            cls.rewards[mode] = cfg.rewards

    def test_disabled_geometry_still_has_valid_parameters(self):
        for mode, rewards in {"shared": RewardsCfg(), **self.rewards}.items():
            for name, function in TERMS.items():
                with self.subTest(mode=mode, term=name):
                    term = getattr(rewards, name)
                    self.assertIs(term.func, function)
                    self.assertEqual(term.weight, 0.0)
                    expected = {"command_name": "motion", "start_time_s": 0., "end_time_s": 1.25,
                                "ramp_time_s": 0., **({"std": 0.05} if name == "leg_symmetry" else {
                                    "min_feet_distance": 0.496, "max_feet_distance": 0.536})}
                    self.assertEqual({k: v for k, v in term.params.items() if k != "asset_cfg"}, expected)
                    asset = term.params["asset_cfg"]
                    self.assertEqual(asset.name, "robot")
                    self.assertEqual(asset.body_names, WHEELS)
                    self.assertTrue(asset.preserve_order)
                    inspect.signature(term.func).bind(None, **term.params)

    def test_active_fore_aft_penalty_follows_each_reference_window(self):
        env, data, command, asset = make_env()
        # After a 90 degree yaw, the base X axis points along world Y.
        data.root_link_quat_w[:] = torch.tensor([0., 0., math.sqrt(.5), math.sqrt(.5)], dtype=torch.float64)
        data.body_link_pos_w[:, 4, :2] = torch.tensor([0.258, 0.0])
        data.body_link_pos_w[:, 1, :2] = torch.tensor([-0.258, 0.1])
        # At 50 Hz leg-to-wheel ramps in from 1.65 s over 0.2 s. Wheel-to-leg stops at 1.25 s.
        for mode, window, frames, expected in (
            ("leg", (1.65, None, 0.2), [82, 83, 88, 93], [0., -0.00725, -0.57475, -1.]),
            ("wheel", (0., 1.25, 0.), [0, 62, 63, 100], [-1., -1., 0., 0.]),
        ):
            with self.subTest(mode=mode):
                term = self.rewards[mode].same_foot_x_position
                self.assertIs(term.func, wheel_phase_same_feet_x_position)
                self.assertEqual(term.weight, -10.0)
                params = term.params
                self.assertEqual((params["start_time_s"], params.get("end_time_s"), params["ramp_time_s"]), window)
                self.assertEqual(params["asset_cfg"].name, asset.name)
                self.assertEqual(params["asset_cfg"].body_names, WHEELS)
                command.time_steps[:] = torch.tensor(frames)
                values = term.func(env, **{**params, "asset_cfg": asset})
                torch.testing.assert_close(term.weight * values, torch.tensor(expected, dtype=torch.float64),
                                           atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
