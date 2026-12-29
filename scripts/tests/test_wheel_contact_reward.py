"""Test both LW wheel-support windows with CPU tensor views and registered task settings."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab_tasks.utils import resolve_task_config

from robot_lab.tasks.manager_based.beyondmimic.mdp.rewards import wheel_contact_continuous
from robot_lab.tasks.manager_based.beyondmimic.tracking_env_cfg import RewardsCfg

BODY_NAMES = ["base_link", "left_wheel_link", "right_foot_link", "left_foot_link", "right_wheel_link"]


class WheelContactRewardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.terms = {}
        for mode in ("leg", "wheel"):
            task = f"RobotLab-Isaac-BeyondMimic-Flat-LW-{mode}-v0"
            cfg, _ = resolve_task_config(task, None, overrides=[])
            cls.terms[mode] = cfg.rewards.wheel_contact_continuous

    def setUp(self):
        names = self.terms["leg"].params["sensor_cfg"].body_names
        self.wheel_ids = [BODY_NAMES.index(name) for name in names]
        self.times = torch.zeros(3, len(BODY_NAMES))
        self.forces = torch.zeros(3, len(BODY_NAMES), 3)
        self.sensor_data = SimpleNamespace(
            current_contact_time=SimpleNamespace(torch=self.times),
            net_normal_forces_w=SimpleNamespace(torch=self.forces),
        )
        self.command = SimpleNamespace(time_steps=torch.full((3,), 100), motion=SimpleNamespace(fps=np.array([50.0])))
        self.env = SimpleNamespace(
            command_manager=SimpleNamespace(get_term=lambda name: {"motion": self.command}[name]),
            scene=SimpleNamespace(sensors={"contact_forces": SimpleNamespace(data=self.sensor_data)}),
            episode_length_buf=torch.zeros(3, dtype=torch.long),
        )
        self.set_contact([0.1, 0.1])

    def set_contact(self, times, vertical_forces=60.0):
        self.times[:, self.wheel_ids] = torch.as_tensor(times, dtype=torch.float32)
        self.forces[:, self.wheel_ids, 2] = torch.as_tensor(vertical_forces, dtype=torch.float32)

    def reward(self, mode="leg", **overrides):
        term = self.terms[mode]
        sensor = term.params["sensor_cfg"]
        ids = [BODY_NAMES.index(name) for name in sensor.body_names]
        params = {**term.params, "sensor_cfg": SceneEntityCfg(sensor.name, body_ids=ids)}
        return term.func(self.env, **{**params, **overrides})

    def test_shared_term_disabled_and_lw_overrides_preserve_shared_defaults(self):
        shared = RewardsCfg().wheel_contact_continuous
        self.assertIs(shared.func, wheel_contact_continuous)
        self.assertEqual(shared.weight, 0.0)
        self.assertEqual(shared.params["sensor_cfg"].name, "contact_forces")
        self.assertIsNone(shared.params["sensor_cfg"].body_names)
        for mode, term in self.terms.items():
            with self.subTest(mode=mode):
                self.assertIs(term.func, wheel_contact_continuous)
                self.assertEqual(term.weight, 0.5)
                self.assertIsNot(term.params, shared.params)
                self.assertIsNot(term.params["sensor_cfg"], shared.params["sensor_cfg"])
                self.assertEqual(term.params["sensor_cfg"].body_names, ["right_wheel_link", "left_wheel_link"])
                self.assertEqual(term.params["min_contact_force"], 10.0)
                self.assertEqual(term.params["stable_contact_time"], 0.1)
                self.assertEqual(term.params["start_time_s"], 1.65 if mode == "leg" else 0.0)
                self.assertEqual(term.params.get("end_time_s"), None if mode == "leg" else 1.25)
        self.assertEqual(self.terms["wheel"].params["ramp_time_s"], 0.0)

    def test_wheel_to_leg_support_ends_at_reference_boundary(self):
        self.env.episode_length_buf.fill_(10000)
        self.command.time_steps[:] = torch.tensor([0, 62, 63])
        torch.testing.assert_close(self.reward("wheel"), torch.tensor([1., 1., 0.]))
        self.command.motion.fps = np.array([60.0])
        self.command.time_steps[:] = torch.tensor([74, 75, 76])
        torch.testing.assert_close(self.reward("wheel"), torch.tensor([1., 0., 0.]))

    def test_config_selects_sensor_wheels_and_uses_resolved_body_indices(self):
        self.assertEqual(self.wheel_ids, [4, 1])
        # Other bodies must not contribute to the support reward.
        self.forces[:, [0, 2, 3], 2] = 1000.0
        self.times[:, [0, 2, 3]] = 10.0
        self.set_contact([0.1, 0.0], [60.0, 0.0])
        torch.testing.assert_close(self.reward(), torch.zeros(3))

    def test_reference_phase_boundary_independent_of_episode_age(self):
        self.command.time_steps[:] = torch.tensor([82, 83, 84])
        self.env.episode_length_buf[:] = torch.tensor([10000, 0, 1])
        torch.testing.assert_close(self.reward(), torch.tensor([0.0, 1.0, 1.0]))

    def test_phase_uses_reference_fps_and_rounds_start_frame_up(self):
        self.command.motion.fps = np.array([60.0])
        self.command.time_steps[:] = torch.tensor([98, 99, 100])
        torch.testing.assert_close(self.reward(), torch.tensor([0.0, 1.0, 1.0]))
        self.command.motion.fps = np.array([50.0])
        self.command.time_steps[:] = torch.tensor([82, 83, 84])
        torch.testing.assert_close(self.reward(start_time_s=1.661), torch.tensor([0.0, 0.0, 1.0]))

    def test_airborne_and_pre_phase_contacts_earn_zero(self):
        self.command.time_steps.fill_(75)
        self.set_contact([1.0, 1.0], 1000.0)
        torch.testing.assert_close(self.reward(), torch.zeros(3))
        self.command.time_steps.fill_(100)
        self.set_contact([0.0, 0.0], 0.0)
        torch.testing.assert_close(self.reward(), torch.zeros(3))

    def test_shorter_contact_duration_ramps_and_saturates(self):
        self.set_contact([[0.005, 0.2], [0.05, 0.09], [0.2, 0.1]])
        torch.testing.assert_close(self.reward(), torch.tensor([0.05, 0.5, 1.0]))

    def test_alternating_single_wheel_support_earns_zero(self):
        # Nonzero cached timers must never override the current force gate.
        self.set_contact([1.0, 1.0], [[60.0, 0.0], [0.0, 60.0], [60.0, 60.0]])
        torch.testing.assert_close(self.reward(), torch.tensor([0.0, 0.0, 1.0]))
        self.set_contact([1.0, 1.0], [[0.0, 60.0], [60.0, 0.0], [60.0, 60.0]])
        torch.testing.assert_close(self.reward(), torch.tensor([0.0, 0.0, 1.0]))

    def test_only_positive_vertical_support_above_threshold_counts(self):
        self.set_contact([1.0, 1.0], [[10.0, 60.0], [-60.0, 60.0], [10.01, 10.01]])
        self.forces[:, self.wheel_ids, 0] = 1000.0
        torch.testing.assert_close(self.reward(), torch.tensor([0.0, 0.0, 1.0]))

    def test_large_force_does_not_increase_reward_or_bypass_duration(self):
        self.set_contact([0.005, 0.005], 60.0)
        short_reward = self.reward()
        self.set_contact([0.005, 0.005], 3000.0)
        torch.testing.assert_close(self.reward(), short_reward)
        torch.testing.assert_close(short_reward, torch.full((3,), 0.05))
        self.set_contact([5.0, 5.0], 3000.0)
        torch.testing.assert_close(self.reward(), torch.ones(3))

    def test_contact_loss_and_recontact_restart_ramp(self):
        torch.testing.assert_close(self.reward(), torch.ones(3))
        # Sensor timers clear on loss of contact, at physics-step resolution.
        self.set_contact([0.0, 0.2], [0.0, 60.0])
        torch.testing.assert_close(self.reward(), torch.zeros(3))
        self.set_contact([0.005, 0.205])
        torch.testing.assert_close(self.reward(), torch.full((3,), 0.05))

    def test_partial_sensor_reset_and_calls_do_not_leak_or_mutate_state(self):
        self.times[1] = 0.0
        self.forces[1] = 0.0
        before_time = self.times.clone()
        before_force = self.forces.clone()
        before_frames = self.command.time_steps.clone()
        for _ in range(3):
            torch.testing.assert_close(self.reward(), torch.tensor([1.0, 0.0, 1.0]))
        torch.testing.assert_close(self.times, before_time, rtol=0, atol=0)
        torch.testing.assert_close(self.forces, before_force, rtol=0, atol=0)
        torch.testing.assert_close(self.command.time_steps, before_frames, rtol=0, atol=0)
        self.times[1, self.wheel_ids] = 0.005
        self.forces[1, self.wheel_ids, 2] = 60.0
        torch.testing.assert_close(self.reward(), torch.tensor([1.0, 0.05, 1.0]))

    def test_invalid_parameters_fail_explicitly(self):
        for overrides in (
            {"start_time_s": -0.1},
            {"min_contact_force": -1.0},
            {"stable_contact_time": 0.0},
            {"stable_contact_time": -0.1},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                self.reward(**overrides)

    def test_missing_timer_or_incorrect_body_selection_fails_explicitly(self):
        with self.assertRaisesRegex(ValueError, "exactly two"):
            self.reward(sensor_cfg=SimpleNamespace(name="contact_forces", body_ids=[4]))
        self.sensor_data.current_contact_time = None
        with self.assertRaisesRegex(RuntimeError, "track_air_time"):
            self.reward()


if __name__ == "__main__":
    unittest.main(verbosity=2)
