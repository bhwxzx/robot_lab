"""CPU contracts for LW reset randomization and velocity limits."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from robot_lab.assets.LW import lw_rated_joint_speeds, make_lw_cfg, reset_lw_actuator_delays
from robot_lab.tasks.manager_based.locomotion.velocity import mdp


if not __package__:
    sys.path.append(str(Path(__file__).resolve().parents[2]))


def wrapped(tensor):
    return SimpleNamespace(torch=tensor)


class DelayEventTests(unittest.TestCase):
    def setUp(self):
        self.robot = SimpleNamespace(
            cfg=make_lw_cfg("wheel"), device="cpu", num_instances=4096, actuators=object()
        )
        self.env = SimpleNamespace(scene={"robot": self.robot}, device="cpu")
        self.delays = {name: torch.full((4096, len(cfg.joint_names_expr)), -1, dtype=torch.int32)
                       for name, cfg in self.robot.cfg.actuators.items()}
        writer = patch("isaaclab.actuators.newton.write_group_parameter", side_effect=self.write)
        self.writer = writer.start()
        self.addCleanup(writer.stop)
        self.fixed = {"legs": 6, "foots": 2, "wheels": 1}

    def write(self, collection, name, component, attr, *, values, env_ids):
        self.assertIs(collection, self.robot.actuators)
        self.assertEqual((component, attr), ("delay", "delay_steps"))
        self.assertEqual(values.dtype, torch.int32)
        self.assertEqual(self.delays[name][env_ids].shape, values.shape)
        self.assertTrue((values == values[:, :1]).all())
        self.delays[name][env_ids] = values

    def test_reproducible_inclusive_sampling(self):
        torch.manual_seed(42)
        mdp.randomize_lw_actuator_delays(self.env, None, "random", self.fixed)
        self.assertEqual(self.writer.call_count, 3)
        snapshot = torch.cat(list(self.delays.values()), dim=1)
        for key, values in self.delays.items():
            cap = self.robot.cfg.actuators[key].max_delay
            self.assertEqual(values.unique().tolist(), list(range(cap + 1)))
        self.assertFalse(torch.equal(self.delays["foots"], self.delays["wheels"]))
        reset_lw_actuator_delays(self.robot)
        self.assertFalse(torch.equal(snapshot, torch.cat(list(self.delays.values()), dim=1)))
        torch.manual_seed(42)
        reset_lw_actuator_delays(self.robot, slice(None))
        torch.testing.assert_close(snapshot, torch.cat(list(self.delays.values()), dim=1))

    def test_partial_switching(self):
        for ids in [slice(0, 4, 2), torch.tensor([2, 0], dtype=torch.int32), torch.tensor([0, 2])]:
            with self.subTest(ids=ids):
                reset_lw_actuator_delays(self.robot, strategy="off")
                state = torch.random.get_rng_state()
                mdp.randomize_lw_actuator_delays(self.env, ids, "fixed", self.fixed)
                for key, values in self.delays.items():
                    self.assertTrue((values[ids] == self.fixed[key]).all())
                    self.assertEqual(torch.count_nonzero(values).item(), 2 * values.shape[1])
                reset_lw_actuator_delays(self.robot, ids, strategy="off")
                self.assertFalse(any(v.any() for v in self.delays.values()))
                self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
                self.assertEqual(self.robot.cfg.actuators["legs"].max_delay, 6)

    def test_empty_and_invalid_requests_do_not_partially_write(self):
        for ids in [slice(2, 2), torch.empty(0, dtype=torch.long)]:
            reset_lw_actuator_delays(self.robot, ids)
        for ids in [torch.tensor([[1]]), torch.tensor([1.0]), torch.tensor([True])]:
            with self.assertRaises(ValueError):
                reset_lw_actuator_delays(self.robot, ids)
        with self.assertRaises(ValueError):
            reset_lw_actuator_delays(self.robot, strategy="unknown")
        for fixed in [None, {}, dict(self.fixed, extra=0)] + [dict(self.fixed, wheels=v) for v in (-1, 4, True, 1.5)]:
            with self.assertRaises(ValueError):
                reset_lw_actuator_delays(self.robot, strategy="fixed", fixed_steps=fixed)
        self.robot.cfg.actuators["wheels"].min_delay = 4
        with self.assertRaises(ValueError):
            reset_lw_actuator_delays(self.robot)
        self.writer.assert_not_called()

    def test_zero_capacity_and_equal_bounds(self):
        self.robot.cfg.actuators["foots"].max_delay = 0
        self.robot.cfg.actuators["wheels"].min_delay = 3
        reset_lw_actuator_delays(self.robot, strategy="off")
        reset_lw_actuator_delays(self.robot)
        self.assertTrue((self.delays["foots"] == -1).all())
        self.assertTrue((self.delays["wheels"] == 3).all())
        self.assertEqual(self.writer.call_count, 4)


class SpeedTests(unittest.TestCase):
    def setUp(self):
        self.robot = SimpleNamespace(cfg=make_lw_cfg("wheel"), data=SimpleNamespace())
        self.env = SimpleNamespace(scene={"robot": self.robot}, device="cpu")
        self.cfg = SimpleNamespace(params={"asset_cfg": SimpleNamespace(name="robot", joint_ids=[8, 9])})
        self.robot.data.soft_joint_vel_limits = wrapped(torch.zeros(4, 10))

    def test_reset_preserves_small_offsets_and_clamps_only_selected_rows(self):
        data = self.robot.data
        data.default_joint_pos = wrapped(torch.zeros(4, 10))
        data.default_joint_vel = wrapped(torch.zeros(4, 10))
        data.soft_joint_pos_limits = wrapped(torch.tensor([-1., 1.]).expand(4, 10, 2))
        self.robot.write_joint_velocity_to_sim_index = Mock()
        self.robot.write_joint_position_to_sim_index = Mock()
        reset = mdp.reset_lw_joints_by_offset(self.cfg, self.env)
        speeds = torch.tensor([20.] * 6 + [10.] * 2 + [33.] * 2)
        self.assertEqual(tuple(speeds.tolist()), lw_rated_joint_speeds(self.robot.cfg))
        for delta in [0.2, -0.3, 80., -80.]:
            ids = torch.tensor([2, 0], dtype=torch.int32)
            reset(self.env, ids, (2., 2.), (delta, delta))
            output = self.robot.write_joint_velocity_to_sim_index.call_args.kwargs
            self.assertIs(output["env_ids"], ids)
            expected = torch.full((2, 10), delta).clamp(-speeds, speeds)
            torch.testing.assert_close(output["velocity"], expected)
            pos = self.robot.write_joint_position_to_sim_index.call_args.kwargs["position"]
            torch.testing.assert_close(pos, torch.ones(2, 10))
        self.assertFalse(data.default_joint_vel.torch.any())

    def test_soft_cost_is_symmetric_saturating_and_read_only(self):
        velocity = torch.full((4, 10), 100.0)
        velocity[:, 8:] = torch.tensor([[33., -33.], [33.5, 30.], [-33.25, 33.5], [50., -44.]])
        before = velocity.clone()
        self.robot.data.joint_vel = wrapped(velocity)
        cost = mdp.lw_joint_vel_limits(self.cfg, self.env)
        result = cost(self.env, 1.0, **self.cfg.params)
        torch.testing.assert_close(result, torch.tensor([0., 0.5, 0.75, 2.]))
        torch.testing.assert_close(result * -2 * 0.02, torch.tensor([0., -0.02, -0.03, -0.08]))
        torch.testing.assert_close(velocity, before)


class WheelResetTests(unittest.TestCase):
    def setUp(self):
        from robot_lab.assets.LW import LW_JOINT_NAMES, LW_WHEEL_DEFAULT_JOINT_POS

        self.nominal = torch.tensor([LW_WHEEL_DEFAULT_JOINT_POS[k] for k in LW_JOINT_NAMES])
        self.defaults = self.nominal.repeat(4, 1)
        self.defaults[2, 0] += 0.01
        self.limits = torch.tensor([-1.5, 1.5]).expand(4, 10, 2).clone()
        data = SimpleNamespace(default_joint_pos=wrapped(self.defaults), default_joint_vel=wrapped(torch.zeros(4, 10)),
                               soft_joint_pos_limits=wrapped(self.limits))
        self.robot = SimpleNamespace(cfg=make_lw_cfg("wheel"), data=data, joint_names=LW_JOINT_NAMES,
                                     write_joint_position_to_sim_index=Mock(), write_joint_velocity_to_sim_index=Mock())
        self.env = SimpleNamespace(scene={"robot": self.robot}, device="cpu")
        cfg = SimpleNamespace(params={"avoid_self_collision": True})
        self.reset = mdp.reset_lw_joints_by_offset(cfg, self.env)

    def test_resample_only_failed_rows_and_write_once(self):
        ids = torch.tensor([2, 0, 3], dtype=torch.int32)
        original = self.defaults.clone()
        first = torch.zeros(3, 10)
        first[:, 8] = 0.1
        first[1:, 0] = 0.2
        second = torch.zeros(2, 10)
        second[1, 0] = 0.2
        self.limits[2, 8, 1] = 0.05
        self.reset.clearance = lambda q: torch.where(q[:, 0] > 0.1, 0.0, 0.001)
        with patch.object(mdp.events.math_utils, "sample_uniform",
                          side_effect=[first, second, torch.full((3, 10), 0.3)]) as draw:
            self.reset(self.env, ids, (-0.2, 0.2), (-0.3, 0.3), True, 0.001, 2)
        self.assertEqual([tuple(call.args[2]) for call in draw.call_args_list], [(3, 10), (2, 10), (3, 10)])
        self.assertEqual(self.reset.last_attempts.tolist(), [1, 2, 0])
        expected = original[ids].clone()
        expected[0, 8] = 0.05
        self.robot.write_joint_position_to_sim_index.assert_called_once()
        self.robot.write_joint_velocity_to_sim_index.assert_called_once()
        for writer, key, values in ((self.robot.write_joint_position_to_sim_index, "position", expected),
                                    (self.robot.write_joint_velocity_to_sim_index, "velocity", torch.full((3, 10), 0.3))):
            self.assertIs(writer.call_args.kwargs["env_ids"], ids)
            torch.testing.assert_close(writer.call_args.kwargs[key], values)
        torch.testing.assert_close(self.defaults, original)

    def test_unsafe_fallback_never_written(self):
        self.reset.clearance = lambda q: q.new_zeros(len(q))
        with self.assertRaisesRegex(RuntimeError, "nominal fallback"):
            self.reset(self.env, slice(None), (-0.2, 0.2), (-0.3, 0.3), True, 0.001, 1)
        self.robot.write_joint_position_to_sim_index.assert_not_called()
        self.robot.write_joint_velocity_to_sim_index.assert_not_called()

    def test_seeded_full_reset_and_empty_selection(self):
        def sample():
            self.reset(self.env, slice(None), (-0.2, 0.2), (-0.3, 0.3), True)
            return self.robot.write_joint_position_to_sim_index.call_args.kwargs["position"]

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            pos = sample()
            torch.manual_seed(42)
            torch.testing.assert_close(sample(), pos, rtol=0, atol=0)
        self.assertTrue((self.reset.clearance(pos) >= 0.001).all())
        self.assertLessEqual((pos - self.defaults).abs().max().item(), 0.200001)
        self.reset(self.env, torch.empty(0, dtype=torch.int32), (-0.2, 0.2), (-0.3, 0.3), True)
        self.assertEqual(self.reset.last_attempts.numel(), 0)


class ContactHistoryTests(unittest.TestCase):
    def test_self_contact_is_subtracted_before_termination(self):
        net = torch.zeros(3, 4, 1, 3)
        net[:, 3, 0, 2] = 5
        filters = torch.zeros(3, 4, 1, 11, 3)
        filters[:, 3, 0, [3, 10], 2] = torch.tensor([[2., 3.], [1., 3.], [1., 1.]])
        data = SimpleNamespace(net_normal_forces_w_history=wrapped(net),
                               normal_force_matrix_w_history=wrapped(filters))
        scene = SimpleNamespace(sensors={"base": SimpleNamespace(data=data)})
        cfg = SimpleNamespace(name="base", body_ids=slice(None))
        env = SimpleNamespace(scene=scene, cfg=SimpleNamespace(decimation=4))
        result = mdp.base_illegal_contact(env, 1., cfg)
        torch.testing.assert_close(result, torch.tensor([False, False, True]))
        data.normal_force_matrix_w_history = wrapped(filters[..., :2, :])
        with self.assertRaisesRegex(RuntimeError, "partner column"):
            mdp.base_illegal_contact(env, 1., cfg)
        data.net_normal_forces_w_history = wrapped(net[:, :3])
        with self.assertRaisesRegex(RuntimeError, "full control-step"):
            mdp.base_illegal_contact(env, 1., cfg)

    def test_ankle_sensor_order_and_newest_two_frames(self):
        force = torch.zeros(3, 3, 2, 3)
        # Sensor storage order is left, right. The configured selection returns right, left.
        force[0, 0, 1, 2] = 10.
        force[1, 1, 0, 2] = 10.
        force[2, 2, :, 2] = 10.
        q = torch.zeros(3, 10)
        q[:, 6:8] = torch.tensor([0.4, 0.2])

        class Scene(dict):
            sensors = {"feet": SimpleNamespace(data=SimpleNamespace(net_normal_forces_w_history=wrapped(force)))}

        scene = Scene(robot=SimpleNamespace(data=SimpleNamespace(joint_pos=wrapped(q))))
        cfg = SimpleNamespace(name="feet", body_ids=[1, 0])
        result = mdp.keep_ankle_pitch_zero_in_air(SimpleNamespace(scene=scene), sensor_cfg=cfg)
        torch.testing.assert_close(result, torch.exp(torch.tensor([-1., -2., -3.])))


class ResetReportTests(unittest.TestCase):
    def test_first_episode_ignores_later_resets_and_keeps_simultaneous_causes(self):
        from scripts.tests.test_lw_dynamics import first_episode_report

        external = torch.zeros(10, 4)
        external[0, 0] = 1.0
        external[4, 1] = 1.01
        external[5, 0] = 50.0  # Second episode in row 0.
        other = torch.zeros_like(external, dtype=torch.bool)
        other[0, 0] = other[4, 1] = other[9, 2] = True
        internal = torch.zeros_like(external)
        internal[0, 3] = 100
        internal[6, 1] = 500
        terms = {"illegal_contact": external > 1.0, "other": other}
        report = first_episode_report(terms, internal, external, torch.tensor([False, True, False, True]))
        self.assertEqual(report["running"], {1: 3, 5: 2, 10: 1})
        self.assertEqual(report["first_causes"], {"illegal_contact": 1, "other": 3})
        self.assertEqual((report["rsi_first_ends"], report["default_first_ends"]), (1, 2))
        self.assertEqual(report["self_over_1N_rows"], 1)
        self.assertEqual(report["peak_self_pair_N"], 100)
        self.assertAlmostEqual(report["peak_external_N"], 1.01)

    def test_contact_report_rejects_unexplained_flags(self):
        from scripts.tests.test_lw_dynamics import first_episode_report

        force = torch.zeros(10, 2)
        flags = torch.zeros_like(force, dtype=torch.bool)
        flags[0, 1] = True
        with self.assertRaises(AssertionError):
            first_episode_report({"illegal_contact": flags}, force, force, torch.tensor([True, False]))

    def test_partial_reset_checks_selected_and_untouched_histories(self):
        from scripts.tests.test_lw_dynamics import check_partial_reset

        before = [torch.ones(4, 4, 1, 3), torch.ones(4, 4, 1, 11, 3)]
        after = [x.clone() for x in before]
        ids = torch.tensor([1, 3], dtype=torch.int32)
        for x in after:
            x[ids] = 0
        check_partial_reset(before, after, ids)
        for x in after:
            for row in (0, 3):
                original = x[row].clone()
                x[row] = 9
                with self.assertRaises(AssertionError):
                    check_partial_reset(before, after, ids)
                x[row] = original

    def test_rsi_fallback_counts_rows_not_rejected_candidates(self):
        from scripts.tests.test_lw_amp_rsi_runtime import ResetAudit

        stats = SimpleNamespace(totals=torch.tensor([12., 7., 5.]))
        audit = ResetAudit(SimpleNamespace(amp_rsi=SimpleNamespace(stats=stats, apply=Mock())))
        audit.rejected = 8
        self.assertEqual(audit.counts(), dict(resets=12, requests=7, accepted=5, fallback=2))
        stats.totals[1] = 4
        with self.assertRaises(AssertionError):
            audit.counts()

    def test_regular_offsets_exclude_reference_rows_and_respect_soft_limits(self):
        from scripts.tests.test_lw_dynamics import check_initial_offsets

        data = SimpleNamespace(
            default_joint_pos=wrapped(torch.tensor([[0.9], [0.0]])),
            default_joint_vel=wrapped(torch.zeros(2, 1)),
            soft_joint_pos_limits=wrapped(torch.tensor([[[-1., 1.]], [[-1., 1.]]])),
            joint_pos=wrapped(torch.tensor([[1.0], [-0.7]])),
            joint_vel=wrapped(torch.tensor([[0.3], [-2.0]])),
        )
        robot = SimpleNamespace(data=data)
        accepted = torch.tensor([False, True])
        self.assertAlmostEqual(check_initial_offsets(robot, accepted)["velocity_max_rad_s"], 0.3)
        self.assertIsNone(check_initial_offsets(robot, torch.ones_like(accepted)))
        data.joint_pos.torch[0] = 1.01
        with self.assertRaises(AssertionError):
            check_initial_offsets(robot, accepted)
        data.joint_pos.torch[0] = 0.9
        data.joint_vel.torch[0] = -0.31
        with self.assertRaises(AssertionError):
            check_initial_offsets(robot, accepted)


if __name__ == "__main__":
    unittest.main(verbosity=2)
