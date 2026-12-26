"""CPU contracts for LW reset randomization and velocity limits."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from robot_lab.assets.LW import lw_rated_joint_speeds, make_lw_cfg, reset_lw_actuator_delays
from robot_lab.tasks.manager_based.locomotion.velocity import mdp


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


class ContactHistoryTests(unittest.TestCase):
    def test_self_contact_is_subtracted_before_termination(self):
        net = torch.zeros(3, 3, 1, 3)
        net[:, 1, 0, 2] = 5
        filters = torch.zeros(3, 3, 1, 2, 3)
        filters[:, 1, 0, :, 2] = torch.tensor([[2., 3.], [1., 3.], [1., 1.]])
        data = SimpleNamespace(net_normal_forces_w_history=wrapped(net),
                               normal_force_matrix_w_history=wrapped(filters))
        scene = SimpleNamespace(sensors={"base": SimpleNamespace(data=data)})
        cfg = SimpleNamespace(name="base", body_ids=slice(None))
        result = mdp.base_illegal_contact(SimpleNamespace(scene=scene), 1., cfg)
        torch.testing.assert_close(result, torch.tensor([False, False, True]))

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
