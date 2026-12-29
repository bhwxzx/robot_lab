"""CPU termination tests and an optional native --sim check with no runner or policy."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

BODIES = ("right_thigh_link", "left_thigh_link", "right_shank_link", "left_shank_link")
BODY_IDS = [2, 3, 4, 5]


class GroundContactTests(unittest.TestCase):
    def setUp(self):
        from isaaclab.managers import SceneEntityCfg
        from robot_lab.tasks.manager_based.beyondmimic.mdp.terminations import thigh_shank_ground_contact

        self.term = thigh_shank_ground_contact
        self.sensor_cfg = SceneEntityCfg("contact_forces", body_ids=BODY_IDS)
        self.history = torch.zeros(3, 4, 11, 3)
        self.pairs = torch.zeros(3, 4, 11, 11, 3)
        self.data = SimpleNamespace(
            net_normal_forces_w_history=SimpleNamespace(torch=self.history),
            normal_force_matrix_w_history=SimpleNamespace(torch=self.pairs),
        )
        scene = {"contact_forces": SimpleNamespace(data=self.data)}
        self.env = SimpleNamespace(cfg=SimpleNamespace(decimation=4), scene=scene)

    def terminated(self, **kwargs):
        return self.term(self.env, self.sensor_cfg, **kwargs).tolist()

    def test_no_contact_is_not_termination(self):
        self.assertEqual(self.terminated(), [False, False, False])

    def test_self_contact_and_simultaneous_terrain_contact(self):
        self.pairs[:, 3, BODY_IDS[2], 0] = torch.tensor([10.0, -20.0, 2.0])
        self.pairs[:, 3, BODY_IDS[2], 9] = torch.tensor([-3.0, 1.0, -6.0])
        self.history.copy_(self.pairs.sum(3))
        self.history[:, 3, BODY_IDS[2], 2] += torch.tensor([0.0, 1.0, 1.01])
        self.assertEqual(self.terminated(), [False, False, True])

    def test_missing_or_incomplete_self_contacts_fail(self):
        for matrix in (None, SimpleNamespace(torch=self.pairs[:, :, :, :2]),
                       SimpleNamespace(torch=self.pairs[:, :3])):
            self.data.normal_force_matrix_w_history = matrix
            with self.assertRaisesRegex(RuntimeError, "partner column"):
                self.terminated()

    def test_each_of_four_links_can_terminate_only_its_own_environment(self):
        for body_id in BODY_IDS:
            with self.subTest(body_id=body_id):
                self.history.zero_()
                self.history[1, 0, body_id, 2] = 1.01
                self.assertEqual(self.terminated(), [False, True, False])

    def test_one_newton_boundary_and_short_contact_at_first_physics_substep(self):
        self.history[0, 3, BODY_IDS[0], 2] = 1.0
        self.history[1, 3, BODY_IDS[0], 2] = 1.01  # Only the oldest of four samples.
        self.history[2, 0, BODY_IDS[0], 2] = 0.99
        self.assertEqual(self.terminated(), [False, True, False])

    def test_reset_clears_contact_for_selected_environment_without_state_leak(self):
        self.history[:2, 1, BODY_IDS[3], 2] = 10.0
        self.assertEqual(self.terminated(), [True, True, False])
        self.history[1] = 0.0
        self.assertEqual(self.terminated(), [True, False, False])

    def test_contacts_on_unselected_links_do_not_terminate(self):
        other_ids = [i for i in range(11) if i not in BODY_IDS]
        self.history[:, :, other_ids] = 10000.0
        self.assertEqual(self.terminated(), [False, False, False])

    def test_inputs_are_not_modified(self):
        self.history[1, 0, BODY_IDS[0], 2] = 4.0
        before = self.history.clone()
        self.terminated()
        torch.testing.assert_close(self.history, before)

    def test_incomplete_contact_history_fails_explicitly(self):
        for shape in ((3, 3, 11, 3), (3, 11, 3)):
            with self.subTest(shape=shape):
                self.data.net_normal_forces_w_history.torch = torch.zeros(shape)
                with self.assertRaisesRegex(RuntimeError, "full control-step contact history"):
                    self.terminated()

    def test_invalid_threshold_is_rejected(self):
        for threshold in (0.0, -1.0, math.nan, math.inf):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                self.terminated(threshold=threshold)


def check_forced_contact(env, leg):
    """Drop two robots on their thighs and verify the recorded term and reset history."""
    raw = env.unwrapped
    env.reset()
    robot = raw.scene["robot"]
    sensor = raw.scene["contact_forces"]
    name = "thigh_shank_ground_contact"
    assert (name in raw.termination_manager.active_terms) == (not leg)
    ids = torch.tensor([1, 3], dtype=torch.int32, device=raw.device)
    # At the wheel preset the wheels carry the load even after a large vertical displacement.
    # Fold the shanks and drop the thighs from just above the plane. Static penetration alone
    # can be resolved without a reported impact on OvPhysX.
    pose = robot.data.root_link_pose_w.torch[ids].clone()
    pose[:, 2] = raw.scene.env_origins[ids, 2] + 0.45
    pose[:, 3:] = pose.new_tensor([0.0, 0.0, 0.0, 1.0])
    q = pose.new_tensor([0.0, 0.0, 0.0, 0.0, -1.3, 1.3, -0.9, 0.9, 0.0, 0.0]).repeat(2, 1)
    robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=ids)
    velocity = pose.new_zeros((2, 6))
    velocity[:, 2] = -2.0
    robot.write_root_com_velocity_to_sim_index(root_velocity=velocity, env_ids=ids)
    robot.write_joint_position_to_sim_index(position=q, env_ids=ids)
    robot.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), env_ids=ids)
    raw.sim.forward()
    env.step(torch.zeros(raw.num_envs, 10, device=raw.device))
    if leg:
        # Other tracking terms may fire on a deliberately displaced pose.
        return {"ground_termination_enabled": False}
    flags = raw.termination_manager.get_term(name)
    assert flags[ids].all() and not flags[0] and not flags[2], flags
    assert not sensor.data.net_normal_forces_w_history.torch[ids].any()
    assert not sensor.data.normal_force_matrix_w_history.torch[ids].any()
    return {"ground_termination_enabled": True, "forced_contact_rows": ids.tolist()}


def run_sim_smoke():
    import argparse
    import json

    import gymnasium as gym
    import warp as wp
    from isaaclab.app import launch_simulation
    from isaaclab_rl.entrypoints.common import close_env
    if not __package__:
        sys.path.append(str(Path(__file__).resolve().parents[2]))
    from scripts.tests.test_lw_beyondmimic_runtime import check_contact_sensor, configure

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", action="store_true")
    parser.add_argument("--leg", action="store_true")
    parser.add_argument("--physics", choices=("ovphysx", "newton_mjwarp"), default="ovphysx")
    args = parser.parse_args()
    wp.config.enable_backward = False
    task, cfg, _ = configure("leg" if args.leg else "wheel", args.physics, fixed=True)
    with launch_simulation(cfg, {"device": cfg.sim.device, "visualizer": ["none"]}):
        env = gym.make(task, cfg=cfg)
        try:
            with torch.inference_mode():
                check_contact_sensor(env.unwrapped)
                result = check_forced_contact(env, args.leg)
        finally:
            close_env(env)
    print("PASS", json.dumps(dict(task=task, physics=args.physics, **result)))


if __name__ == "__main__":
    if "--sim" in sys.argv:
        run_sim_smoke()
    else:
        unittest.main()
