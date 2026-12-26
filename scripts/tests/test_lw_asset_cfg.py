# SPDX-License-Identifier: Apache-2.0

"""CPU checks for the LW policy channels, poses, actuator groups and copy semantics."""

import unittest

from isaaclab.actuators import DelayedPDActuatorCfg

from robot_lab.assets.LW import (
    LW_BODY_NAMES,
    LW_JOINT_NAMES,
    LW_LEG_CFG,
    LW_POSITION_JOINT_NAMES,
    LW_WHEEL_CFG,
    LW_WHEEL_JOINT_NAMES,
    make_lw_cfg,
)


class LWAssetTests(unittest.TestCase):
    def test_channel_order(self):
        names = (
            "right_hip_joint", "left_hip_joint", "right_thigh_joint", "left_thigh_joint",
            "right_shank_joint", "left_shank_joint", "right_foot_joint", "left_foot_joint",
            "right_wheel_joint", "left_wheel_joint",
        )
        self.assertEqual(LW_JOINT_NAMES, names)
        self.assertEqual(LW_POSITION_JOINT_NAMES, names[:8])
        self.assertEqual(LW_WHEEL_JOINT_NAMES, names[8:])
        self.assertEqual(LW_BODY_NAMES, ("base_link",) + tuple(n.replace("_joint", "_link") for n in names))
        for cfg in (LW_LEG_CFG, LW_WHEEL_CFG):
            self.assertEqual(tuple(cfg.joint_ordering), names)
            self.assertEqual(tuple(cfg.body_ordering), LW_BODY_NAMES)

    def test_start_poses(self):
        for cfg, height, thigh, shank, foot in (
            (LW_LEG_CFG, 0.72, -0.4363, -2.234, -0.4712),
            (LW_WHEEL_CFG, 0.725, 0.733, -0.1745, 0.0),
        ):
            state = cfg.init_state
            self.assertEqual(state.pos, (0.0, 0.0, height))
            self.assertEqual(state.rot, (0.0, 0.0, 0.0, 1.0))
            self.assertEqual(state.joint_vel, {".*": 0.0})
            self.assertEqual(
                tuple(state.joint_pos[n] for n in LW_JOINT_NAMES),
                (0, 0, thigh, -thigh, shank, -shank, foot, -foot, 0, 0),
            )
            self.assertEqual(cfg.soft_joint_pos_limit_factor, 0.9)

    def test_actuators(self):
        for cfg, delay in ((LW_LEG_CFG, 3), (LW_WHEEL_CFG, 6)):
            self.assertEqual(set(cfg.actuators), {"legs", "foots", "wheels"})
            for name, joints, expected in (
                ("legs", LW_JOINT_NAMES[:6], (90, 3, 120, 20, delay)),
                ("foots", LW_JOINT_NAMES[6:8], (28, 1.4, 27, 10, 3)),
                ("wheels", LW_JOINT_NAMES[8:], (0, 0.5, 40, 33, 3)),
            ):
                a = cfg.actuators[name]
                self.assertIsInstance(a, DelayedPDActuatorCfg)
                self.assertEqual(tuple(a.joint_names_expr), joints)
                self.assertEqual(
                    (a.stiffness, a.damping, a.actuator_effort_limit, a.actuator_velocity_limit, a.max_delay), expected
                )
                self.assertEqual((a.min_delay, a.armature), (0, 0.01))
                self.assertIsNone(a.joint_effort_limit)
                self.assertIsNone(a.joint_velocity_limit)

    def test_independent_variants(self):
        cfg = LW_WHEEL_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        cfg.actuators["legs"].max_delay = 3  # BeyondMimic override
        cfg.init_state.joint_pos["right_hip_joint"] = 1.0
        cfg.spawn.activate_contact_sensors = False
        self.assertEqual(LW_WHEEL_CFG.actuators["legs"].max_delay, 6)
        for other in (LW_LEG_CFG, LW_WHEEL_CFG, make_lw_cfg("wheel")):
            self.assertEqual(other.init_state.joint_pos["right_hip_joint"], 0.0)
            self.assertTrue(other.spawn.activate_contact_sensors)
        with self.assertRaises(ValueError):
            make_lw_cfg("unknown")


if __name__ == "__main__":
    unittest.main()
