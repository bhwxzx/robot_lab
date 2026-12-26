"""Check the effective Gym configs without launching a simulator or constructing an agent."""

import unittest

import gymnasium as gym
import robot_lab.tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config
from robot_lab.assets.LW import LW_JOINT_NAMES
from robot_lab.tasks.manager_based.locomotion.velocity import mdp
from robot_lab.tasks.manager_based.locomotion.velocity.velocity_env_cfg import EventCfg

PREFIX = "RobotLab-Isaac-Velocity-"
PLAY_PUSH = {
    "Flat-LW-wheel-Dwaq", "Flat-LW-wheel-Roa", "Rough-LW-leg-student",
    "Rough-LW-wheel-student", "Rough-LW-wheel-teacher",
}


class LWVelocityConfig(unittest.TestCase):
    def test_all_pairs(self):
        ids = {task for task in gym.registry if task.startswith(PREFIX) and "-LW-" in task}
        train = sorted(task for task in ids if "-Play-" not in task)
        self.assertEqual(len(train), 21)
        self.assertEqual(sum("-LW-leg-" in task for task in train), 15)
        self.assertEqual(ids, set(train) | {task.replace("-v0", "-Play-v0") for task in train})
        for task in train:
            with self.subTest(task=task):
                name = task.removeprefix(PREFIX).removesuffix("-v0")
                pair = [resolve_task_config(variant, None, overrides=[])[0]
                        for variant in (task, task.replace("-v0", "-Play-v0"))]
                for play, cfg in enumerate(pair):
                    events = cfg.events
                    term = events.randomize_actuator_delays
                    self.assertIs(term.func, mdp.randomize_lw_actuator_delays)
                    self.assertEqual((term.mode, term.min_step_count_between_reset), ("reset", 0))
                    self.assertEqual(term.params["strategy"], "off" if play else "random")
                    self.assertEqual(term.params["fixed_steps"], dict(legs=0, foots=0, wheels=0))
                    self.assertIs(events.randomize_reset_joints.func, mdp.reset_lw_joints_by_offset)
                    self.assertEqual(events.randomize_actuator_gains is None, bool(play))
                    self.assertEqual(events.randomize_push_robot is not None, not play or name in PLAY_PUSH)
                    if events.add_joint_default_pos:
                        names = events.add_joint_default_pos.params["asset_cfg"].joint_names
                        self.assertEqual(tuple(names), LW_JOINT_NAMES[:8])
                    self.assertEqual((cfg.sim.dt, cfg.decimation), (0.005, 4))
                    self.assertEqual(type(cfg.sim.physics).__name__, "OvPhysxCfg")
                    groups = cfg.scene.robot.actuators
                    self.assertEqual(tuple(groups), ("legs", "foots", "wheels"))
                    self.assertEqual(tuple(x for g in groups.values() for x in g.joint_names_expr), LW_JOINT_NAMES)
                    for key, group in groups.items():
                        maximum = 6 if "-wheel-" in name and key == "legs" else 3
                        self.assertEqual((group.min_delay, group.max_delay), (0, maximum))
                        self.assertIsNone(group.joint_velocity_limit)
                    if name.endswith(("wheel-Dwaq", "wheel-Roa")):
                        limit = cfg.rewards.joint_vel_limits
                        self.assertIs(limit.func, mdp.lw_joint_vel_limits)
                        self.assertEqual((limit.weight, limit.params["soft_ratio"]), (-2.0, 1.0))
                        self.assertEqual(tuple(limit.params["asset_cfg"].joint_names), LW_JOINT_NAMES[8:])
                pair[1].events.randomize_actuator_delays.params["fixed_steps"]["legs"] = 2
                self.assertEqual(pair[0].events.randomize_actuator_delays.params["fixed_steps"]["legs"], 0)

    def test_opt_in_and_physics_override(self):
        self.assertIsNone(EventCfg().randomize_actuator_delays)
        for kind in ("leg-normal-ppo", "wheel-Dwaq"):
            cfg, _ = resolve_task_config(
                f"{PREFIX}Rough-LW-{kind}-v0", None, overrides=["physics=newton_mjwarp"]
            )
            self.assertEqual(type(cfg.sim.physics).__name__, "NewtonCfg")
            names = cfg.actions.joint_pos.joint_names + cfg.actions.joint_vel.joint_names
            self.assertEqual(tuple(names), LW_JOINT_NAMES)


if __name__ == "__main__":
    unittest.main(verbosity=2)
