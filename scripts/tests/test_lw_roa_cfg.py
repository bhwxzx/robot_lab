# SPDX-License-Identifier: BSD-3-Clause
"""ROA registry and task-local settings, without simulation or training."""

import sys
import unittest
from dataclasses import MISSING
from itertools import product
from pathlib import Path

import gymnasium as gym
import rsl_rl
from isaaclab_tasks.utils import resolve_task_config

import robot_lab.tasks  # noqa: F401
from robot_lab.utils.wrappers.rsl_rl import RslRlActorRoaCfg, RslRlAlgorithmRoaCfg, RslRlOnPolicyRunnerRoaCfg


def resolve(mode="leg", terrain="Flat", play=False, overrides=()):
    task = f"RobotLab-Isaac-Velocity-{terrain}-LW-{mode}-Roa{'-Play' if play else ''}-v0"
    return resolve_task_config(task, "rsl_rl_cfg_entry_point", play_mode=play, overrides=list(overrides))


class RoaConfigTests(unittest.TestCase):
    def test_all_entries(self):
        legacy = Path(__file__).resolve().parents[2] / "rsl_rl"
        self.assertNotIn(legacy, [Path(k).resolve() for k in sys.path])
        self.assertFalse(Path(rsl_rl.__file__).resolve().is_relative_to(legacy))
        for mode, terrain, play, newton in product(("leg", "wheel"), ("Flat", "Rough"), (False, True), (False, True)):
            with self.subTest(mode=mode, terrain=terrain, play=play, newton=newton):
                overrides = ["physics=newton_mjwarp"] if newton else []
                env, cfg = resolve(mode, terrain, play, overrides)
                cfg.validate()
                copy = type(cfg)()
                copy.from_dict(cfg.to_dict())
                self.assertEqual(copy.to_dict(), cfg.to_dict())
                self.assertEqual(type(env.sim.physics).__name__, "NewtonCfg" if newton else "OvPhysxCfg")
                self.assertEqual(env.events.randomize_actuator_delays.params["strategy"], "off" if play else "random")
                push = not play or (mode, terrain) == ("wheel", "Flat")
                self.assertEqual(env.events.randomize_push_robot is not None, push)
                self.assertEqual(cfg.experiment_name, f"LW_{mode}_{terrain.lower()}_roa")
                self.assertEqual(cfg.max_iterations, 50000 if terrain == "Flat" else 100000)
                self.assertEqual((cfg.num_steps_per_env, cfg.save_interval), (24, 1000))
                groups = {"actor": ["policy"], "critic": ["critic"], "privileged": ["privileged"]}
                self.assertEqual(cfg.obs_groups, groups)
                self.assertEqual(cfg.class_name, "robot_lab.rl.runners.roa_runner:RoaRunner")
                actor, algo = cfg.actor, cfg.algorithm
                self.assertTrue(actor.use_velocity_estimation)
                self.assertEqual(actor.frame_dim, 41 if mode == "leg" else 39)
                self.assertEqual(actor.frame_dim, actor.vel_offset)
                self.assertEqual(actor.history_length, env.observations.policy.history_length)
                policy = env.observations.policy
                self.assertEqual((policy.history_length, policy.history_order), (10, "time"))
                self.assertTrue(policy.concatenate_terms and policy.flatten_history_dim)
                self.assertEqual(policy.concatenate_dim, -1)
                self.assertIs(policy.history_newest_first, False)
                self.assertEqual(actor.history_encoder_channels, [30, 20, 10])
                self.assertEqual((actor.history_kernels, actor.history_strides), ([4, 2], [2, 1]))
                dims = [256, 128, 20] if mode == "leg" and terrain == "Rough" else [64, 20]
                self.assertEqual(actor.priv_encoder_dims, dims)
                self.assertEqual(actor.hidden_dims, [512, 256, 128])
                self.assertEqual(actor.hidden_dims, cfg.critic.hidden_dims)
                self.assertEqual(bool(algo.symmetry_cfg), mode == "leg" and terrain == "Flat")
                self.assertEqual((algo.num_learning_epochs, algo.num_mini_batches, algo.dagger_update_freq), (5, 4, 20))
                self.assertEqual(algo.priv_reg_coef_schedule, [0.0, 0.1, 2000, 3000])
                schedule = [0.0, 1.0, 2000, 3000] if mode == "leg" else [1.0, 1.0, 0, 1]
                self.assertEqual(algo.estimated_velocity_schedule, schedule)
                for group in (env.observations.privileged, env.observations.critic):
                    selection = group.feet_material.params["asset_cfg"]
                    self.assertTrue(selection.preserve_order)
                    self.assertTrue(selection.body_names[0].startswith("right_"))

    def test_local_overrides_and_missing_values(self):
        for cls in (RslRlActorRoaCfg, RslRlAlgorithmRoaCfg, RslRlOnPolicyRunnerRoaCfg):
            for name in cls.__annotations__:
                if name != "class_name":
                    self.assertIs(cls.__dataclass_fields__[name].default, MISSING)
        _, cfg = resolve(overrides=["agent.actor.use_velocity_estimation=false", "agent.algorithm.vel_loss_coef=0.3"])
        self.assertFalse(cfg.actor.use_velocity_estimation)
        self.assertEqual(cfg.algorithm.vel_loss_coef, 0.3)
        cfg.actor.priv_encoder_dims[0] = 32
        _, fresh = resolve()
        self.assertTrue(fresh.actor.use_velocity_estimation)
        self.assertEqual(fresh.algorithm.vel_loss_coef, 1.0)
        self.assertEqual(fresh.actor.priv_encoder_dims, [64, 20])

    def test_existing_ppo_dwaq_configs(self):
        tasks = [t for t in gym.registry if t.startswith("RobotLab-Isaac-Velocity-") and
                 any(f"-LW-{mode}-" in t for mode in ("leg-normal-ppo", "leg-Dwaq", "wheel-Dwaq"))]
        self.assertEqual(len(tasks), 12)
        for task in tasks:
            _, cfg = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=[])
            cfg.validate()
            self.assertEqual(cfg.class_name, "OnPolicyRunner")
        self.assertNotIn("omni.kit.app", sys.modules)


if __name__ == "__main__":
    unittest.main()
