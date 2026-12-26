# SPDX-License-Identifier: BSD-3-Clause
"""Configuration and forward-only fixtures for both LW Leg AMP combinations."""

import unittest
from itertools import product

from isaaclab_tasks.utils import resolve_task_config

from robot_lab.tasks.manager_based.locomotion.velocity.config.LW.LW_Leg.agents import (
    rsl_rl_amp_dwaq_cfg, rsl_rl_amp_roa_cfg,
)
from scripts.reinforcement_learning.rsl_rl.cli_args import amp_train_argv
from scripts.tests.test_lw_amp_algorithm import build
from scripts.tests.test_lw_amp_cfg import ENTRY, PREFIX, rewards


def combined(kind, rough=False, *, velocity=True, inference=False, **overrides):
    module = rsl_rl_amp_dwaq_cfg if kind == "Dwaq" else rsl_rl_amp_roa_cfg
    terrain = "Rough" if rough else "Flat"
    cfg = getattr(module, f"LW{terrain}Amp{kind}RunnerCfg")()
    if kind == "Roa":
        cfg.velocity_diagnostics = None  # Synthetic observations have no simulator metadata.
    cfg.amp_num_preload_transitions = 32
    cfg.amp_replay_buffer_size = 128
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return build(cfg=cfg, velocity=velocity, inference=inference)


class CombinedConfigTests(unittest.TestCase):
    def test_all_train_and_play_presets(self):
        for kind, terrain, play in product(("Dwaq", "Roa"), ("Flat", "Rough"), (False, True)):
            with self.subTest(kind=kind, terrain=terrain, play=play):
                suffix = "-Play-v0" if play else "-v0"
                task = f"{PREFIX}{terrain}-LW-leg-Amp-{kind}{suffix}"
                base, _ = resolve_task_config(task.replace(f"-{kind}-", "-"), ENTRY, play_mode=play, overrides=[])
                env, agent = resolve_task_config(task, ENTRY, play_mode=play, overrides=[])
                agent.validate()
                self.assertEqual(rewards(env), rewards(base))
                self.assertEqual(len(rewards(env)), 25)
                self.assertEqual(env.commands.base_velocity.ranges.ang_vel_z, (-.35, .35))
                self.assertEqual(env.commands.base_velocity.ranges.lin_vel_x, (-.8, .8))
                self.assertEqual(env.commands.base_velocity.resampling_time_range, (3., 12.))
                self.assertEqual(list(env.scene.terrain.terrain_generator.sub_terrains),
                                 list(base.scene.terrain.terrain_generator.sub_terrains))
                for g in (env.observations.policy, env.observations.critic):
                    self.assertEqual((g.history_length, g.history_order, g.flatten_history_dim, g.history_newest_first),
                                     (10, "time", True, False))
                    self.assertIsNone(getattr(g, "gait_phase", None))
                self.assertIsNone(env.observations.amp.history_length)
                self.assertIsNone(env.observations.privileged.history_length)
                self.assertEqual(agent.critic.privileged_dim, 15 if kind == "Dwaq" else 30)
                self.assertEqual(agent.critic.terrain_dim, 187 if terrain == "Rough" else 0)
                self.assertEqual(agent.amp_rsi_probability, .5)
                self.assertEqual((agent.amp_reward_coef, agent.amp_task_reward_lerp), (2., .3))
                self.assertIsNone(agent.algorithm.symmetry_cfg)
                self.assertTrue(agent.compute_final_obs)
                self.assertNotIn("velocity_estimator_hidden_dims", agent.actor.to_dict())

    def test_combined_launcher_and_explicit_disable(self):
        for kind in ("Roa", "Dwaq"):
            task = f"{PREFIX}Flat-LW-leg-Amp-{kind}-v0"
            opts = [f"--task={task}", "--viz=none"]
            argv = amp_train_argv(task, opts)
            self.assertEqual(sum(s.startswith("env.amp_rsi=") for s in argv), 1)
            zero = amp_train_argv(task, opts + ["agent.amp_rsi_probability=0", 'agent.amp_rsi_path="/missing"'])
            self.assertFalse(any(x.startswith("env.amp_rsi=") for x in zero))
            with self.assertRaises(FileNotFoundError):
                amp_train_argv(task, opts + ['agent.amp_rsi_path="/missing"'])
            if kind == "Roa":
                off = amp_train_argv(task, opts + ["agent.use_velocity_estimation=false"])
                self.assertIn("--experiment_name=LW_leg_flat_amp_roa", off)
                _, effective = resolve_task_config(task, ENTRY, overrides=[x for x in off if not x.startswith("--")])
                self.assertFalse(effective.actor.use_velocity_estimation)
                self.assertFalse(effective.use_velocity_estimation)
