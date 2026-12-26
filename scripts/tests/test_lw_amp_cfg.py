# SPDX-License-Identifier: BSD-3-Clause
"""Registration, layout and reward contracts for ordinary and command-conditioned AMP entries."""

import glob
import sys
import unittest
from itertools import product
from pathlib import Path

import gymnasium as gym
import rsl_rl
from isaaclab_tasks.utils import resolve_task_config
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
from rsl_rl.utils import resolve_callable

import robot_lab.tasks  # noqa: F401
from robot_lab.rl.algorithms.amp_ppo import AmpPPO
from robot_lab.rl.algorithms.command_amp_ppo import CommandAmpPPO
from scripts.reinforcement_learning.rsl_rl.cli_args import amp_train_argv, native_argv

ENTRY = "rsl_rl_cfg_entry_point"
PREFIX = "RobotLab-Isaac-Velocity-"
COMMAND = PREFIX + "Flat-LW-leg-CommandAmp-v0"


def rewards(cfg):
    return {k: v for k, v in cfg.rewards.to_dict().items() if isinstance(v, dict) and v.get("weight")}


class AmpConfigTests(unittest.TestCase):
    def test_shared_interval_and_previous_entries(self):
        legacy = Path(__file__).resolve().parents[2] / "rsl_rl"
        self.assertFalse(Path(rsl_rl.__file__).resolve().is_relative_to(legacy))
        self.assertNotIn(legacy, [Path(p).resolve() for p in sys.path])
        names = [n for n in gym.registry if n.startswith(PREFIX) and "-LW-" in n]
        self.assertEqual(len(names), 42)
        for name in names:
            with self.subTest(task=name):
                cfg = load_cfg_from_registry(name, "env_cfg_entry_point")
                self.assertEqual(cfg.commands.base_velocity.resampling_time_range, (3.0, 12.0))
                agent = load_cfg_from_registry(name, ENTRY)
                agent.validate()
                self.assertTrue(callable(resolve_callable(str(agent.algorithm.class_name))))

    def test_ordinary_presets(self):
        reference = load_cfg_from_registry(COMMAND, "env_cfg_entry_point")
        expected = rewards(reference)
        self.assertEqual(len(expected), 25)
        self.assertEqual(reference.scene.terrain.terrain_type, "generator")
        for terrain, play in product(("Flat", "Rough"), (False, True)):
            name = f"{PREFIX}{terrain}-LW-leg-Amp{'-Play' if play else ''}-v0"
            with self.subTest(task=name):
                cfg, agent = resolve_task_config(name, ENTRY, play_mode=play, overrides=[])
                agent.validate()
                self.assertIs(resolve_callable(str(agent.algorithm.class_name)), AmpPPO)
                self.assertTrue(agent.compute_final_obs and cfg.compute_final_obs)
                self.assertEqual(cfg.scene.terrain.terrain_type, "generator")
                if terrain == "Flat":
                    command = load_cfg_from_registry(COMMAND.replace("-v0", "-Play-v0") if play else COMMAND,
                                                     "env_cfg_entry_point")
                    self.assertEqual(cfg.scene.terrain.terrain_generator.to_dict(),
                                     command.scene.terrain.terrain_generator.to_dict())
                    self.assertIsNone(cfg.scene.height_scanner)
                    self.assertIsNone(cfg.observations.terrain)
                else:
                    self.assertIsNone(cfg.observations.terrain.history_length)
                self.assertEqual(cfg.commands.base_velocity.to_dict(), reference.commands.base_velocity.to_dict())
                self.assertEqual(rewards(cfg), expected)
                self.assertTrue({"bipedal_gait_reward", "feet_air_time"}.isdisjoint(expected))
                self.assertEqual(cfg.events.randomize_actuator_delays.params["strategy"], "off" if play else "random")
                groups = ["critic", "terrain"] if terrain == "Rough" else ["critic"]
                self.assertEqual(agent.obs_groups, {"actor": ["policy"], "critic": groups})
                self.assertEqual(agent.critic.terrain_dim, 187 if terrain == "Rough" else 0)
                self.assertEqual((agent.actor.frame_dim, agent.critic.frame_dim), (39, 48))
                self.assertEqual(agent.actor.hidden_dims, [512, 256, 128])
                self.assertEqual(agent.critic.hidden_dims, agent.actor.hidden_dims)
                self.assertEqual(agent.num_steps_per_env, 24)
                self.assertEqual((agent.amp_reward_coef, agent.amp_task_reward_lerp), (2.0, 0.3))
                self.assertEqual((agent.amp_history_length, agent.amp_num_preload_transitions), (10, 200000))
                self.assertEqual(agent.amp_replay_buffer_size, 100000)
                self.assertEqual(agent.amp_discr_hidden_dims, [1024, 512, 256])
                self.assertEqual(len(glob.glob(agent.amp_motion_files[0])), 153)
                for group in (cfg.observations.policy, cfg.observations.critic):
                    self.assertIsNone(getattr(group, "gait_phase", None))
                    self.assertEqual(group.history_length, 10)
                    self.assertTrue(group.concatenate_terms and group.flatten_history_dim)
                    self.assertEqual((group.concatenate_dim, group.history_order), (-1, "time"))
                    self.assertIs(group.history_newest_first, False)
                    self.assertEqual(group.joint_pos.params["asset_cfg"].joint_names, cfg.joint_names)
                self.assertIsNone(cfg.observations.amp.history_length)
                feet = cfg.observations.amp.end_effort_pos.params["asset_cfg"]
                self.assertTrue(feet.preserve_order)
                self.assertEqual(feet.body_names, ["left_foot_link", "right_foot_link"])

    def test_switch_after_hydra_and_command_registration(self):
        for task in (COMMAND, COMMAND.replace("-v0", "-Play-v0"), PREFIX + "Rough-LW-leg-Amp-v0"):
            for enabled in (False, True):
                env, agent = resolve_task_config(task, ENTRY, overrides=[f"agent.use_velocity_estimation={enabled}"])
                for group in (env.observations.policy, env.observations.critic):
                    self.assertEqual((group.history_length, group.history_order), (10, "time"))
                    self.assertTrue(group.flatten_history_dim)
                    self.assertIs(group.history_newest_first, False)
                agent.resolve_amp_policy()
                agent.validate()
                self.assertIs(agent.use_velocity_estimation, enabled)
                self.assertEqual(agent.experiment_name.endswith("_velocity"), enabled)
                if "CommandAmp" in task:
                    self.assertIs(resolve_callable(str(agent.algorithm.class_name)), CommandAmpPPO)
                    self.assertEqual(agent.amp_num_preload_transitions, 0)
                agent.experiment_name = "my_experiment"
                agent.resolve_amp_policy()
                self.assertEqual(agent.experiment_name, "my_experiment")
                agent.use_velocity_estimation = "false"
                with self.assertRaisesRegex(ValueError, "boolean"):
                    agent.resolve_amp_policy()

    def test_train_preflight_no_simulation(self):
        original = sys.argv
        for task in (COMMAND, PREFIX + "Flat-LW-leg-Amp-v0", PREFIX + "Rough-LW-leg-Amp-v0"):
            args = native_argv([f"--task={task}", "--headless", "--num_envs=4", "agent.use_velocity_estimation=false"])
            for backend in ("ovphysx", "newton_mjwarp"):
                prepared = amp_train_argv(task, [*args, f"physics={backend}"])
                self.assertTrue(prepared[-1].startswith("--experiment_name=LW_leg_"))
                self.assertFalse(prepared[-1].endswith("_velocity"))
                self.assertIs(original, sys.argv)
            explicit = [*args, "--experiment_name=custom"]
            configured = amp_train_argv(task, explicit)
            self.assertEqual(configured[:-1], explicit)
            self.assertTrue(configured[-1].startswith("env.amp_rsi="))
            zero = [*explicit, "agent.amp_rsi_probability=0", 'agent.amp_rsi_path="/missing"']
            self.assertEqual(amp_train_argv(task, zero), zero)
            for value in ("-0.001", "1.1", "true"):
                with self.assertRaisesRegex(ValueError, "amp_rsi_probability"):
                    amp_train_argv(task, [*args, "agent.amp_rsi_probability=" + value])
            with self.assertRaisesRegex(FileNotFoundError, "Missing AMP RSI"):
                amp_train_argv(task, [*args, 'agent.amp_rsi_path="/missing"'])

    def test_command_alias_and_local_rsi_path(self):
        agent = load_cfg_from_registry(COMMAND, "rsl_rl_velocity_cfg_entry_point")
        self.assertTrue(agent.use_velocity_estimation)
        ordinary = load_cfg_from_registry(PREFIX + "Flat-LW-leg-Amp-v0", ENTRY)
        self.assertNotEqual(agent.algorithm.class_name, ordinary.algorithm.class_name)
        for task, entry in ((COMMAND, "rsl_rl_velocity_cfg_entry_point"), (COMMAND, ENTRY),
                            (PREFIX + "Flat-LW-leg-Amp-v0", ENTRY), (PREFIX + "Rough-LW-leg-Amp-v0", ENTRY)):
            cli = [f"--task={task}", f"--agent={entry}", "--viz=none"]
            for probability in (0.5, 1.0):
                args = cli if probability == 0.5 else [*cli, "agent.amp_rsi_probability=1.0"]
                prepared = amp_train_argv(task, args)
                cfg, runner = resolve_task_config(task, entry, overrides=[s for s in prepared if not s.startswith("--")])
                self.assertEqual(cfg.amp_rsi["probability"], probability)
                self.assertEqual(cfg.amp_rsi["ground_clearance"], 0.001)
                self.assertEqual(cfg.amp_rsi["max_support_gap"], 0.01)
                self.assertEqual(cfg.amp_rsi["max_resample_attempts"], 3)
                package = Path(cfg.amp_rsi["package"])
                self.assertEqual(package.name, runner.amp_dataset_version + "_rsi")
                self.assertTrue((package / "manifest.json").is_file())
                self.assertEqual(len(list((package / "motion_rsi").glob("*.npz"))), 153)


if __name__ == "__main__":
    unittest.main()
