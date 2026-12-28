# SPDX-License-Identifier: BSD-3-Clause
"""Resolve the migrated tasks and exercise the launch arguments without starting a simulation."""

import json
import sys
import unittest
from dataclasses import MISSING
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import rsl_rl
import torch
from isaaclab.managers import ObservationGroupCfg, ObservationManager, ObservationTermCfg
from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl, train_rsl_rl
from isaaclab_tasks.utils import resolve_task_config

import robot_lab.tasks  # noqa: F401
from robot_lab.utils.wrappers.rsl_rl import RslRlActorDwaqCfg, RslRlAlgorithmDwaqCfg, RslRlOnPolicyRunnerDwaqCfg
from scripts.reinforcement_learning.rsl_rl import cli_args, play, train

ENTRY = "rsl_rl_cfg_entry_point"
TASK = "RobotLab-Isaac-Velocity-Flat-LW-wheel-Dwaq-v0"


class LwRunnerConfigTests(unittest.TestCase):
    def test_time_order_matches_chronological_frames_after_partial_reset(self):
        """Compare native packing with the previous network input for all LW history shapes."""
        def sample(env, offset, width):
            return env.tick * 100 + torch.arange(offset, offset + width, dtype=torch.float) + env.origins

        env = SimpleNamespace(
            num_envs=2, device="cpu", sim=SimpleNamespace(is_playing=lambda: True),
            tick=0, origins=torch.tensor([[0.], [10000.]]),
        )
        for length, width in ((5, 39), (5, 41), (10, 39), (10, 41), (10, 48)):
            with self.subTest(length=length, width=width):
                dims = [3, 3, 3, 10, 10, 10] + {39: [], 41: [2], 48: [3, 6]}[width]
                groups = {}
                for name, flat in (("frames", False), ("packed", True)):
                    group = ObservationGroupCfg(
                        history_length=length, history_newest_first=False, flatten_history_dim=flat,
                        history_order="time" if flat else "term",
                    )
                    for index, size in enumerate(dims):
                        params = {"offset": sum(dims[:index]), "width": size}
                        setattr(group, f"term_{index}", ObservationTermCfg(func=sample, params=params))
                    groups[name] = group
                manager = ObservationManager(groups, env)
                for tick in range(2 * length + 1):
                    env.tick = tick
                    if tick == length + 2:
                        manager.reset(torch.tensor([0]))
                    frames = manager.compute_group("frames", update_history=True)
                    packed = manager.compute_group("packed", update_history=True)
                    self.assertEqual(packed.shape, (2, length * width))
                    torch.testing.assert_close(packed, frames.flatten(1), atol=0, rtol=0)
                    torch.testing.assert_close(packed[:, -width:], sample(env, 0, width), atol=0, rtol=0)

    def test_registered_configs(self):
        legacy = Path(__file__).resolve().parents[2] / "rsl_rl"
        self.assertFalse(Path(rsl_rl.__file__).resolve().is_relative_to(legacy))
        self.assertNotIn(legacy, [Path(entry).resolve() for entry in sys.path])
        modes = (("leg-normal-ppo", None), ("leg-Dwaq", 41), ("wheel-Dwaq", 39))
        for terrain, (mode, width), is_play, physics in product(
            ("Flat", "Rough"), modes, (False, True), ("ovphysx", "newton_mjwarp")
        ):
            task = f"RobotLab-Isaac-Velocity-{terrain}-LW-{mode}{'-Play' if is_play else ''}-v0"
            with self.subTest(task=task, physics=physics):
                overrides = [] if physics == "ovphysx" else ["physics=newton_mjwarp"]
                env, cfg = resolve_task_config(task, ENTRY, play_mode=is_play, overrides=overrides)
                cfg.validate()
                restored = type(cfg)()
                restored.from_dict(cfg.to_dict())
                restored.validate()
                self.assertEqual(restored.to_dict(), cfg.to_dict())
                self.assertEqual(json.loads(json.dumps(cfg.to_dict()))["actor"]["class_name"], cfg.actor.class_name)
                backend = "OvPhysxCfg" if physics == "ovphysx" else "NewtonCfg"
                self.assertEqual(type(env.sim.physics).__name__, backend)
                strategy = env.events.randomize_actuator_delays.params["strategy"]
                self.assertEqual(strategy, "off" if is_play else "random")
                robot, kind = mode.split("-", 1)
                suffix = kind.lower().replace("-", "_")
                self.assertEqual(cfg.experiment_name, f"LW_{robot}_{terrain.lower()}_{suffix}")
                self.assertEqual(cfg.class_name, "OnPolicyRunner")
                self.assertEqual((cfg.num_steps_per_env, cfg.max_iterations, cfg.save_interval), (24, 50000, 1000))
                self.assertEqual(cfg.obs_groups, {"actor": ["policy"], "critic": ["critic"]})
                actor, algo = cfg.actor, cfg.algorithm
                for net in (actor, cfg.critic):
                    self.assertEqual(net.hidden_dims, [512, 256, 128])
                    self.assertEqual(net.activation, "elu")
                    self.assertFalse(net.obs_normalization)
                self.assertEqual(cfg.critic.class_name, "MLPModel")
                self.assertEqual(actor.distribution_cfg.init_std, 1.0)
                self.assertEqual(actor.distribution_cfg.std_type, "scalar")
                self.assertEqual((algo.num_learning_epochs, algo.num_mini_batches), (5, 4))
                self.assertEqual((algo.learning_rate, algo.schedule, algo.desired_kl), (1e-3, "adaptive", 0.01))
                self.assertEqual((algo.gamma, algo.lam, algo.max_grad_norm), (0.99, 0.95, 1.0))
                self.assertTrue(algo.use_clipped_value_loss)
                self.assertEqual((algo.clip_param, algo.value_loss_coef, algo.entropy_coef), (0.2, 1.0, 0.01))
                if width is None:
                    self.assertEqual((actor.class_name, algo.class_name), ("MLPModel", "PPO"))
                else:
                    self.assertIsInstance(cfg, RslRlOnPolicyRunnerDwaqCfg)
                    self.assertEqual((actor.frame_dim, actor.history_length), (width, 5))
                    policy = env.observations.policy
                    self.assertEqual((policy.history_length, policy.history_order), (5, "time"))
                    self.assertTrue(policy.concatenate_terms and policy.flatten_history_dim)
                    self.assertEqual(policy.concatenate_dim, -1)
                    self.assertIs(policy.history_newest_first, False)
                    self.assertEqual((actor.velocity_dim, actor.latent_dim), (3, 16))
                    self.assertEqual(actor.vae_hidden_dims, [128, 64])
                    self.assertEqual(tuple(actor.logvar_range), (-10.0, 10.0))
                    self.assertEqual(tuple(actor.distribution_cfg.std_range), (1e-6, 1e3))
                    self.assertEqual((algo.vae_beta, algo.vae_learning_rate), (1.0, 1e-3))
                    self.assertEqual(tuple(algo.learning_rate_range), (1e-5, 1e-2))
                    self.assertEqual((algo.learning_rate_factor, algo.kl_threshold_factor), (1.5, 2.0))
        self.assertNotIn("omni.kit.app", sys.modules)

    def test_dwaq_values_are_task_local(self):
        for cls, fields in (
            (RslRlActorDwaqCfg, "frame_dim history_length vae_hidden_dims logvar_range velocity_dim latent_dim"),
            (
                RslRlAlgorithmDwaqCfg,
                "vae_beta vae_learning_rate learning_rate_range learning_rate_factor kl_threshold_factor",
            ),
            (RslRlOnPolicyRunnerDwaqCfg, "actor algorithm"),
        ):
            for field in fields.split():
                self.assertIs(cls.__dataclass_fields__[field].default, MISSING)
        _, wheel = resolve_task_config(TASK, ENTRY, overrides=["agent.algorithm.vae_beta=0.25"])
        wheel.actor.vae_hidden_dims[0] = 32
        self.assertEqual(wheel.algorithm.vae_beta, 0.25)
        for task in (TASK, TASK.replace("Flat", "Rough"), TASK.replace("wheel", "leg")):
            _, fresh = resolve_task_config(task, ENTRY, overrides=[])
            self.assertEqual(fresh.actor.vae_hidden_dims, [128, 64])
            self.assertEqual(fresh.algorithm.vae_beta, 1.0)

    def test_cli_aliases(self):
        common = [
            "--task", TASK, "--headless", "--logger=wandb", "--log_project_name=LW_test",
            "--load_run", "20261212_test", "--num_envs=4", "physics=newton_mjwarp",
            "--seed=17", "--checkpoint=synthetic.pt", "--agent=" + ENTRY,
        ]
        with (
            patch.object(train, "check_wandb") as preflight,
            patch.object(train, "run_train_cli", return_value=0) as launch,
        ):
            train.main([*common, "--resume", "--max_iterations=7"])
        preflight.assert_called_once_with()
        argv, = launch.call_args.args
        self.assertEqual(argv[:2], ["--rl_library", "rsl_rl"])
        for backend, options in ((train_rsl_rl, argv[2:]), (play.play_rsl_rl, cli_args.native_argv(common))):
            with self.subTest(backend=backend.__name__), patch.object(sys, "argv", ["test"]):
                args = backend._parse_args(options)
                self.assertIn("visualizer=none", sys.argv)
                env, agent = resolve_task_config(args.task, args.agent)
                agent = cli_args_rsl_rl.update_rsl_rl_cfg(agent, args)
                self.assertEqual(type(env.sim.physics).__name__, "NewtonCfg")
                self.assertEqual(args.num_envs, 4)
                self.assertEqual((agent.seed, args.checkpoint, args.agent), (17, "synthetic.pt", ENTRY))
                self.assertEqual((agent.logger, agent.wandb_project), ("wandb", "LW_test"))
                self.assertEqual(agent.load_run, "20261212_test")
                self.assertEqual(agent.resume, backend is train_rsl_rl)
                if backend is train_rsl_rl:
                    self.assertEqual(args.max_iterations, 7)

    def test_legacy_ppo_checkpoint_message(self):
        with patch.object(train, "run_train_cli", side_effect=KeyError("actor_state_dict")):
            with self.assertRaisesRegex(ValueError, "Convert legacy weights"):
                train.main(["--task", TASK.replace("wheel-Dwaq", "leg-normal-ppo")])

    def test_play_selection_and_export_guard(self):
        play_id = TASK.replace("-v0", "-Play-v0")
        for task in (TASK, play_id):
            self.assertEqual(play.play_task(task, False), play_id)
            self.assertEqual(play.play_task(task, True), TASK)
        for use_training_cfg in (False, True):
            with (
                patch.object(sys, "argv", ["test"]),
                patch.object(play.play_rsl_rl, "_resolve_checkpoint", return_value="synthetic.pt") as select,
                patch.object(play.lw_playback, "read_checkpoint", return_value={"actor_state_dict": {}}) as read,
                patch.object(play, "launch_simulation"),
                patch.object(play, "create_isaaclab_env") as make,
                patch.object(play, "wrap_rsl_rl_env"),
                patch.object(play, "create_rsl_rl_runner") as build,
                patch.object(play.play_rsl_rl, "play_policy") as run,
                patch.object(play, "export_policy") as export,
                patch.object(play, "close_env"),
            ):
                flags = ["--train_env_cfg"] if use_training_cfg else []
                play.main(["--task", TASK, "--headless", "--max_steps=2", *flags])
                task, cfg, _ = make.call_args.args
                self.assertEqual(task, TASK if use_training_cfg else play_id)
                strategy = cfg.events.randomize_actuator_delays.params["strategy"]
                self.assertEqual(strategy, "random" if use_training_cfg else "off")
                self.assertEqual(select.call_args.args[0].task, TASK)
                self.assertEqual(read.call_args.args[1], TASK)
                build.return_value.alg.load.assert_called_once_with(read.return_value, load_cfg={"actor": True},
                                                                    strict=True)
                self.assertEqual(run.call_args.kwargs["max_steps"], 2)
                export.assert_not_called()
        mock_runner = Mock()
        with self.assertRaises(FileExistsError):
            play.export_policy(mock_runner, Path.cwd())
        mock_runner.export_policy_to_jit.assert_not_called()
        mock_runner.export_policy_to_onnx.assert_not_called()

    def test_keyboard_configuration(self):
        cfg, _ = resolve_task_config(TASK, ENTRY, overrides=[])
        keys = {"KeyW", "KeyE"}
        play.keyboard_commands(cfg, keys)
        self.assertEqual(cfg.scene.num_envs, 1)
        self.assertEqual((cfg.viewer.origin_type, cfg.viewer.asset_name), ("asset_root", "robot"))
        commands = cfg.observations.policy.velocity_commands.func
        env = SimpleNamespace(device="cpu")
        ranges = cfg.commands.base_velocity.ranges
        expected = torch.tensor([[ranges.lin_vel_x[1], 0.0, -ranges.ang_vel_z[1]]])
        torch.testing.assert_close(commands(env), expected)
        keys.clear()
        torch.testing.assert_close(commands(env), torch.zeros_like(expected))


if __name__ == "__main__":
    unittest.main()
