# SPDX-License-Identifier: BSD-3-Clause
"""Resolve the migrated tasks and exercise the launch arguments without starting a simulation."""

import io
import json
import math
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import MISSING
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import gymnasium as gym
import rsl_rl
import torch
from isaaclab.app.sim_launcher import validate_launch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs.common import ViewerCfg, _apply_deprecated_viewer_cfg
from isaaclab.envs.mdp.commands import UniformVelocityCommand
from isaaclab.managers import CommandManager, ObservationGroupCfg, ObservationManager, ObservationTermCfg
from isaaclab.utils.string import callable_to_string
from isaaclab.visualizers import KeyEventSource
from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl, train_rsl_rl
from isaaclab_tasks.utils import resolve_task_config

import robot_lab.tasks  # noqa: F401
from robot_lab.utils.wrappers.rsl_rl import RslRlActorDwaqCfg, RslRlAlgorithmDwaqCfg, RslRlOnPolicyRunnerDwaqCfg
from scripts.reinforcement_learning.rsl_rl import cli_args, play, train
from scripts.tests.test_lw_dwaq_model import build_runner
from scripts.tests.test_lw_play_launchers import arguments, resolve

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
        # Use an actual standalone 6.x runner snapshot, with no run directory or simulator.
        runner, _ = build_runner("wheel-Dwaq")
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "synthetic.pt"
        torch.save({**runner.alg.save(), "iter": 1, "infos": {}}, path)
        common = [
            "--task", TASK, "--headless", "--logger=wandb", "--log_project_name=LW_test",
            "--load_run", "20261212_test", "--num_envs=4", "physics=newton_mjwarp",
            "--seed=17", f"--checkpoint={path}", "--agent=" + ENTRY,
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
                self.assertEqual((agent.seed, args.checkpoint, args.agent), (17, str(path), ENTRY))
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
        for use_training_cfg, evaluate in product((False, True), repeat=2):
            with (
                self.subTest(train_env_cfg=use_training_cfg, evaluate=evaluate),
                patch.object(sys, "argv", ["test"]),
                patch.object(play.play_rsl_rl, "_resolve_checkpoint", return_value="synthetic.pt") as select,
                patch.object(play.lw_playback, "read_checkpoint", return_value={"actor_state_dict": {}}) as read,
                patch.object(play, "launch_simulation"),
                patch.object(play, "create_isaaclab_env") as make,
                patch.object(play, "wrap_rsl_rl_env") as wrap,
                patch.object(play, "create_rsl_rl_runner") as build,
                patch.object(play.play_rsl_rl, "play_policy") as run,
                patch.object(play.play_rsl_rl, "score_policy") as score,
                patch.object(play, "export_policy") as export,
                patch.object(play, "close_env"),
            ):
                flags = ["--train_env_cfg"] if use_training_cfg else []
                flags.append("--evaluate" if evaluate else "--max_steps=2")
                play.main(["--task", TASK, "--headless", *flags])
                self.assertIs(wrap.call_args.args[0], make.return_value)
                task, cfg, _ = make.call_args.args
                self.assertEqual(task, TASK if use_training_cfg else play_id)
                self.assertEqual(
                    cfg.commands.base_velocity.to_dict()["class_type"], callable_to_string(UniformVelocityCommand)
                )
                strategy = cfg.events.randomize_actuator_delays.params["strategy"]
                self.assertEqual(strategy, "random" if use_training_cfg else "off")
                self.assertEqual(select.call_args.args[0].task, TASK)
                self.assertEqual(read.call_args.args[1], TASK)
                build.return_value.alg.load.assert_called_once_with(read.return_value, load_cfg={"actor": True},
                                                                    strict=True)
                if evaluate:
                    score.assert_called_once()
                    run.assert_not_called()
                else:
                    score.assert_not_called()
                    self.assertEqual(run.call_args.kwargs["max_steps"], 2)
                export.assert_not_called()
        mock_runner = Mock()
        with self.assertRaises(FileExistsError):
            play.export_policy(mock_runner, Path.cwd())
        mock_runner.export_policy_to_jit.assert_not_called()
        mock_runner.export_policy_to_onnx.assert_not_called()

    def _keyboard_env(self, task, cfg, args, **kwargs):
        """Keep the native command manager and RSL-RL wrapper, with no simulator or real window."""
        self.assertEqual(cfg.scene.num_envs, 1)
        self.assertIsNone(cfg.terminations.time_out)
        self.assertIs(cfg.commands.base_velocity.class_type, play.KeyboardVelocityCommand)
        viewer = Mock(key_event_source=KeyEventSource(), sensor_view_selected=False)
        other = Mock(key_event_source=KeyEventSource(), sensor_view_selected=False)
        sim = Mock(visualizers=[Mock(key_event_source=None), viewer, other])
        sim.is_playing.return_value = True
        data = SimpleNamespace(
            root_pos_w=SimpleNamespace(torch=torch.tensor([[1., 2., 0.75]])),
            heading_w=SimpleNamespace(torch=torch.zeros(1)),
            root_quat_w=SimpleNamespace(torch=torch.tensor([[0., 0., 0., 1.]])),
            root_lin_vel_b=SimpleNamespace(torch=torch.zeros(1, 3)),
            root_ang_vel_b=SimpleNamespace(torch=torch.zeros(1, 3)),
        )
        data.root_lin_vel_w, data.root_ang_vel_w = data.root_lin_vel_b, data.root_ang_vel_b
        env = Mock(
            spec=ManagerBasedRLEnv, cfg=cfg, sim=sim, num_envs=1, device="cpu", extras={},
            scene={"robot": SimpleNamespace(data=data)}, step_dt=cfg.sim.dt * cfg.decimation, max_episode_length=100,
        )
        env.unwrapped = env
        env.command_manager = CommandManager(cfg.commands, env)
        env.action_manager = SimpleNamespace(total_action_dim=10)
        env.obs_buf = {"policy": torch.zeros(1, 3)}
        env.reset.return_value = env.obs_buf, env.extras
        env.step.return_value = env.obs_buf, torch.ones(1), torch.tensor([False]), torch.tensor([False]), env.extras
        return env

    def test_keyboard_configuration(self):
        # Exercise the viewer subscription and native command lifecycle without a simulator.
        def exercise(raw, policy, args, cfg, **kwargs):
            env = raw.unwrapped
            _, viewer, other_viewer = env.sim.visualizers
            viewer.set_camera_keys_enabled.assert_called_once_with(False)
            source = viewer.key_event_source
            manager = env.command_manager
            command = manager.get_term("base_velocity")
            ranges = command.cfg.ranges
            other = cfg.observations.teacher if hasattr(cfg.observations, "teacher") else cfg.observations.critic

            def check(x=0., y=0., yaw=0.):
                expected = torch.tensor([[x, y, yaw]])
                torch.testing.assert_close(manager.get_command("base_velocity"), expected)
                self.assertEqual(command.is_standing_env.item(), not any((x, y, yaw)))
                for group in (cfg.observations.policy, other):
                    term = group.velocity_commands
                    torch.testing.assert_close(term.func(env, **term.params), expected)
                # A robot moving exactly as commanded should receive full tracking rewards.
                data = env.scene["robot"].data
                data.root_lin_vel_w.torch[:, :2] = expected[:, :2]
                data.root_ang_vel_w.torch[:, 2] = yaw
                for term in (cfg.rewards.track_lin_vel_xy_exp, cfg.rewards.track_ang_vel_z_exp):
                    if term is not None:
                        torch.testing.assert_close(term.func(env, **term.params), torch.ones(1))

            manager.reset()
            check()
            other_viewer.key_event_source._emit_key("KeyS", True)
            manager.compute(0.02)
            check()
            for key in ("KeyW", "KeyW", "KeyA", "KeyQ"):
                source._emit_key(key, True)
            check()  # The action in flight still belongs to the previous command.
            manager.compute(0.02)
            check(ranges.lin_vel_x[1], ranges.lin_vel_y[1], ranges.ang_vel_z[1])
            for key in ("KeyS", "KeyD", "KeyE"):
                source._emit_key(key, True)
            manager.compute(0.02)
            check()
            for key in ("KeyW", "KeyA", "KeyQ"):
                source._emit_key(key, False)
            manager.reset(torch.tensor([0]))
            check(ranges.lin_vel_x[0], ranges.lin_vel_y[0], ranges.ang_vel_z[0])
            command.time_left.zero_()
            manager.compute(0.02)
            check(ranges.lin_vel_x[0], ranges.lin_vel_y[0], ranges.ang_vel_z[0])
            source._emit_focus_lost()
            manager.compute(0.02)
            check()
            source._emit_key("KeyW", True)
            manager.compute(0.02)
            check(ranges.lin_vel_x[1])
            source._emit_key("KeyW", False)
            manager.compute(0.02)
            check()

        for task, flags in (
            (TASK, []),
            (TASK, ["--free-camera"]),
            (TASK.replace("wheel", "leg"), ["--train_env_cfg"]),
            (TASK.replace("Flat-LW-wheel-Dwaq", "Rough-LW-leg-student"), []),
        ):
            with (
                self.subTest(task=task, flags=flags), patch.object(sys, "argv", ["test"]),
                patch.object(play.play_rsl_rl, "_resolve_checkpoint", return_value="synthetic.pt"),
                patch.object(play.lw_playback, "read_checkpoint", return_value={}),
                patch.object(play, "launch_simulation"), patch.object(play, "close_env") as close,
                patch.object(play, "create_isaaclab_env", side_effect=self._keyboard_env),
                patch.object(play, "create_rsl_rl_runner"),
                patch.object(play.play_rsl_rl, "play_policy", side_effect=exercise) as run,
            ):
                play.main(["--task", task, "--keyboard", "--max_steps=10", *flags])
                run.assert_called_once()
                close.assert_called_once()
                env, = close.call_args.args
                first, viewer, other = env.sim.visualizers
                for unused in (first, other):
                    unused.set_camera_view.assert_not_called()
                    unused.set_camera_keys_enabled.assert_not_called()
                self.assertEqual(env.cfg.viewer, ViewerCfg())
                self.assertEqual(viewer.set_camera_keys_enabled.call_args_list, [call(False), call(True)])
                if "--free-camera" in flags:
                    self.assertIs(run.call_args.args[0].env, env)
                    viewer.set_camera_view.assert_not_called()
                else:
                    viewer.set_camera_view.assert_called_once_with((-2., 2., 1.25), (1., 2., 0.75))
                # Closing playback unsubscribes even when the window remains open.
                viewer.key_event_source._emit_key("KeyW", True)
                env.command_manager.compute(0.02)
                torch.testing.assert_close(env.command_manager.get_command("base_velocity"), torch.zeros(1, 3))

    def test_keyboard_camera_matrix(self):
        """Drive each registered velocity agent through the native RSL-RL loop on CPU."""
        tasks = sorted(t for t in gym.registry if cli_args.is_lw_velocity(t) and "-Play-" not in t)
        entries = [(t, key) for t in tasks for key in gym.spec(t).kwargs if key.startswith("rsl_rl_")]
        self.assertEqual((len(tasks), len(entries)), (21, 22))
        physics_types = {"ovphysx": "OvPhysxCfg", "newton_mjwarp": "NewtonCfg"}
        renderers = {"newton": "opengl", "newton_rtx": "rtx"}
        for (task, entry), physics, viz in product(entries, physics_types, renderers):
            with self.subTest(task=task, agent=entry, physics=physics, viz=viz):
                parts = task.split("-")
                argv = arguments(
                    "play", "--type", parts[5], "--terrain", parts[3], "--method", "-".join(parts[6:-1]),
                    "--agent", entry, "--physics", physics, "--viz", viz, "--keyboard", "--max_steps=2",
                )
                options, args, cfg, agent = resolve(argv)
                self.assertTrue(options.keyboard)
                self.assertFalse(options.free_camera)
                self.assertEqual((args.task, args.agent, args.checkpoint),
                                 (task.replace("-v0", "-Play-v0"), entry, "latest"))
                self.assertEqual(type(cfg.sim.physics).__name__, physics_types[physics])
                with patch.dict(os.environ, DISPLAY=""):
                    _, kit_sources = validate_launch(cfg, args)
                self.assertFalse(kit_sources)
                visualizer, = cfg.sim.visualizer_cfgs
                initial_view = visualizer.window.size, visualizer.eye, visualizer.lookat
                self.assertFalse(visualizer.headless)
                self.assertEqual((visualizer.backend.visualizer_type, visualizer.backend.initial_renderer),
                                 ("newton", renderers[viz]))
                with (
                    patch.object(play, "prepare_playback", return_value=(options, args, cfg, agent)),
                    patch.object(play, "_resolve_checkpoint", return_value="synthetic.pt"),
                    patch.object(play.lw_playback, "read_checkpoint", return_value={}),
                    patch.object(play, "launch_simulation"), patch.object(play, "close_env") as close,
                    patch.object(play, "create_isaaclab_env", side_effect=self._keyboard_env),
                    patch.object(play, "create_rsl_rl_runner") as build, redirect_stdout(io.StringIO()),
                ):
                    policy = build.return_value.get_inference_policy.return_value
                    policy.return_value = torch.ones(1, 10)
                    play.main(argv)
                env, = close.call_args.args
                # Scene creation forwards any non-default legacy ViewerCfg into both Newton renderers.
                _apply_deprecated_viewer_cfg(env.cfg)
                self.assertEqual((visualizer.window.size, visualizer.eye, visualizer.lookat), initial_view)
                env.reset.assert_called_once_with()
                self.assertEqual((env.step.call_count, policy.reset.call_count), (2, 2))
                env.render.assert_not_called()
                env.sim.render.assert_not_called()
                viewer = env.sim.visualizers[1]
                self.assertEqual(viewer.set_camera_keys_enabled.call_args_list, [call(False), call(True)])
                self.assertEqual(viewer.set_camera_view.call_args_list, [call((-2., 2., 1.25), (1., 2., 0.75))] * 3)
        self.assertNotIn("omni.kit.app", sys.modules)

    def test_keyboard_camera_motion_and_resets(self):
        # A control step of one half-life makes the expected intermediate poses simple.
        raw = gym.Env()
        raw.step_dt = 0.1 * math.log(2)
        data = SimpleNamespace(
            root_pos_w=SimpleNamespace(torch=torch.tensor([[0., 0., 1.], [99., 99., 99.]])),
            heading_w=SimpleNamespace(torch=torch.tensor([0., -2.])),
        )
        raw.scene = {"robot": SimpleNamespace(data=data)}
        raw.reset = Mock(return_value=({"policy": torch.zeros(2, 3)}, {}))
        raw.step = Mock()
        viewer = Mock(sensor_view_selected=False)
        env = play.KeyboardFollowCamera(raw, viewer)
        action = torch.ones(2, 10)

        def move(position, heading, *, terminated=False, truncated=False):
            obs, info = raw.reset.return_value
            result = (obs, torch.ones(2), torch.tensor([terminated, True]), torch.tensor([truncated, False]), info)

            def advance(received):
                self.assertIs(received, action)
                data.root_pos_w.torch[0] = torch.tensor(position)
                data.heading_w.torch[0] = heading
                return result

            raw.step.side_effect = advance
            self.assertIs(env.step(action), result)

        def check_view(target, heading):
            x, y, z = target
            eye = (x - 3 * math.cos(heading), y - 3 * math.sin(heading), z + 0.5)
            torch.testing.assert_close(viewer.set_camera_view.call_args.args, (eye, target), atol=1e-6, rtol=0)

        self.assertIs(env.reset(seed=7), raw.reset.return_value)
        raw.reset.assert_called_once_with(seed=7)
        check_view((0., 0., 1.), 0.)
        move((2., 0., 1.), 0.)  # A reset of env 1 must not interrupt env 0's smoothing.
        check_view((1., 0., 1.), 0.)
        move((2., 1., 2.), math.pi / 2)
        check_view((1.5, 0.5, 1.5), math.pi / 4)
        env.reset()
        check_view((2., 1., 2.), math.pi / 2)
        move((2., 1., 2.), 0.)  # Turn in place.
        check_view((2., 1., 2.), math.pi / 4)
        move((-5., 3., 1.), math.pi - 0.1, terminated=True)
        check_view((-5., 3., 1.), math.pi - 0.1)
        move((-5., 3., 1.), -math.pi + 0.1)
        check_view((-5., 3., 1.), math.pi)
        move((7., 0., 2.), -math.pi / 2, truncated=True)
        check_view((7., 0., 2.), -math.pi / 2)

        viewer.sensor_view_selected = True
        viewer.set_camera_view.reset_mock()
        move((20., 1., 0.), 0.)
        viewer.set_camera_view.assert_not_called()
        viewer.sensor_view_selected = False
        move((25., 2., 0.), 1.)
        check_view((25., 2., 0.), 1.)
        viewer.sensor_view_selected = True
        env.reset()
        viewer.set_camera_view.assert_called_once()

    def test_free_camera_requires_keyboard(self):
        argv = arguments("play", "--keyboard", "--free-camera")
        self.assertTrue(resolve(argv)[0].free_camera)
        with (patch.object(play, "_resolve_checkpoint") as lookup, patch.object(sys, "argv", ["play.py"]),
              redirect_stderr(io.StringIO())):
            for flags in (["--free-camera"], ["--keyboard", "--free-camera", "--evaluate"],
                          ["--keyboard", "--free-camera", "--headless"]):
                with self.subTest(flags=flags), self.assertRaises(SystemExit):
                    play.main(["--task", TASK, *flags])
            lookup.assert_not_called()


if __name__ == "__main__":
    unittest.main()
