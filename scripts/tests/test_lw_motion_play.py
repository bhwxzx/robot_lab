# SPDX-License-Identifier: Apache-2.0
"""Check both tracking tasks, the native loop and synthetic policy exports on CPU."""

import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import onnx
import torch
from isaaclab.app.sim_launcher import validate_launch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.envs.common import ViewerCfg, _apply_deprecated_viewer_cfg
from onnx.reference import ReferenceEvaluator
from tensordict import TensorDict

from scripts.reinforcement_learning.rsl_rl import play, play_beyondmimic
from scripts.tests.test_lw_play_launchers import PRESETS, TASK, arguments, resolve, shell

MOTION = "RobotLab-Isaac-BeyondMimic-Flat-LW-leg-v0"
MODES = ("nominal_start", "randomized_start", "randomized_phase")


def motion_matrix():
    for kind in ("leg", "wheel"):
        for mode in MODES:
            for preset, physics, viz in PRESETS:
                flags = ["--type", kind, "--", *preset, "--motion-mode", mode, "--show-reference"]
                argv = arguments("play_beyondmimic", *flags)
                options, args, cfg, agent = resolve(argv)
                motion = cfg.commands.motion
                randomized = mode != "nominal_start"
                strategy = cfg.events.randomize_actuator_delays.params["strategy"]
                if (args.task != MOTION.replace("leg", kind) or cfg.scene.num_envs != 1
                        or not motion.debug_vis or motion.sampling_diagnostics_dir is not None
                        or type(cfg.sim.physics).__name__ != physics
                        or bool(cfg.sim.visualizer_cfgs[0].backend) != (viz != "none")
                        or options.motion_mode != mode or motion.fixed_start != (mode != "randomized_phase")
                        or cfg.observations.policy.enable_corruption != randomized
                        or strategy != ("random" if randomized else "off") or bool(motion.pose_range) != randomized
                        or bool(motion.velocity_range) != randomized or cfg.viewer != ViewerCfg()):
                    raise AssertionError((args.task, mode, strategy, physics))
                path = Path(motion.motion_file)
                yield dict(task=args.task, mode=mode, argv=argv, physics=physics, viz=viz,
                           fixed_start=motion.fixed_start, corruption=cfg.observations.policy.enable_corruption,
                           delay=strategy, reference=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           debug_vis=motion.debug_vis, experiment=agent.experiment_name, num_envs=cfg.scene.num_envs)


def synthetic_runner():
    _, _, cfg, agent = resolve(["--task", MOTION, "--device=cpu", "--headless"])
    obs = TensorDict({"policy": torch.randn(1, 590), "critic": torch.randn(1, 146)}, batch_size=[1])
    actions = []

    def step(action):
        actions.append(action.clone())
        return obs, torch.zeros(1), torch.tensor([len(actions) == 1]), {}

    raw = SimpleNamespace(device="cpu", step_dt=0.02, sim=SimpleNamespace(visualizers=[]))
    env = SimpleNamespace(get_observations=lambda: obs, cfg=cfg, num_actions=10, num_envs=1, unwrapped=raw, step=step)
    with contextlib.redirect_stdout(io.StringIO()):
        runner = play.create_rsl_rl_runner(env, agent, inference=True)
    return runner, env, actions


@torch.no_grad()
def check_export(root: Path, custom: bool):
    """Exercise the full native CPU playback loop on a one-env TensorDict fixture."""
    torch.manual_seed(137)
    runner, env, actions = synthetic_runner()
    obs = env.get_observations()
    expected = runner.get_inference_policy()(obs)
    run = root / "fixture run"
    run.mkdir()
    (run / "run.json").write_text(json.dumps({"task": MOTION, "library": "rsl_rl",
                                             "metadata": {"agent": "rsl_rl_cfg_entry_point"}}))
    checkpoint = run / "model_3.pt"
    torch.save(runner.alg.save(), checkpoint)
    directory = root / "my exports" if custom else run / "exported"
    argv = ["--task", MOTION, "--device=cpu", "--headless", "--max_steps=2",
            "--checkpoint", str(checkpoint), "--export_dir"]
    if custom:
        argv.append(str(directory))
    with (patch.object(sys, "argv", ["play.py"]), patch.object(play, "launch_simulation") as launch,
          patch.object(play, "create_isaaclab_env", return_value=env),
          patch.object(play, "wrap_rsl_rl_env", return_value=env), patch.object(play, "close_env") as close):
        play_beyondmimic.main(argv)
        close.assert_called_once_with(env)
        if len(actions) != 2 or (run / "exported").exists() == custom:
            raise AssertionError((len(actions), directory))
        for action in actions:
            torch.testing.assert_close(action, expected, rtol=0, atol=0)
        before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.iterdir()}
        try:
            play.main(argv)
        except FileExistsError:
            pass
        else:
            raise AssertionError("Existing export accepted")
        launch.assert_called_once()
        if before != {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.iterdir()}:
            raise AssertionError("Modified an existing export")
    jit = torch.jit.load(str(directory / "policy.pt"), map_location="cpu")
    proto = onnx.load(directory / "policy.onnx")
    onnx.checker.check_model(proto)
    entry, = proto.graph.input
    x = obs["policy"]
    result, = ReferenceEvaluator(proto).run(None, {entry.name: x.numpy()})
    jit_result = jit(x)
    onnx_result = torch.from_numpy(result)
    torch.testing.assert_close(jit_result, expected, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(onnx_result, expected, atol=1e-6, rtol=1e-5)
    return dict(custom=custom, directory=str(directory.relative_to(root)), hashes=before, steps=len(actions),
                input=list(x.shape), output=list(expected.shape), overwrite_refused=True,
                max_abs_error_jit=(jit_result - expected).abs().max().item(),
                max_abs_error_onnx=(onnx_result - expected).abs().max().item())


class MotionPlaybackTests(unittest.TestCase):
    def test_modes_and_physics(self):
        self.assertEqual(len(list(motion_matrix())), 18)
        self.assertNotIn("omni.kit.app", sys.modules)

    def test_native_motion_camera(self):
        """Use the native launch configuration and RSL-RL loop with a CPU robot and a simulated window."""
        renderers = {"newton": "opengl", "newton_rtx": "rtx"}
        for kind, physics, viz in product(("leg", "wheel"), ("ovphysx", "newton_mjwarp"), renderers):
            with self.subTest(kind=kind, physics=physics, viz=viz):
                argv = arguments("play_beyondmimic", "--type", kind, "--physics", physics, "--viz", viz,
                                 "--show-reference", "--max_steps=3")
                options, args, cfg, agent = resolve(argv)
                with patch.dict(os.environ, DISPLAY=""):
                    _, kit_sources = validate_launch(cfg, args)
                self.assertFalse(kit_sources)
                view, = cfg.sim.visualizer_cfgs
                self.assertEqual((view.backend.visualizer_type, view.backend.initial_renderer),
                                 ("newton", renderers[viz]))
                initial = view.window.size, view.eye, view.lookat
                _apply_deprecated_viewer_cfg(cfg)
                self.assertEqual((view.window.size, view.eye, view.lookat), initial)
                self._check_camera_loop(argv, options, args, cfg, agent, view)

    def test_headless_motion_video(self):
        # --video adds a capture-only Newton view even without a keyboard event source or a window.
        argv = arguments("play_beyondmimic", "--headless", "--video", "--video_length=3", "--show-reference")
        options, args, cfg, agent = resolve(argv)
        _, kit_sources = validate_launch(cfg, args)
        self.assertFalse(kit_sources)
        view, = cfg.sim.visualizer_cfgs
        self.assertTrue(view.headless)
        with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
            self._check_camera_loop(argv, options, args, cfg, agent, view)

    def _check_camera_loop(self, argv, options, args, cfg, agent, view):
        # Newton stores the last world pose back into its cfg. Offsets must not accumulate between steps.
        view.eye, view.lookat = (2., -2., 1.), (0., 0., 0.25)
        viewer = Mock(cfg=view, sensor_view_selected=False, key_event_source=None)

        def set_view(eye, target):
            view.eye, view.lookat = eye, target

        viewer.set_camera_view.side_effect = set_view
        positions = torch.tensor([[1., 2., 0.5], [99., 99., 99.]])
        robot = SimpleNamespace(data=SimpleNamespace(root_pos_w=SimpleNamespace(torch=positions)))
        env = Mock(spec=ManagerBasedRLEnv, cfg=cfg, sim=Mock(visualizers=[viewer]), num_envs=1, device="cpu",
                   step_dt=cfg.sim.dt * cfg.decimation, max_episode_length=100, scene={"robot": robot},
                   obs_buf={"policy": torch.zeros(1, 590)}, action_manager=SimpleNamespace(total_action_dim=10))
        env.unwrapped = env
        env.reset.return_value = env.obs_buf, {}
        moves = iter(((2., False, False), (3., True, False), (-5., False, True)))

        def advance(action):
            x, viewer.sensor_view_selected, done = next(moves)
            positions[0, 0] = x
            return env.obs_buf, torch.ones(1), torch.tensor([done]), torch.tensor([False]), {}

        env.step.side_effect = advance
        with (
            patch.object(play, "prepare_playback", return_value=(options, args, cfg, agent)),
            patch.object(play, "_resolve_checkpoint", return_value="synthetic.pt"),
            patch.object(play.lw_playback, "read_checkpoint", return_value={}),
            patch.object(play, "launch_simulation"), patch.object(play, "close_env") as close,
            patch.object(play, "create_isaaclab_env", return_value=env),
            patch.object(play, "create_rsl_rl_runner") as build, contextlib.redirect_stdout(io.StringIO()),
        ):
            policy = build.return_value.get_inference_policy.return_value
            policy.return_value = torch.zeros(1, 10)
            play.main(argv)
        close.assert_called_once_with(env)
        env.reset.assert_called_once_with()
        self.assertEqual((env.step.call_count, policy.reset.call_count), (3, 3))
        self.assertTrue(cfg.commands.motion.debug_vis)
        env.render.assert_not_called()
        env.sim.render.assert_not_called()
        viewer.set_camera_keys_enabled.assert_not_called()
        self.assertEqual(viewer.set_camera_view.call_args_list, [
            call((3., 0., 1.5), (1., 2., 0.75)),
            call((4., 0., 1.5), (2., 2., 0.75)),
            call((-3., 0., 1.5), (-5., 2., 0.75)),
        ])

    def test_defaults_and_compatibility(self):
        argv = arguments("play_beyondmimic")
        options, args, cfg, _ = resolve(argv)
        self.assertEqual((args.task, options.motion_mode), (MOTION, "nominal_start"))
        self.assertFalse(cfg.commands.motion.debug_vis)
        self.assertIsNone(options.export_dir)
        _, _, cfg, _ = resolve([*argv, "--train_env_cfg"])
        self.assertFalse(cfg.commands.motion.fixed_start)
        self.assertTrue(cfg.observations.policy.enable_corruption)
        with patch.object(play, "main") as main, contextlib.redirect_stderr(io.StringIO()):
            play_beyondmimic.main(argv)
            with self.assertRaises(SystemExit):
                play_beyondmimic.main(["--task", TASK])
            main.assert_called_once_with(argv)

    def test_rejected_before_launch(self):
        for flags in (["--type"], ["--type=wheel-dynamic"], ["--type=arm"], ["--task=x"]):
            self.assertEqual(shell("play_beyondmimic", *flags).returncode, 2)
        with (patch.object(sys, "argv", ["play.py"]), patch.object(play, "launch_simulation") as launch,
              patch.object(play.play_rsl_rl, "_resolve_checkpoint") as lookup, contextlib.redirect_stderr(io.StringIO())):
            for flags in (["--num_envs=2"], ["--keyboard"], ["--motion-mode=invalid"],
                          ["--train_env_cfg", "--motion-mode=nominal_start"]):
                with self.subTest(flags=flags), self.assertRaises(SystemExit):
                    play.main(["--task", MOTION, *flags])
            with self.assertRaises(SystemExit):
                play.main(["--task", MOTION.replace("-v0", "-Play-v0")])
            lookup.assert_not_called()
            launch.assert_not_called()

    def test_bad_weights_and_other_task(self):
        runner, _, _ = synthetic_runner()
        weights = runner.alg.actor.state_dict()
        invalid = torch.tensor([float("nan")])
        with (tempfile.TemporaryDirectory() as tmp, patch.object(sys, "argv", ["play.py"]),
              patch.object(play, "launch_simulation") as launch):
            path = Path(tmp) / "model_1.pt"
            argv = ["--task", MOTION, "--headless", "--checkpoint", str(path), "--export_dir"]
            for data in ({"model_state_dict": weights}, {"student_state_dict": weights},
                         {"actor_state_dict": weights, "student_state_dict": weights},
                         {"actor_state_dict": {"fake": invalid}}):
                torch.save(data, path)
                with self.assertRaises(ValueError):
                    play.main(argv)
            weights[next(iter(weights))].fill_(float("nan"))
            torch.save({"actor_state_dict": weights}, path)
            with self.assertRaisesRegex(ValueError, "Nonfinite"):
                play.main(argv)
            (path.parent / "run.json").write_text(json.dumps({"task": MOTION.replace("leg", "wheel"),
                                                             "library": "rsl_rl"}))
            with self.assertRaisesRegex(ValueError, "run does not match"):
                play.main(argv)
            launch.assert_not_called()
            self.assertFalse((path.parent / "exported").exists())

    def test_native_loop_and_export_readback(self):
        for custom in (False, True):
            with self.subTest(custom=custom), tempfile.TemporaryDirectory() as tmp:
                result = check_export(Path(tmp), custom)
                self.assertEqual(result["output"], [1, 10])


if __name__ == "__main__":
    unittest.main()
