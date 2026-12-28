# SPDX-License-Identifier: Apache-2.0
"""Exercise the LW shell and native playback configuration without starting simulation."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
import torch

import robot_lab.tasks  # noqa: F401
from scripts.reinforcement_learning.rsl_rl import lw_playback, play
from scripts.tests.test_lw_amp_algorithm import build as build_amp
from scripts.tests.test_lw_dwaq_model import build_runner
from scripts.tests.test_lw_roa_model import build_runner as build_roa

ROOT = Path(__file__).resolve().parents[2]
PLAY = "scripts/reinforcement_learning/rsl_rl/play.py"
TASK = "RobotLab-Isaac-Velocity-Flat-LW-leg-Dwaq-v0"
PRESETS = (
    ([], "OvPhysxCfg", "newton"),
    (["--physics", "ovphysx", "--headless"], "OvPhysxCfg", "none"),
    (["--physics=newton_mjwarp", "--viz", "newton_rtx"], "NewtonCfg", "newton_rtx"),
)


def shell(name, *flags):
    # Intercept exec even when invoked outside the repository. Keep argument boundaries intact.
    script = ROOT / "scripts" / f"start_{name}.sh"
    capture = r'''exec() { printf '%s\0' "$PWD" "$@"; }; source "$0" "$@"'''
    return subprocess.run(["bash", "-c", capture, str(script), *flags], cwd=ROOT.parent,
                          capture_output=True, text=True, timeout=10)


def arguments(name, *flags):
    result = shell(name, *flags)
    parts = result.stdout.split("\0")
    if result.returncode or parts[:3] != [str(ROOT), "python", PLAY] or parts[-1]:
        raise AssertionError((parts, result.stderr))
    return parts[3:-1]


def resolve(argv):
    with patch.object(sys, "argv", ["play.py"]), patch.object(play, "launch_simulation") as launch:
        options, args, cfg, agent = play.prepare_playback(argv)
        launch.assert_not_called()
    cfg.validate()
    agent.validate()
    return options, args, cfg, agent


def velocity_matrix():
    tasks = sorted(t for t in gym.registry if play.cli_args.is_lw_velocity(t) and "-Play-" not in t)
    for task in tasks:
        terrain, kind = task.split("-")[3], task.split("-")[5]
        method = "-".join(task.split("-")[6:-1])
        flags = ["--type", kind, "--terrain=" + terrain, "--method", method]
        for preset, physics, viz in PRESETS:
            argv = arguments("play", *flags, *preset, "--checkpoint", "/fixture path/model_1.pt", "--max_steps=5")
            options, args, cfg, agent = resolve(argv)
            role = "student" if method == "student" else "actor"
            model = lw_playback._policy_schema(task, cfg, agent, role)
            if (argv[0] != "--task=" + task or args.task != task.replace("-v0", "-Play-v0")
                    or type(cfg.sim.physics).__name__ != physics or cfg.scene.num_envs != 500
                    or bool(cfg.sim.visualizer_cfgs[0].backend) != (viz != "none")
                    or args.checkpoint != "/fixture path/model_1.pt" or options.max_steps != 5
                    or options.export_dir is not None or getattr(cfg, "amp_rsi", None) is not None
                    or not all(t.is_meta for t in model.state_dict().values())):
                raise AssertionError((task, argv, args))
            yield dict(task=task, play=args.task, argv=argv, physics=physics, viz=viz, num_envs=cfg.scene.num_envs,
                       role=role, model=type(model).__name__, tensors=len(model.state_dict()),
                       experiment=agent.experiment_name, amp_rsi=False, export=False)


INVALID = (
    ["--num_envs=0"], ["--max_steps=-1"], ["--keyboard", "--num_envs=2"], ["--headless", "--keyboard"],
    ["--headless", "--viz=newton"], ["--motion-mode=nominal_start"], ["--show-reference"], ["--resume"],
    ["--export_dir="], ["--export_dir", "--export_dir=x"], ["--video", "--max_steps=3", "--video_length=4"],
    ["--viz=kit"], ["--physics=physx"], ["--logger=tensorboard"], ["--task=" + TASK],
)


class PlaybackLauncherTests(unittest.TestCase):
    def test_all_velocity_registrations(self):
        rows = list(velocity_matrix())
        self.assertEqual(len(rows), 63)
        self.assertEqual(len({row["play"] for row in rows}), 21)
        self.assertNotIn("omni.kit.app", sys.modules)

    def test_shell_defaults_boundaries_and_rejections(self):
        self.assertEqual(arguments("play"), ["--task=" + TASK])
        tail = ["--checkpoint=run name/model_10.pt", "--export_dir", "my path", "--real-time", "--num_envs=3"]
        self.assertEqual(arguments("play", "--", *tail), ["--task=" + TASK, *tail])
        for flags in (["--terrain", "Dynamic"], ["--type=wheel-dynamic"], ["--method"], ["--method=student"],
                      ["--type=wheel", "--method=normal-ppo"], ["--terrain=Rough", "--method=CommandAmp"],
                      ["--", "--task=x"], ["--method=Unknown"]):
            with self.subTest(flags=flags):
                self.assertEqual(shell("play", *flags).returncode, 2)

    def test_native_flags_and_defaults(self):
        options, args, cfg, agent = resolve(arguments(
            "play", "--method=Amp", "--keyboard", "--real-time", "--seed=19", "--load_run", "run name",
            "--export_dir", "physics=newton_mjwarp", "agent.use_velocity_estimation=false",
        ))
        self.assertIs(options.export_dir, True)
        self.assertTrue(args.real_time)
        self.assertEqual((cfg.seed, cfg.scene.num_envs, agent.load_run), (19, 1, "run name"))
        self.assertEqual(type(cfg.sim.physics).__name__, "NewtonCfg")
        self.assertNotIn("_velocity", agent.experiment_name)
        self.assertIsNone(cfg.amp_rsi)
        options, args, cfg, _ = resolve(arguments(
            "play", "--train_env_cfg", "--headless", "--num_envs", "7", "--video", "--max_steps", "16",
            "--export_dir=path with spaces",
        ))
        self.assertEqual((args.task, args.video_length, cfg.scene.num_envs), (TASK, 16, 7))
        self.assertEqual(options.export_dir, "path with spaces")
        self.assertEqual(cfg.events.randomize_actuator_delays.params["strategy"], "random")

    def test_invalid_options_before_checkpoint_lookup(self):
        with (patch.object(play.play_rsl_rl, "_resolve_checkpoint") as lookup, patch.object(sys, "argv", ["test"]),
              patch.object(play, "launch_simulation") as launch, redirect_stderr(io.StringIO())):
            for flags in INVALID:
                with self.subTest(flags=flags), self.assertRaises(SystemExit):
                    play.main(["--task", TASK, *flags])
            with self.assertRaises(SystemExit):
                play.main(["--task", TASK.replace("leg", "wheel-dynamic")])
            lookup.assert_not_called()
            launch.assert_not_called()

    def test_real_synthetic_runner_checkpoints(self):
        for method, build in (("Dwaq", lambda: build_runner("leg-Dwaq")), ("Roa", build_roa),
                              ("Amp", lambda: build_amp(inference=True))):
            with self.subTest(method=method), tempfile.TemporaryDirectory() as tmp:
                task = TASK.replace("Dwaq", method)
                _, args, cfg, agent = resolve(["--task", task, "--headless"])
                runner, _ = build()
                path = Path(tmp) / "model_7.pt"
                data = runner.alg.save()
                torch.save(data, path)
                state = lw_playback.read_checkpoint(path, task, args.agent, cfg, agent, "actor")
                runner.alg.load(state, load_cfg={"actor": True}, strict=True)
                if method == "Amp":
                    self.assertIsNone(runner.alg.expert)
                    data["amp_contract"]["algorithm"] = "CommandAmpPPO"
                elif method == "Roa":
                    data["use_velocity_estimation"] = False
                else:
                    data["actor_state_dict"].pop(next(iter(data["actor_state_dict"])))
                torch.save(data, path)
                with self.assertRaises(ValueError):
                    lw_playback.read_checkpoint(path, task, args.agent, cfg, agent, "actor")

    def test_selected_run_and_export_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "run name"
            run.mkdir()
            checkpoint = run / "model_42.pt"
            checkpoint.touch()
            self.assertIsNone(lw_playback.export_directory(None, checkpoint))
            self.assertEqual(lw_playback.export_directory(True, checkpoint), run / "exported")
            self.assertEqual(lw_playback.export_directory(str(run / "custom"), checkpoint), run / "custom")
            self.assertFalse((run / "exported").exists())
            (run / "exported").mkdir()
            with (patch.object(sys, "argv", ["play.py"]), patch.object(play, "launch_simulation") as launch,
                  self.assertRaises(FileExistsError)):
                play.main(["--task", TASK, "--checkpoint", str(checkpoint), "--export_dir"])
            launch.assert_not_called()
            self.assertEqual(list((run / "exported").iterdir()), [])
            _, args, cfg, agent = resolve(["--task", TASK])
            (run / "run.json").write_text(json.dumps({"task": TASK, "library": "rsl_rl"}))
            (run / "params").mkdir()
            (run / "params/agent.yaml").write_text("class_name: OnPolicyRunner\nalgorithm:\n  class_name: PPO\n")
            with self.assertRaisesRegex(ValueError, "algorithm"):
                lw_playback.read_checkpoint(checkpoint, TASK, args.agent, cfg, agent, "actor")


if __name__ == "__main__":
    unittest.main()
