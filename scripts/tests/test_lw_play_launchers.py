# SPDX-License-Identifier: Apache-2.0
"""Exercise the LW shell and native playback configuration without starting simulation."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
from contextlib import chdir, redirect_stderr
from functools import partial
from itertools import product
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
import torch
from isaaclab.cloner import expand_env_regex_ns
from isaaclab.utils.io import dump_yaml
from isaaclab_tasks.utils import resolve_task_config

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
    ["--agent=env_cfg_entry_point"], ["--agent=rsl_rl_velocity_cfg_entry_point"],
    ["--agent=rsl_rl_cfg_entry_point", "--agent", "rsl_rl_cfg_entry_point"],
    ["--tas=" + TASK], ["--agent=unknown", "--agen=rsl_rl_cfg_entry_point"],
)


class PlaybackLauncherTests(unittest.TestCase):
    def test_shadowed_package_rejected_before_playback_imports(self):
        # Suite discovery has already imported RSL-RL. Intercept its first import in a fresh process.
        probe = r"""
import runpy
import sys
from importlib.machinery import ModuleSpec
from pathlib import Path

class Shadow:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "rsl_rl":
            return ModuleSpec(fullname, self, origin="shadow/rsl_rl/__init__.py", is_package=True)

    def create_module(self, spec):
        raise AssertionError("attempted to import the shadow package")

sys.meta_path.insert(0, Shadow())
script = Path(sys.argv[1])
sys.path.insert(0, str(script.parent))
sys.argv = [str(script), "--help"]
runpy.run_path(str(script), run_name="__main__")
"""
        for entry in ("play.py", "play_beyondmimic.py", "lw_playback.py"):
            with self.subTest(entry=entry):
                script = (ROOT / PLAY).with_name(entry)
                result = subprocess.run([sys.executable, "-B", "-c", probe, str(script)], cwd=ROOT,
                                        capture_output=True, text=True, timeout=30)
                if entry == "lw_playback.py":
                    # Importing the standalone helpers should leave RSL-RL unloaded.
                    self.assertEqual(result.returncode, 0, result.stderr)
                else:
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn("PYTHONPATH", result.stderr)

    def test_wrong_runtime_blocks_playback_and_standalone_checks(self):
        with (patch("importlib.util.find_spec", return_value=None),
              patch.object(play.play_rsl_rl, "_resolve_checkpoint") as lookup,
              patch.object(play, "launch_simulation") as launch,
              patch.object(torch, "load") as load, patch.object(lw_playback, "_check_metadata") as metadata):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as rejected:
                play.main(["--task", TASK])
            self.assertEqual(rejected.exception.code, 2)
            with self.assertRaisesRegex(ValueError, "PYTHONPATH"):
                lw_playback.read_checkpoint(Path("model.pt"), TASK, "rsl_rl_cfg_entry_point", None, None, "actor")
            with self.assertRaisesRegex(ValueError, "PYTHONPATH"):
                lw_playback._policy_schema(TASK, None, None, "actor")
            lookup.assert_not_called()
            launch.assert_not_called()
            metadata.assert_not_called()
            load.assert_not_called()

    def test_all_velocity_registrations(self):
        rows = list(velocity_matrix())
        self.assertEqual(len(rows), 63)
        self.assertEqual(len({row["play"] for row in rows}), 21)
        self.assertNotIn("omni.kit.app", sys.modules)

    def test_velocity_training_and_play_match_saved_snapshots(self):
        tasks = sorted(t for t in gym.registry if play.cli_args.is_lw_velocity(t) and "-Play-" not in t)
        entries = [(t, key) for t in tasks for key in gym.spec(t).kwargs if key.startswith("rsl_rl_")]
        self.assertEqual((len(tasks), len(entries)), (21, 22))
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            for (task, entry), backend in product(entries, ("ovphysx", "newton_mjwarp")):
                train, trained = resolve_task_config(task, entry, overrides=["physics=" + backend])
                if "-LW-wheel-" in task:
                    # The training launcher dumps env.yaml after the scene expands namespace macros.
                    expand = partial(expand_env_regex_ns, env_template=train.scene.clone_cfg.clone_template)
                    train.scene.robot.prim_path = expand(train.scene.robot.prim_path)
                    for sensor in (train.scene.base_contact_forces, train.scene.contact_forces):
                        sensor.prim_path = expand(sensor.prim_path)
                        sensor.filter_prim_paths_expr = [expand(p) for p in sensor.filter_prim_paths_expr]
                dump_yaml(str(run / "params/env.yaml"), train)
                dump_yaml(str(run / "params/agent.yaml"), trained)
                for flags in ([], ["--train_env_cfg"]):
                    with self.subTest(task=task, entry=entry, backend=backend, flags=flags):
                        _, args, cfg, agent = resolve(["--task", task, "--agent", entry, "--physics", backend,
                                                      "--headless", "--num_envs", "2", *flags])
                        self.assertEqual("-Play-" in args.task, not flags)
                        lw_playback._check_metadata(run, task, entry, cfg, agent)
                        if "-LW-wheel-" in task:
                            self.assertEqual(cfg.events.randomize_actuator_delays.params["strategy"],
                                             "random" if flags else "off")

    def test_velocity_snapshot_drift_stops_before_weights_and_launch(self):
        with (tempfile.TemporaryDirectory() as tmp, patch.object(torch, "load") as load,
              patch.object(play, "launch_simulation") as launch, patch.object(sys, "argv", ["play.py"])):
            run = Path(tmp)
            for task in (TASK, TASK.replace("leg", "wheel")):
                cfg, agent = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=[])
                env, policy = cfg.to_dict(), agent.to_dict()
                dump_yaml(str(run / "params/agent.yaml"), policy)
                dump_yaml(str(run / "params/env.yaml"), env)
                for part, field, value in (
                    ("env", "sim.dt", cfg.sim.dt * 0.8), ("env", "decimation", cfg.decimation + 1),
                    ("env", "actions.joint_vel.scale", 0.5),
                    ("env", "observations.policy.history_order", "term"),
                    ("env", "observations.policy.history_newest_first", True),
                    ("env", "actions.term_order", None), ("env", "observations.policy.term_order", None),
                    ("agent", "actor.activation", "relu"), ("agent", "clip_actions", 0.2),
                    ("agent", "obs_groups.actor", ["critic"]),
                ):
                    with self.subTest(task=task, part=part, field=field):
                        snapshot = cfg.to_dict() if part == "env" else agent.to_dict()
                        target = snapshot
                        *parents, key = field.split(".")
                        for parent in parents:
                            target = target[parent]
                        if key == "term_order":
                            first = next(k for k, v in target.items() if isinstance(v, dict))
                            target[first] = target.pop(first)
                        else:
                            target[key] = value
                        path = str(run / f"params/{part}.yaml")
                        dump_yaml(path, snapshot)
                        with (patch.object(play, "_resolve_checkpoint", return_value=run / "model_0.pt"),
                              self.assertRaisesRegex(ValueError, f"{part}.{field}.*training=.*current=")):
                            play.main(["--task", task, "--keyboard"])
                        dump_yaml(path, env if part == "env" else policy)
            load.assert_not_called()
            launch.assert_not_called()

    def test_distilled_policy_and_invalid_agent_snapshots(self):
        task = TASK.replace("Flat", "Rough").replace("Dwaq", "student")
        _, args, cfg, agent = resolve(["--task", task, "--headless"])
        with tempfile.TemporaryDirectory() as tmp, patch.object(torch, "load") as load:
            run = Path(tmp)
            path = run / "params/agent.yaml"
            trained = agent.to_dict()
            trained["student"]["activation"] = "relu"
            dump_yaml(str(path), trained)
            with self.assertRaisesRegex(ValueError, "agent.student.activation"):
                lw_playback.read_checkpoint(run / "model_0.pt", task, args.agent, cfg, agent, "student")
            for text in ("actor: [", "actor: {}\nactor: {}", "policy: {}", "!!python/object:builtins.object {}"):
                with self.subTest(snapshot=text), self.assertRaises(ValueError):
                    path.write_text(text, encoding="utf-8")
                    lw_playback.read_checkpoint(run / "model_0.pt", task, args.agent, cfg, agent, "student")
            load.assert_not_called()

    def test_wheel_invalid_saved_scene_blocks_before_loading(self):
        task = TASK.replace("leg", "wheel")
        with tempfile.TemporaryDirectory() as tmp, patch.object(torch, "load") as load:
            run = Path(tmp)
            path = run / "params/env.yaml"
            train, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=[])
            train.scene.robot.spawn.usd_path = "/old/LW_description/LW.usd"
            dump_yaml(str(path), train)
            with (patch.object(sys, "argv", ["play.py"]), patch.object(play, "launch_simulation") as launch,
                  patch.object(play.play_rsl_rl, "_resolve_checkpoint", return_value=str(run / "model_0.pt")),
                  self.assertRaisesRegex(ValueError, "spawn.usd_path.*LW.usd.*usd/LW.usda")):
                play.main(["--task", task, "--headless"])
            launch.assert_not_called()
            _, args, cfg, agent = resolve(["--task", task, "--headless"])
            for text in ("scene: [", "scene: {}\nscene: {}", "{}", "!!python/object:builtins.object {}"):
                with self.subTest(snapshot=text), self.assertRaises(ValueError):
                    path.write_text(text, encoding="utf-8")
                    lw_playback.read_checkpoint(run / "model_0.pt", task, args.agent, cfg, agent, "actor")
            load.assert_not_called()

    def test_wheel_standalone_checkpoint_warns_and_loads(self):
        task = TASK.replace("leg", "wheel")
        _, args, cfg, agent = resolve(["--task", task, "--headless"])
        runner, _ = build_runner("wheel-Dwaq")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model_7.pt"
            torch.save(runner.alg.save(), path)
            with self.assertWarnsRegex(RuntimeWarning, "env.yaml.*Cannot verify"):
                state = lw_playback.read_checkpoint(path, task, args.agent, cfg, agent, "actor")
            self.assertIn("actor_state_dict", state)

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
            for task in ("CartPole-v1", "RobotLab-Isaac-Velocity-Flat-Anymal-D-v0",
                         TASK.replace("leg", "wheel-dynamic"), TASK.replace("Dwaq", "Removed")):
                with self.subTest(task=task), self.assertRaises(SystemExit):
                    play.main(["--task", task])
            with patch.dict(gym.registry), self.assertRaises(SystemExit):
                gym.registry.pop(TASK.replace("-v0", "-Play-v0"))
                play.main(["--task", TASK])
            lookup.assert_not_called()
            launch.assert_not_called()

    def selected_path(self, *flags):
        """Exercise native run selection and stop before reading tensors or starting physics."""
        with (patch.object(sys, "argv", ["play.py"]), patch.object(play, "launch_simulation") as launch,
              patch.object(lw_playback, "read_checkpoint", side_effect=RuntimeError("stop before load")) as read,
              self.assertRaisesRegex(RuntimeError, "stop before load")):
            play.main(["--task", TASK, "--headless", *flags])
        launch.assert_not_called()
        read.assert_called_once()
        return read.call_args.args[0]

    def test_velocity_default_uses_matching_training_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            flags = ["--experiment_name", tmp]
            old = root / "z_legacy"
            old.mkdir()
            (old / "model_500.pt").touch()
            with (patch.object(sys, "argv", ["play.py"]),
                  patch.object(lw_playback, "read_checkpoint", side_effect=AssertionError("unexpected read")) as read,
                  patch.object(play, "launch_simulation", side_effect=AssertionError("unexpected launch")) as launch,
                  self.assertRaisesRegex(ValueError, "No compatible manifested run")):
                play.main(["--task", TASK, "--headless", *flags])
            read.assert_not_called()
            launch.assert_not_called()
            for day, task, entry in ((1, TASK, "rsl_rl_cfg_entry_point"),
                                     (2, TASK.replace("leg", "wheel"), "rsl_rl_cfg_entry_point"),
                                     (3, TASK, "other_agent")):
                run = root / f"run{day}"
                run.mkdir()
                manifest = dict(version=1, created_at=f"2026-12-0{day}", task=task,
                                library="rsl_rl", metadata={"agent": entry})
                (run / "run.json").write_text(json.dumps(manifest))
                (run / "model_9.pt").touch()
                (run / "model_17.pt").touch()
            self.assertEqual(self.selected_path(*flags), root / "run1/model_17.pt")
            self.assertEqual(self.selected_path(*flags, "--train_env_cfg"), root / "run1/model_17.pt")
            self.assertEqual(self.selected_path(*flags, "--load_run", "z_legacy"), old / "model_500.pt")
            self.assertEqual(self.selected_path(*flags, "agent.load_run=run1", "agent.load_checkpoint=model_9.pt"),
                             root / "run1/model_9.pt")

    def test_velocity_directory_is_literal_and_nonrecursive(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            for name in ("run1", "run10", "run [leg]", "run l"):
                run = Path(name)
                (run / "params").mkdir(parents=True)
                (run / "params/model_99.pt").touch()
                (run / "model_9.pt").touch()
                (run / "model_17.pt").touch()
                (run / "model_23.pt.bak").touch()
                (run / "model_42.pt").mkdir()
                (run / "custom_5.pt").touch()
            for name in ("run1", "run [leg]"):
                run = Path(name).resolve()
                for ref in (name, f"./{name}/", str(run), f"{run}/"):
                    with self.subTest(ref=ref):
                        self.assertEqual(self.selected_path("--checkpoint", ref), run / "model_17.pt")
                self.assertEqual(self.selected_path(f"--checkpoint={name}", "agent.load_checkpoint=model_9.pt"),
                                 run / "model_9.pt")
                self.assertEqual(self.selected_path("--checkpoint", name, "agent.load_checkpoint=custom_.*"),
                                 run / "custom_5.pt")
                self.assertEqual(self.selected_path("--checkpoint", f"{name}/model_9.pt"), run / "model_9.pt")

    def test_empty_velocity_directory_does_not_fall_back_to_a_sibling(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(sys, "argv", ["play.py"]):
            run = Path(tmp) / "run1"
            run.mkdir()
            other = Path(tmp) / "run10"
            other.mkdir()
            (other / "model_9.pt").touch()
            with (patch.object(lw_playback, "read_checkpoint", side_effect=AssertionError("unexpected read")),
                  patch.object(play, "launch_simulation", side_effect=AssertionError("unexpected launch")),
                  self.assertRaisesRegex(ValueError, "No checkpoints.*run1")):
                play.main(["--task", TASK, "--headless", "--checkpoint", str(run)])

    def test_velocity_search_overrides_and_motion_default(self):
        for extra, expected in (([], "latest"), (["--load_run", "run name"], None),
                                (["agent.load_checkpoint=model_9.pt"], None),
                                (["--checkpoint=best"], "best"), (["--use_pretrained_checkpoint"], "pretrained")):
            with self.subTest(extra=extra):
                _, args, _, _ = resolve(arguments("play", "--type=wheel", "--headless", *extra))
                self.assertEqual(args.checkpoint, expected)
        _, args, _, _ = resolve(arguments("play_beyondmimic", "--type=leg", "--headless"))
        self.assertIsNone(args.checkpoint)

    def test_command_amp_play_uses_selected_training_checkpoint_contract(self):
        task = TASK.replace("Dwaq", "CommandAmp")
        entry = "rsl_rl_velocity_cfg_entry_point"
        with (patch.object(sys, "argv", ["play.py"]),
              patch.object(play.play_rsl_rl, "_resolve_checkpoint", return_value="model_1.pt") as select,
              patch.object(lw_playback, "read_checkpoint", side_effect=ValueError("bad weights")) as read,
              patch.object(play, "launch_simulation") as launch, self.assertRaisesRegex(ValueError, "bad weights")):
            play.main(["--task", task.replace("-v0", "-Play-v0"), "--agent", entry, "--headless"])
        self.assertEqual(select.call_args.args[0].task, task)
        self.assertEqual(read.call_args.args[1:3], (task, entry))
        self.assertEqual(read.call_args.args[-1], "actor")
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
