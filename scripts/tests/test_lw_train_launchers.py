# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the LW shell launchers, native command line and optional dashboard."""

import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import chdir
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gymnasium as gym
import torch
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.entrypoints.backends import cli_args_rsl_rl, train_rsl_rl
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import configure_rsl_rl_env_cfg
from isaaclab_rl.entrypoints.common import apply_env_overrides
from isaaclab_tasks.utils import resolve_task_config

import robot_lab.tasks  # noqa: F401
from robot_lab.rl import rsl_rl_runtime
from scripts.reinforcement_learning.rsl_rl import tensorboard_utils as tb
from scripts.reinforcement_learning.rsl_rl import train

ROOT = Path(__file__).resolve().parents[2]
TRAIN = "scripts/reinforcement_learning/rsl_rl/train.py"
PREFIX = "RobotLab-Isaac-Velocity-"
MOTION = "RobotLab-Isaac-BeyondMimic-Flat-LW-"
DEFAULT_AGENT = "rsl_rl_cfg_entry_point"
VELOCITY_AGENT = "rsl_rl_velocity_cfg_entry_point"
POLICY_LAUNCHERS = ("normal_ppo", "dwaq", "roa", "amp", "amp_dwaq", "amp_roa", "command_amp")

# Capture argument boundaries, including the three delegating AMP wrappers. Never execute a trainer.
CAPTURE = r"""
python() {
    if [[ $1 == - ]]; then cat >/dev/null; echo "$2/model_42.pt"; return; fi
    printf '%s\0' "$@"
    printf '\n'
}
exec() {
    case "$1" in
        bash) shift; source "$@" ;;
        python) "$@" ;;
        *) return 99 ;;
    esac
}
source "$0" "$@"
"""


def invoke(name, *flags):
    script = ROOT / "scripts" / f"start_{name}.sh"
    return subprocess.run(["bash", "-c", CAPTURE, str(script), *flags], cwd=ROOT.parent,
                          text=True, capture_output=True, timeout=15)


def commands(name, *flags):
    result = invoke(name, *flags)
    if result.returncode:
        raise AssertionError(result.stderr)
    return [line.split("\0")[1:-1] for line in result.stdout.splitlines() if line.startswith(TRAIN + "\0")]


def launchers():
    for terrain in ("Flat", "Rough"):
        for mode in ("leg", "wheel"):
            for alg in ("Dwaq", "Roa"):
                yield alg.lower(), ["--type", mode, "--terrain", terrain], [f"{PREFIX}{terrain}-LW-{mode}-{alg}-v0"]
        for alg, name in (("normal-ppo", "normal_ppo"), ("Amp", "amp"), ("Amp-Dwaq", "amp_dwaq"),
                          ("Amp-Roa", "amp_roa")):
            yield name, ["--terrain", terrain], [f"{PREFIX}{terrain}-LW-leg-{alg}-v0"]
    yield "command_amp", [], [f"{PREFIX}Flat-LW-leg-CommandAmp-v0"]
    for mode in ("leg", "wheel"):
        yield "beyondmimic", ["--type=" + mode], [f"{MOTION}{mode}-v0"]
        yield "distil", ["--type=" + mode], [f"{PREFIX}Rough-LW-{mode}-{role}-v0" for role in ("teacher", "student")]


def native_args(flags):
    with patch.object(train, "run_train_cli", return_value=0) as run:
        if train.main(flags) != 0:
            raise AssertionError(flags)
    run.assert_called_once()
    argv = run.call_args.args[0]
    if argv[:2] != ["--rl_library", "rsl_rl"] or any(arg.startswith("--rl_library") for arg in argv[2:]):
        raise AssertionError(argv)
    return argv[2:]


def training_selection(name, *flags):
    command, = commands(name, *flags)
    args, agent = train.cli_args.resolve_train_agent(native_args(command))
    return args, cli_args_rsl_rl.update_rsl_rl_cfg(agent, args)


def saved_run(args, agent):
    """Synthetic resume metadata and checkpoint structure, never used by a training process."""
    run = Path("logs/rsl_rl", agent.experiment_name, "2026_named run").resolve()
    run.mkdir(parents=True)
    manifest = dict(version=1, created_at="2026-12-30", library="rsl_rl", task=args.task,
                    metadata={"agent": args.agent})
    (run / "run.json").write_text(json.dumps(manifest))
    dump_yaml(str(run / "params/agent.yaml"), agent)
    state = dict(actor_state_dict={"w": torch.ones(1)}, critic_state_dict={"w": torch.ones(1)},
                 optimizer_state_dict={}, iter=17, infos={})
    if "Dwaq" in args.task:
        state["vae_optimizer_state_dict"] = {}
    if "Roa" in args.task:
        state["hist_encoder_optimizer_state_dict"] = {}
    if hasattr(agent, "amp_history_length"):
        state.update(amp_contract=dict(algorithm=str(agent.algorithm.class_name).split(":")[-1],
                                       velocity_estimation=getattr(agent, "use_velocity_estimation", True),
                                       terrain=agent.critic.terrain_dim),
                     amp_data={}, amp_discriminator_state_dict={}, amp_optimizer_state_dict={})
    torch.save(state, run / "model_9.pt")
    torch.save(state, run / "model_17.pt")
    return run, state


def resolve(flags):
    with patch.object(sys, "argv", ["test"]):
        argv = native_args(flags)
        args = train_rsl_rl._parse_args(argv)
        cfg, agent = resolve_task_config(args.task, args.agent)
        if hasattr(agent, "resolve_amp_policy"):
            agent.resolve_amp_policy()
        cli_args_rsl_rl.update_rsl_rl_cfg(agent, args)
        apply_env_overrides(args, cfg)
        configure_rsl_rl_env_cfg(cfg, agent, inference=False)
        cfg.validate()
        agent.validate()
        return dict(task=args.task, agent=args.agent, experiment=agent.experiment_name, logger=agent.logger,
                    physics=type(cfg.sim.physics).__name__, envs=cfg.scene.num_envs, runner=str(agent.class_name),
                    headless="visualizer=none" in sys.argv, argv=argv)


def matrix():
    for physics in (None, "ovphysx", "newton_mjwarp"):
        extra = [] if not physics else ["--physics=" + physics, "--num_envs", "8"]
        for name, flags, tasks in launchers():
            agents = (DEFAULT_AGENT, VELOCITY_AGENT) if name == "command_amp" else (DEFAULT_AGENT,)
            for entry in agents:
                selection = [] if entry == DEFAULT_AGENT else ["--agent", entry]
                for task, argv in zip(tasks, commands(name, *flags, *extra, *selection), strict=True):
                    yield dict(launcher=name, expected=(task, entry), setting=physics or "default", **resolve(argv))


INVALID = (
    ("roa", "--physics", "physx"), ("roa", "--type", "bogus"), ("dwaq", "--terrain=Other"),
    ("normal_ppo", "--type", "wheel"), ("normal_ppo", "--num_envs", "0"), ("amp", "--num_envs=-1"),
    ("amp", "--num_envs=1.5"), ("amp", "--physics"), ("amp", "--logger", "other"),
    ("amp", "--physics=ovphysx", "physics=newton_mjwarp"), ("beyondmimic", "--type", "wheel-dynamic"),
    ("command_amp", "--terrain", "Rough"), ("amp_dwaq", "--velocity=off"), ("amp_roa", "--rsi-path"),
    ("amp", "--velocity", "invalid"), ("amp", "--rsi-other"), ("distil", "--stage=student"),
    ("distil", "--resume"), ("distil", "--stage=bad"), ("distil", "--logger=wandb", "--logger=tensorboard"),
    ("roa", "--tensorboard", "--tb-port=0"), ("amp", "--open-tensorboard", "--tb-port=65536"),
    ("beyondmimic", "--tb-port", "6006"), ("amp", "--task=other"), ("dwaq", "--num_envs="),
    ("roa", "--resume=false"), ("dwaq", "--checkpoint", "--seed=17"), ("normal_ppo", "--load_run="),
    ("roa", "--max_iterations=0"), ("dwaq", "--max_iterations", "1.5"), ("normal_ppo", "--seed=bad"),
    ("roa", "--no-resume_optimizer_state=true"), ("dwaq", "--checkpoint=a", "--checkpoint", "b"),
    ("amp", "--resume=false"), ("amp_roa", "--load_run="), ("amp_dwaq", "--checkpoint", "--resume"),
    ("command_amp", "--checkpoint=a", "--checkpoint=b"), ("amp", "--no-resume_optimizer_state=false"),
    ("normal_ppo", "--unknown"), ("beyondmimic", "--resume"),
)


class LauncherTests(unittest.TestCase):
    def test_ppo_resume_uses_manifest_selector_on_both_backends(self):
        seen = set()
        for name, flags, tasks in launchers():
            if name not in POLICY_LAUNCHERS:
                continue
            for physics in ("ovphysx", "newton_mjwarp"):
                with (self.subTest(task=tasks[0], physics=physics), tempfile.TemporaryDirectory() as tmp, chdir(tmp)):
                    fresh, cfg = training_selection(name, *flags)
                    run, _ = saved_run(fresh, cfg)
                    other = run.parent / "z_legacy"
                    other.mkdir()
                    (other / "model_999.pt").touch()
                    args, agent = training_selection(
                        name, *flags, "--physics", physics, "--resume", "--max_iterations", "20",
                        "--seed=17", "--no-resume_optimizer_state",
                    )
                    self.assertEqual((args.task, args.max_iterations, agent.seed), (tasks[0], 20, 17))
                    self.assertTrue(agent.resume)
                    self.assertFalse(args.resume_optimizer_state)
                    self.assertEqual(args.checkpoint, str(run / "model_17.pt"))
                    self.assertEqual(cli_args_rsl_rl.resolve_rsl_rl_training_checkpoint(args, agent, "runs"),
                                     args.checkpoint)
                    seen.add((args.task, physics))
        self.assertEqual(len(seen), 34)

    def test_ppo_explicit_sources_and_fresh_run(self):
        for name in POLICY_LAUNCHERS:
            with self.subTest(launcher=name), tempfile.TemporaryDirectory() as tmp, chdir(tmp):
                args, agent = training_selection(name, "--max_iterations=30", "--seed", "0")
                self.assertEqual((args.max_iterations, agent.seed), (30, 0))
                self.assertFalse(agent.resume)
                self.assertIsNone(args.checkpoint)
                self.assertTrue(args.resume_optimizer_state)
                run, _ = saved_run(args, agent)
                path = str(run / "model_17.pt")
                for value in (path, str(run), "latest", "best"):
                    args, agent = training_selection(name, "--resume", "--checkpoint", value)
                    self.assertEqual(args.checkpoint, path)
                    self.assertTrue(agent.resume and args.resume_optimizer_state)
                with patch.object(cli_args_rsl_rl, "resolve_seed", wraps=cli_args_rsl_rl.resolve_seed) as seed:
                    args, agent = training_selection(name, f"--checkpoint={path}", "--load_run", "other", "--seed=-1")
                    seed.assert_called_once_with(-1)
                    self.assertEqual(args.seed, agent.seed)
                    self.assertGreaterEqual(agent.seed, 0)
                with patch.object(cli_args_rsl_rl, "retrieve_file_path", return_value=path) as explicit:
                    selected = cli_args_rsl_rl.resolve_rsl_rl_training_checkpoint(args, agent, "runs")
                    self.assertEqual(selected, path)
                    explicit.assert_called_once_with(path)
                for resume in ([], ["--resume"]):
                    args, agent = training_selection(name, "--load_run=2026_.* run", *resume)
                    self.assertEqual(args.checkpoint, path)
                    self.assertTrue(agent.resume)
                    self.assertEqual(agent.load_run, "2026_.* run")

    def test_resume_defaults_exclude_distillation(self):
        for name in POLICY_LAUNCHERS:
            with self.subTest(launcher=name):
                argv, = commands(name, "--resume")
                self.assertIn("--resume", argv)
                self.assertEqual(argv.count("--checkpoint=latest"), 1)
        argv, = commands("distil", "--stage=student", "--resume", "--checkpoint", __file__)
        self.assertEqual(argv[argv.index("--checkpoint") + 1], str(Path(__file__).resolve()))
        self.assertNotIn("--checkpoint=latest", argv)

    def test_amp_resume_resolves_velocity_agent_and_custom_experiment_first(self):
        for name, flags in (("command_amp", ["--agent", VELOCITY_AGENT, "--velocity=off"]),
                            ("amp_roa", ["--experiment_name", "my experiment", "--velocity=off"])):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp, chdir(tmp):
                args, agent = training_selection(name, *flags)
                self.assertFalse(agent.use_velocity_estimation)
                self.assertFalse(agent.experiment_name.endswith("_velocity"))
                run, _ = saved_run(args, agent)
                wrong = run.parent / "newer"
                wrong.mkdir()
                meta = json.loads((run / "run.json").read_text())
                meta.update(created_at="2026-12-31", metadata={"agent": "other"})
                (wrong / "run.json").write_text(json.dumps(meta))
                (wrong / "model_21.pt").touch()
                selected, _ = training_selection(name, *flags, "--resume")
                self.assertEqual(selected.checkpoint, str(run / "model_17.pt"))
                selected, _ = training_selection(name, *flags, "--resume", "agent.load_run=2026_.*",
                                                  "agent.load_checkpoint=model_9.pt")
                self.assertEqual(selected.checkpoint, str(run / "model_9.pt"))
                with self.assertRaisesRegex(ValueError, "does not match"):
                    training_selection(name, *flags, "--checkpoint", str(wrong))

    def test_legacy_sources_stop_before_dashboard_or_training(self):
        for name in POLICY_LAUNCHERS:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp, chdir(tmp):
                _, agent = training_selection(name)
                old = Path("logs/rsl_rl", agent.experiment_name, "2026_old").resolve()
                (old / "params").mkdir(parents=True)
                (old / "params/agent.yaml").write_text("policy: {}\n")
                model = old / "model_50000.pt"
                model.touch()
                with (patch.object(train, "run_train_cli") as train_cli,
                      patch.object(tb, "training_dashboard") as dashboard, patch.object(torch, "load") as load):
                    for flags, error in (
                        (["--resume"], "No compatible manifested run"),
                        (["--load_run=2026_.*"], "Legacy policy"),
                        (["--resume", "--load_run", "2026_old"], "Legacy policy"),
                        (["--checkpoint", str(old)], "Legacy policy"),
                        (["--checkpoint", str(model)], "Legacy policy"),
                    ):
                        argv, = commands(name, "--tensorboard", *flags)
                        with self.subTest(flags=flags), self.assertRaisesRegex(ValueError, error):
                            train.main(argv)
                    train_cli.assert_not_called()
                    dashboard.assert_not_called()
                    load.assert_not_called()

    def test_local_resume_checkpoint_format_and_optimizer_switch(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            args, agent = training_selection("amp")
            run, state = saved_run(args, agent)
            path = run / "model_17.pt"
            for changes, error in (
                ({"model_state_dict": {}}, "RSL-RL 6.x"),
                ({"student_state_dict": {}}, "RSL-RL 6.x"),
                ({"amp_contract": {**state["amp_contract"], "velocity_estimation": False}}, "contract mismatch"),
            ):
                with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                    torch.save({**state, **changes}, path)
                    training_selection("amp", "--resume")
            state.pop("amp_optimizer_state_dict")
            torch.save(state, path)
            with self.assertRaisesRegex(ValueError, "amp_optimizer_state_dict"):
                training_selection("amp", "--resume")
            state.pop("optimizer_state_dict")
            torch.save(state, path)
            with self.assertRaisesRegex(ValueError, "optimizer state"):
                training_selection("amp", "--resume")
            selected, _ = training_selection("amp", "--resume", "--no-resume_optimizer_state")
            self.assertEqual(selected.checkpoint, str(path))

    def test_missing_corrupt_and_remote_resume_references(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "missing.pt"
            with patch.object(train, "run_train_cli") as run, patch.object(tb, "training_dashboard") as dashboard:
                argv, = commands("amp", "--checkpoint", str(path))
                with self.assertRaisesRegex(FileNotFoundError, "missing.pt"):
                    train.main(argv)
                path.touch()
                with self.assertRaisesRegex(ValueError, "Cannot read RSL-RL checkpoint"):
                    train.main(argv)
                dashboard.assert_not_called()
                run.assert_not_called()
            remote = "wandb:entity/project/run"
            with patch.object(cli_args_rsl_rl, "resolve_wandb_checkpoint") as download:
                args, _ = training_selection("amp", "--checkpoint", remote)
                self.assertEqual(args.checkpoint, remote)
                download.assert_not_called()

    def test_direct_training_aliases_pin_the_same_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            args, agent = training_selection("amp")
            run, _ = saved_run(args, agent)
            for flags in (["--resume"], ["--load_run", "2026_named run"]):
                with self.subTest(flags=flags):
                    argv = native_args(["--task", args.task, "--headless", *flags])
                    selected, cfg = train.cli_args.resolve_train_agent(argv)
                    self.assertTrue(cfg.resume)
                    self.assertEqual(selected.checkpoint, str(run / "model_17.pt"))

    def test_all_native_configs(self):
        registered = {t for t in gym.registry if t.startswith("RobotLab-") and "-LW-" in t and "-Play-" not in t}
        self.assertEqual(len(registered), 23)
        pairs = {(t, key) for t in registered for key in gym.spec(t).kwargs if key.startswith("rsl_rl_")}
        self.assertEqual(len(pairs), 24)
        seen = set()
        experiments = {}
        for row in matrix():
            pair, p = row["expected"], row["setting"]
            with self.subTest(pair=pair, setting=p):
                self.assertEqual((row["task"], row["agent"]), pair)
                self.assertEqual(row["logger"], "tensorboard")
                self.assertEqual(row["physics"], "NewtonCfg" if p == "newton_mjwarp" else "OvPhysxCfg")
                self.assertTrue(row["headless"])
                self.assertEqual(row["experiment"], experiments.setdefault(pair, row["experiment"]))
                if p != "default":
                    self.assertEqual(row["envs"], 8)
                elif row["launcher"] != "distil":
                    self.assertEqual(row["envs"], 4096)
                self.assertNotIn((pair, p), seen)
                seen.add((pair, p))
        self.assertEqual(seen, {(pair, p) for pair in pairs for p in ("default", "ovphysx", "newton_mjwarp")})

    def test_explicit_backend_and_command_amp_entry(self):
        task = PREFIX + "Flat-LW-leg-CommandAmp-v0"
        overrides = ["agent.amp_rsi_probability=0", "agent.num_steps_per_env=18"]
        for option in (["--rl_library", "rsl_rl"], ["--rl_library=rsl_rl"]):
            with self.subTest(option=option):
                flags = [*option, "--task", task, "--agent=" + VELOCITY_AGENT, *overrides]
                row = resolve(flags)
                self.assertEqual((row["task"], row["agent"]), (task, VELOCITY_AGENT))
                self.assertTrue(row["experiment"].endswith("_velocity"))
                self.assertEqual([v for v in row["argv"] if v in overrides], overrides)

    def test_invalid_selectors_stop_before_training_setup(self):
        task = PREFIX + "Flat-LW-leg-normal-ppo-v0"
        play = task.replace("-v0", "-Play-v0")
        valid = ["--task", task]
        invalid = [
            [], ["--task", play], ["--task=CartPole-v1"], ["--task=" + MOTION + "wheel-dynamic-v0"],
            [*valid, "--task=" + play], [*valid, "--tas", play], ["--tas=" + task],
            [*valid, "--agent=env_cfg_entry_point"], [*valid, "--agent", VELOCITY_AGENT],
            [*valid, "--agent", DEFAULT_AGENT, "--agent=" + DEFAULT_AGENT], [*valid, "--agen=" + DEFAULT_AGENT],
            [*valid, "--rl_library=sb3"], [*valid, "--rl_lib", "skrl"],
            [*valid, "--rl_library", "rsl_rl", "--rl_library=rsl_rl"],
            *commands("amp", "--tas=" + play), *commands("amp", "--rl_library=sb3"),
        ]
        with (patch.object(train, "run_train_cli") as run, patch.object(tb, "training_dashboard") as dashboard,
              patch.object(train.cli_args, "amp_train_argv") as amp, patch.object(train, "check_wandb") as wandb):
            for flags in invalid:
                with self.subTest(flags=flags), patch("sys.stderr", io.StringIO()):
                    with self.assertRaises(SystemExit) as rejected:
                        train.main([*flags, "--tensorboard", "--logger=wandb"])
                    self.assertEqual(rejected.exception.code, 2)
            for call in (wandb, amp, dashboard, run):
                call.assert_not_called()

    def test_wrong_rsl_rl_installation_stops_before_dispatch(self):
        flags = ["--task", MOTION + "wheel-v0", "--tensorboard"]
        shadow = SimpleNamespace(origin=str(ROOT / "rsl_rl/rsl_rl/__init__.py"))
        missing = rsl_rl_runtime.metadata.PackageNotFoundError("rsl-rl-lib-extras")
        wrong = SimpleNamespace(version="5.0")
        with (patch.object(train, "run_train_cli") as run, patch.object(tb, "training_dashboard") as dashboard):
            for mismatch, message in (
                (patch.object(rsl_rl_runtime.metadata, "distribution", side_effect=missing), "6.x"),
                (patch.object(rsl_rl_runtime.metadata, "distribution", return_value=wrong), "6.x"),
                (patch.object(rsl_rl_runtime.util, "find_spec", return_value=shadow), "PYTHONPATH"),
                (patch.object(rsl_rl_runtime.util, "find_spec", return_value=None), "PYTHONPATH"),
                (patch.object(rsl_rl_runtime.util, "find_spec", side_effect=ValueError("missing spec")), "PYTHONPATH"),
            ):
                with self.subTest(message=message), mismatch, patch("sys.stderr", io.StringIO()) as error:
                    with self.assertRaises(SystemExit) as rejected:
                        train.main(flags)
                    self.assertEqual(rejected.exception.code, 2)
                    self.assertIn(message, error.getvalue())
            run.assert_not_called()
            dashboard.assert_not_called()

    def test_distillation_checks_runtime_before_dashboard_or_training(self):
        script = r"""
python() { printf 'python %s\n' "$*"; return 73; }
exec() { printf 'unexpected exec %s\n' "$*" >&2; return 91; }
source scripts/start_distil.sh "$@"
"""
        result = subprocess.run(["bash", "-c", script, "test", "--stage", "all", "--tensorboard"], cwd=ROOT,
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 73, result.stderr)
        self.assertEqual(result.stdout.splitlines(), ["python -B -m robot_lab.rl.rsl_rl_runtime"])
        self.assertNotIn("unexpected exec", result.stderr)

        # Individual stages own their dashboards and run the same check inside train.py.
        with (patch.object(train, "run_train_cli") as run, patch.object(tb, "training_dashboard") as dashboard,
              patch.object(train, "check_lw_checkpoint") as read,
              patch.object(rsl_rl_runtime.util, "find_spec", return_value=None)):
            for stage, extra in (("teacher", []), ("student", ["--checkpoint", __file__])):
                flags, = commands("distil", "--stage", stage, "--tensorboard", *extra)
                with self.subTest(stage=stage), patch("sys.stderr", io.StringIO()) as error:
                    with self.assertRaises(SystemExit) as rejected:
                        train.main(flags)
                    self.assertEqual(rejected.exception.code, 2)
                    self.assertIn("PYTHONPATH", error.getvalue())
            read.assert_not_called()
            dashboard.assert_not_called()
            run.assert_not_called()

    def test_help_and_optional_wandb(self):
        with (patch.object(train, "run_train_cli", return_value=0) as run,
              patch.object(tb, "training_dashboard") as dashboard, patch("sys.stdout", io.StringIO())):
            self.assertEqual(train.main(["--help", "--tensorboard"]), 0)
            run.assert_called_once_with(["--rl_library", "rsl_rl", "--help"])
            dashboard.assert_not_called()
        for name in {name for name, _, _ in launchers()}:
            with self.subTest(name=name):
                result = invoke(name, "--help")
                self.assertEqual(result.returncode, 0)
                self.assertIn("--open-tensorboard", result.stdout)
                self.assertNotIn(TRAIN, result.stdout)
                if name in POLICY_LAUNCHERS:
                    for option in ("--resume", "--checkpoint", "--load_run", "--no-resume_optimizer_state",
                                   "--max_iterations", "--seed"):
                        self.assertIn(option, result.stdout)
                if name == "command_amp":
                    self.assertNotIn("Rough", result.stdout)
                if name == "amp_dwaq":
                    self.assertNotIn("--velocity", result.stdout)
                for argv in commands(name, "--logger=wandb", "--physics", "newton_mjwarp"):
                    self.assertEqual(argv.count("--logger=wandb"), 1)
                    self.assertIn("physics=newton_mjwarp", argv)
                    self.assertTrue(any(arg.startswith("--log_project_name") for arg in argv))

    def test_invalid_never_calls_python(self):
        for args in INVALID:
            with self.subTest(args=args):
                result = invoke(*args)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn("\0", result.stdout)

    def test_reject_bad_rsi_and_dashboard_options_before_native_training(self):
        with patch.object(train, "run_train_cli") as run:
            for probability in ("-0.1", "1.2"):
                argv, = commands("amp", "--rsi-probability", probability)
                with self.assertRaisesRegex(ValueError, "amp_rsi_probability"):
                    train.main(argv)
            for options in (["--tb-port", "6006"], ["--tensorboard", "--tb-port", "65536"]):
                with patch("sys.stderr"), self.assertRaises(SystemExit):
                    train.main(options)
            run.assert_not_called()

    def test_no_wandb_sdk_or_namespace_only(self):
        from rsl_rl.utils import wandb_log_writer

        for sdk in (None, SimpleNamespace()):
            with patch.object(wandb_log_writer, "wandb", sdk), patch.object(train, "run_train_cli") as run:
                with self.assertRaisesRegex(ModuleNotFoundError, "tensorboard"):
                    train.main(["--task", MOTION + "leg-v0", "--logger", "wandb"])
                run.assert_not_called()
        with patch.object(wandb_log_writer, "wandb", SimpleNamespace(init=lambda: self.fail("unexpected login"))):
            train.check_wandb()

    def test_amp_passthrough_and_log_directory(self):
        argv, = commands("amp_roa", "--velocity", "off", "--rsi-probability=0", "--seed=17",
                         "--rsi-path", "data/a b", "--max_iterations", "30")
        self.assertIn('agent.amp_rsi_path="data/a b"', argv)
        self.assertIn("agent.use_velocity_estimation=false", argv)
        self.assertIn("--seed=17", argv)
        self.assertIn("30", argv)
        for enabled in ("on", "off"):
            argv, = commands("command_amp", "--velocity=" + enabled, "--rsi-probability", "0")
            row = resolve(argv)
            self.assertEqual(tb.experiment_dir(row["argv"]), ROOT / "logs/rsl_rl" / row["experiment"])
            self.assertEqual(tb.experiment_dir([*row["argv"], "--experiment_name=other"]).name, "other")

    def test_dashboard_flags_do_not_reach_native_parser(self):
        with patch.object(tb, "subprocess") as processes:
            argv, = commands("beyondmimic")
            expected = native_args(argv)
            processes.Popen.assert_not_called()
            for flag in ("--tensorboard", "--open-tensorboard"):
                argv, = commands("beyondmimic", flag, "--tb-port", "6030")
                self.assertEqual(native_args(argv), expected)
                cmd = processes.Popen.call_args.args[0]
                self.assertIn("6030", cmd)
                self.assertIn(flag, cmd)
                self.assertEqual(Path(cmd[-1]), ROOT / "logs/rsl_rl/LW_leg_beyongdmimic")
            self.assertEqual(processes.Popen.return_value.stdin.close.call_count, 2)


def free_port():
    with socket.socket() as sock:
        sock.bind((tb.HOST, 0))
        return sock.getsockname()[1]


class DashboardTests(unittest.TestCase):
    def test_complete_training_call_with_live_dashboard(self):
        port = free_port()
        directory = str(ROOT / "scripts/tests")

        def fake_backend(argv):
            self.assertIn("--logger=tensorboard", argv)
            for _ in range(150):
                if tb.existing_logdir(port) == directory:
                    return 0
                time.sleep(.05)
            self.fail("Dashboard did not start")

        flags, = commands("roa", "--tensorboard", "--tb-port", str(port))
        with patch.object(tb, "experiment_dir", return_value=directory), patch.object(train, "run_train_cli", fake_backend):
            self.assertEqual(train.main(flags), 0)
        self.assertIsNone(tb.existing_logdir(port))

    def test_browser_requires_desktop_and_opt_in(self):
        with patch.object(tb.webbrowser, "open_new_tab") as browser, patch.object(tb, "warn"):
            with patch.dict(os.environ, DISPLAY="", WAYLAND_DISPLAY=""):
                tb.open_browser("http://127.0.0.1:6006/")
                browser.assert_not_called()
            with patch.dict(os.environ, DISPLAY=":1"):
                tb.open_browser("http://127.0.0.1:6006/")
                browser.assert_called_once_with("http://127.0.0.1:6006/")

    def test_failure_is_nonfatal_and_no_secondary_rank_server(self):
        flags, = commands("roa", "--tensorboard")
        with patch.object(tb, "experiment_dir", return_value=ROOT), patch.object(tb, "warn") as warning:
            with patch.object(tb.subprocess, "Popen", side_effect=OSError("failed to spawn")) as spawn:
                native_args(flags)
                warning.assert_called_once()
                with patch.dict(os.environ, RANK="1"):
                    native_args(flags)
                spawn.assert_called_once()

    def test_reuse_conflict_and_cleanup_after_interrupt(self):
        port = free_port()
        opts = SimpleNamespace(tb_port=port, open_tensorboard=False)
        directory = str(ROOT / "scripts/tests")
        env = {**os.environ, "DISPLAY": "", "WAYLAND_DISPLAY": ""}
        with patch.object(tb, "experiment_dir", return_value=directory), self.assertRaises(KeyboardInterrupt):
            with tb.training_dashboard(True, opts, []):
                for _ in range(150):
                    if tb.existing_logdir(port) == directory:
                        break
                    time.sleep(.05)
                self.assertEqual(tb.existing_logdir(port), directory)
                for path, expected in ((directory, "Reusing"), (str(ROOT), "in use")):
                    command = [sys.executable, "-B", tb.__file__, "--tensorboard", "--tb-port", str(port), path]
                    result = subprocess.run(command, input="", capture_output=True, text=True, timeout=10, env=env)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertIn(expected, result.stderr)
                    self.assertEqual(tb.existing_logdir(port), directory)
                raise KeyboardInterrupt
        self.assertIsNone(tb.existing_logdir(port))

    def test_distillation_owns_one_dashboard_for_both_stages(self):
        # The shell runs its real CPU dashboard via exec, while the python function intercepts
        # both trainer calls and the checkpoint validator. No training or checkpoint writes.
        script = r"""
python() {
    if [[ $* == "-B -m robot_lab.rl.rsl_rl_runtime" ]]; then command python "$@"; return; fi
    if [[ $1 == - ]]; then cat >/dev/null; echo "$2/model_42.pt"; return; fi
    printf 'STAGE %s\n' "$*"
    if [[ $FAIL_STAGE == teacher ]]; then return 3; fi
}
source scripts/start_distil.sh "$@"
"""
        for failure in ("", "teacher"):
            port = free_port()
            env = {**os.environ, "DISPLAY": "", "WAYLAND_DISPLAY": "", "FAIL_STAGE": failure,
                   "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"]}
            args = ["bash", "-c", script, "test", "--open-tensorboard", "--tb-port", str(port)]
            result = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, env=env, timeout=15)
            self.assertEqual(result.returncode, 3 if failure else 0, result.stderr)
            self.assertEqual(result.stdout.count("STAGE "), 1 if failure else 2)
            self.assertNotIn("--open-tensorboard", result.stdout)
            self.assertEqual(result.stderr.count("[TensorBoard] Serving"), 1, result.stderr)
            self.assertIn("LW_leg_rough_teacher,student:", result.stderr)
            self.assertIn("LW_leg_rough_student", result.stderr)
            self.assertIsNone(tb.existing_logdir(port))


if __name__ == "__main__":
    unittest.main()
