# SPDX-License-Identifier: BSD-3-Clause
import argparse
import io
import subprocess
import sys
import unittest
from contextlib import redirect_stderr
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import gymnasium as gym
import yaml
from isaaclab.utils import to_dict
from isaaclab.utils.io.yaml import _Dumper
from isaaclab_tasks.utils import resolve_task_config

import robot_lab.tasks  # noqa: F401
from scripts.reinforcement_learning.rsl_rl import evaluate_policy
from scripts.reinforcement_learning.rsl_rl.cli_args import validate_lw_task
from scripts.reinforcement_learning.rsl_rl.evaluation.native import PHYSICS, check_request, launch_options, resolve_config
from scripts.reinforcement_learning.rsl_rl.evaluation.policy import check_configuration, check_wheel_environment

PREFIX = "RobotLab-Isaac-Velocity-Flat-LW-leg-"
SCENARIO = dict(num_envs=4, seed=42, command_schedule=[], scenario_overrides={"observations.policy.enable_corruption": False})


class NativeConfigTests(unittest.TestCase):
    def test_native_help_without_task(self):
        result = subprocess.run([sys.executable, "-B", evaluate_policy.__file__, "--help"],
                                capture_output=True, text=True, timeout=15, check=True)
        for flag in ("--task", "--agent", "--headless", "--device", "--physics", "ovphysx", "newton_mjwarp"):
            self.assertIn(flag, result.stdout)
        for flag in ("--enable_cameras", "--resume", "--logger"):
            self.assertNotIn(flag, result.stdout)

    def test_cli_rejects_invalid_selectors_before_claiming_an_attempt(self):
        flags = [
            "--artifact_kind=native", "--checkpoint=model.pt", "--artifact_path=model.pt",
            "--checkpoint_sha256=" + "a"*64, "--artifact_sha256=" + "a"*64, "--candidate_id=model",
            "--run_id=run", "--run_identity_path=id.json", "--run_identity_file_sha256=" + "b"*64,
            "--scenario_id=case", "--evaluation_id=test", "--result_path=result.json",
            "--telemetry_path=data.json.gz", "--duration_steps=8", "--seed=42", "--require_idle_gpu", "--no_video",
        ]
        task = "--task=" + PREFIX + "Amp-v0"
        # Ignore the suite's PYTHONPATH. Diagnostic validation imports telemetry lazily.
        diagnostic = subprocess.run(
            [sys.executable, "-E", "-B", "-m", evaluate_policy.__name__, *flags, task.replace("Amp", "Dwaq"),
             '--scenario_overrides_json={"evaluation.dwaq_mode":"invalid"}'],
            cwd=evaluate_policy.REPO_ROOT, capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(diagnostic.returncode, 2, diagnostic.stderr)
        self.assertIn("invalid evaluation controller", diagnostic.stderr)
        with (patch.object(evaluate_policy.evidence, "preflight_evaluation") as preflight,
              patch.object(evaluate_policy, "_assert_gpu_idle") as idle,
              patch.object(evaluate_policy.evidence, "EvaluationPublisher") as publisher,
              patch.object(evaluate_policy.native, "evaluate_native") as evaluate,
              redirect_stderr(io.StringIO())):
            for args in (["--task=CartPole-v1"], [task.replace("Amp", "Removed")],
                         [task.replace("-v0", "-Play-v0")], ["--task=RobotLab-Isaac-BeyondMimic-Flat-LW-wheel-dynamic-v0"],
                         [task, "--resume"], [task, "--enable_cameras"], [task, "--executor_run_id=wrong"],
                         [task, "--allow_training_overlap"]):
                with self.subTest(args=args):
                    self.assertEqual(evaluate_policy.main([*flags, *args]), 2)
            for extra in ([task], ["--agent=x", "--agent", "rsl_rl_cfg_entry_point"]):
                with self.subTest(extra=extra), self.assertRaises(SystemExit):
                    evaluate_policy.main([*flags, task, *extra])
            preflight.assert_not_called()
            idle.assert_not_called()
            for agent in ("env_cfg_entry_point", "rsl_rl_velocity_cfg_entry_point", "unknown"):
                self.assertEqual(evaluate_policy.main([*flags, task, "--agent", agent]), 2)
            publisher.assert_not_called()
            evaluate.assert_not_called()

            argv = [*flags, task.replace("Amp", "CommandAmp"), "--agent=rsl_rl_velocity_cfg_entry_point",
                    "--physics=ovphysx", "env.scene.num_envs=8"]
            self.assertEqual(evaluate_policy.main(argv), 0)
            self.assertEqual(evaluate.call_args.args[-1], (sys.argv[0], *argv))
            self.assertEqual(evaluate.call_args.args[1], ["env.scene.num_envs=8"])
            publisher.return_value.__exit__.assert_called_once()

    def test_video_routes_without_kit(self):
        from isaaclab.app.sim_launcher import validate_launch

        ids = [t for t in gym.registry if t.startswith("RobotLab-Isaac-Velocity-") and "-LW-" in t and "-Play-" not in t]
        self.assertEqual(len(ids), 21)
        for task in ids:
            for physics in PHYSICS:
                with self.subTest(task=task, physics=physics):
                    cfg, _ = resolve_config(task, dict(SCENARIO, num_envs=1), physics=physics)
                    _, kit = validate_launch(cfg, launch_options(cfg, video=True))
                    self.assertFalse(kit)
                    self.assertFalse(cfg.video_recorders)
                    if physics == "newton_mjwarp":
                        self.assertIs(cfg.sim.physics.load_visual_shapes, True)
                    viewer, = cfg.sim.visualizer_cfgs
                    self.assertFalse(viewer.backend.show_collision)
                    self.assertEqual((viewer.backend.visualizer_type, viewer.headless, viewer.window.size),
                                     ("newton", True, (640, 384)))
                    for kind in ("native", "jit", "onnx"):
                        args = argparse.Namespace(
                            task=task, device="cuda:0", no_video=False, video_path="video.mp4", follow_robot_camera=True,
                            num_envs=1, telemetry_env_index=0, telemetry_path="data", telemetry_stride=1,
                            follow_camera_offset_json=None, artifact_kind=kind, require_idle_gpu=True,
                            allow_training_overlap=False, batch_id="b", checkpoint="m", checkpoint_sha256="a"*64,
                            artifact_path="m", artifact_sha256="a"*64,
                            export_receipt_reference_json=None if kind == "native" else "{}")
                        check_request(args, ["physics=" + physics])
                        self.assertEqual(args.camera_offset, [2., -2., 1.2])
        for changes in (dict(num_envs=2), dict(telemetry_env_index=1), dict(device="cpu"), dict(no_video=True),
                        dict(task=PREFIX+"Roa-Play-v0"), dict(follow_robot_camera=False), dict(video_path=None),
                        dict(require_idle_gpu=False, allow_training_overlap=True), dict(follow_camera_offset_json="[1]")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                check_request(argparse.Namespace(**{**vars(args), **changes}), [])

    def test_bound_checkpoint_or_deployment_without_video_and_with_telemetry(self):
        valid = dict(task=PREFIX + "Amp-v0", device="cuda:0", no_video=True, follow_robot_camera=False,
                     artifact_kind="native", require_idle_gpu=True, allow_training_overlap=False,
                     telemetry_path="/fixture/telemetry.json.gz", telemetry_stride=1,
                     checkpoint="model_0.pt", checkpoint_sha256="1"*64, artifact_path="model_0.pt",
                     artifact_sha256="1"*64)
        check_request(argparse.Namespace(**valid), ["env.scene.num_envs=8"])
        for kind in ("jit", "onnx"):
            deployment = dict(valid, artifact_kind=kind, artifact_path=f"policy.{kind}",
                              artifact_sha256="2"*64, batch_id="fixture", export_receipt_reference_json="{}")
            check_request(argparse.Namespace(**deployment), [])
            with self.assertRaises(ValueError):
                check_request(argparse.Namespace(**dict(deployment, batch_id=None)), [])
            with self.assertRaises(ValueError):
                check_request(argparse.Namespace(**dict(deployment, artifact_kind="native")), [])
        for key, value in (("no_video", False), ("follow_robot_camera", True), ("artifact_kind", "jit"),
                           ("artifact_kind", "onnx"), ("require_idle_gpu", False), ("telemetry_path", None),
                           ("telemetry_stride", 2), ("artifact_sha256", "2"*64), ("artifact_path", "other.pt")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_request(argparse.Namespace(**{**valid, key: value}), [])
        with self.assertRaises(ValueError):
            check_request(argparse.Namespace(**valid), ["--enable_cameras"])

    def test_parser_routing(self):
        entry = "rsl_rl_velocity_cfg_entry_point"
        validate_lw_task(PREFIX + "CommandAmp-v0", entry)
        for suffix in ("Amp-v0", "CommandAmp-Play-v0", "Removed-v0"):
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                validate_lw_task(PREFIX + suffix, entry)

    def test_all_training_ids(self):
        ids = [t for t in gym.registry if t.startswith("RobotLab-Isaac-Velocity-") and "-LW-" in t and "-Play-" not in t]
        self.assertEqual(len(ids), 21)
        for task in ids:
            with self.subTest(task=task):
                cfg, agent = resolve_config(task, SCENARIO)
                self.assertEqual((cfg.seed, agent.seed, cfg.scene.num_envs), (42, 42, 4))
                self.assertIsNone(getattr(cfg, "amp_rsi", None))
                self.assertFalse(cfg.observations.policy.enable_corruption)
                self.assertFalse(cfg.commands.base_velocity.debug_vis)
                self.assertEqual(cfg.decimation, 4)

    def test_switches(self):
        for name in ("Amp", "CommandAmp", "Amp-Roa", "Roa"):
            key = "actor." if name == "Roa" else ""
            cfg, agent = resolve_config(PREFIX + name + "-v0", SCENARIO, physics="newton_mjwarp",
                                        overrides=[f"agent.{key}use_velocity_estimation=false"])
            if not key:
                self.assertFalse(agent.use_velocity_estimation)
            if "Roa" in name:
                self.assertFalse(agent.actor.use_velocity_estimation)
            self.assertIn("Newton", type(cfg.sim.physics).__name__)

    def test_refuse_play_and_conflicting_settings(self):
        with self.assertRaises(ValueError):
            resolve_config(PREFIX + "Amp-Play-v0", SCENARIO)
        with self.assertRaises(ValueError):
            resolve_config(PREFIX + "Amp-v0", SCENARIO, overrides=["physics=newton_mjwarp"], physics="ovphysx")
        with self.assertRaises(ValueError):
            resolve_config(PREFIX + "Amp-v0", dict(SCENARIO, scenario_overrides={"env.amp_rsi": {}}))


class EffectiveSnapshotTests(unittest.TestCase):
    def test_wheel_physical_settings(self):
        task = "RobotLab-Isaac-Velocity-Rough-LW-wheel-Roa-v0"
        cfg, _ = resolve_config(task, SCENARIO, physics="newton_mjwarp")
        root = yaml.compose(yaml.dump(to_dict(cfg), Dumper=_Dumper, sort_keys=False))
        changes = {
            "spawn.func": lambda c: setattr(c.scene.robot.spawn, "func", None),
            "joint_ordering": lambda c: setattr(c.scene.robot, "joint_ordering", c.scene.robot.joint_ordering[::-1]),
            "body_ordering": lambda c: setattr(c.scene.robot, "body_ordering", c.scene.robot.body_ordering[::-1]),
            "joint_pos.left_hip_joint": lambda c: c.scene.robot.init_state.joint_pos.update(left_hip_joint=0.2),
            "actuators.legs.class_type": lambda c: setattr(c.scene.robot.actuators["legs"], "class_type", None),
            "actuators.legs.stiffness": lambda c: setattr(c.scene.robot.actuators["legs"], "stiffness", 50.0),
            "actuator_effort_limit": lambda c: setattr(c.scene.robot.actuators["wheels"], "actuator_effort_limit", 5.0),
            "max_delay": lambda c: setattr(c.scene.robot.actuators["legs"], "max_delay", 3),
            "enabled_self_collisions": lambda c: setattr(c.scene.robot.spawn.articulation_props[0],
                                                         "enabled_self_collisions", False),
            "self_collision_enabled": lambda c: setattr(c.scene.robot.spawn.articulation_props[1],
                                                        "self_collision_enabled", False),
            "base_contact_forces.prim_path": lambda c: setattr(c.scene.base_contact_forces, "prim_path",
                                                              "{ENV_REGEX_NS}/Robot/base_link"),
            "filter_prim_paths_expr": lambda c: c.scene.base_contact_forces.filter_prim_paths_expr.reverse(),
            "base_contact_forces.history_length": lambda c: setattr(c.scene.base_contact_forces, "history_length", 3),
            "contact_forces.history_length": lambda c: setattr(c.scene.contact_forces, "history_length", 4),
            "contact_forces.update_period": lambda c: setattr(c.scene.contact_forces, "update_period", 0.02),
            "avoid_self_collision": lambda c: c.events.randomize_reset_joints.params.update(avoid_self_collision=False),
            "min_clearance": lambda c: c.events.randomize_reset_joints.params.update(min_clearance=0.002),
            "max_sampling_attempts": lambda c: c.events.randomize_reset_joints.params.pop("max_sampling_attempts"),
            "illegal_contact.func": lambda c: setattr(c.terminations.illegal_contact, "func", None),
            "illegal_contact.params.threshold": lambda c: c.terminations.illegal_contact.params.update(threshold=4.0),
            "undesired_contacts.weight": lambda c: setattr(c.rewards.undesired_contacts, "weight", 0.0),
            "undesired_contacts.params.sensor_cfg.body_names": lambda c:
                c.rewards.undesired_contacts.params["sensor_cfg"].body_names.append(".*wheel_link"),
        }
        for field, change in changes.items():
            with self.subTest(field=field):
                candidate = deepcopy(cfg)
                change(candidate)
                with self.assertRaises(ValueError) as caught:
                    check_wheel_environment(root, candidate)
                self.assertIn(field, str(caught.exception))
                self.assertIn("training=", str(caught.exception))
                self.assertIn("current=", str(caught.exception))
        check_wheel_environment(root, cfg)

    def test_wheel_only_declared_scenario_changes_are_allowed(self):
        task = "RobotLab-Isaac-Velocity-Flat-LW-wheel-Dwaq-v0"
        cfg, agent = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=[])
        sources = {k: {"content_utf8": yaml.dump(to_dict(v), Dumper=_Dumper, sort_keys=False)}
                   for k, v in (("agent", agent), ("environment", cfg))}
        config = dict(source_files=sources, log_directory="/fixture", resolved_identity=dict(
            runner_class=agent.class_name, algorithm_class=agent.algorithm.class_name))
        identity = dict(task=task, runner="OnPolicyRunner", algorithm="DwaqPPO", backend="rsl_rl")
        options = {"observations.policy.enable_corruption": False,
                   "env.events.randomize_reset_joints.params.position_range": [-0.05, 0.05],
                   "events.randomize_actuator_delays.params.strategy": "fixed",
                   "events.randomize_actuator_delays.params.fixed_steps.legs": 1}
        scenario = dict(SCENARIO, scenario_overrides=options)
        plan = SimpleNamespace(checkpoint={"path": "/fixture/model_13.pt"}, scenario_contract=scenario)
        live, restored = resolve_config(task, scenario)
        check_configuration(live, restored, identity, config, plan)
        self.assertEqual(live.scene.base_contact_forces.prim_path, "{ENV_REGEX_NS}/Robot/Geometry/base_link")
        live.events.randomize_reset_joints.params["position_range"] = [-0.1, 0.1]
        with self.assertRaisesRegex(ValueError, "position_range"):
            check_configuration(live, restored, identity, config, plan)
        live.events.randomize_reset_joints.params["position_range"] = [-0.05, 0.05]
        live.events.randomize_reset_joints.params["avoid_self_collision"] = False
        with self.assertRaisesRegex(ValueError, "avoid_self_collision"):
            check_configuration(live, restored, identity, config, plan)

    def test_registered_snapshots_and_overrides(self):
        from pathlib import Path

        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / ".agents/skills/monitor-tune-isaaclab-training/scripts"))
        from algorithm_profiles import lw_task, lw_classes
        from capture_effective_training_config import lw_replay_options

        for i, task in enumerate(sorted(t for t in gym.registry if lw_task(t) and "-Play-" not in t)):
            with self.subTest(task=task):
                runner, alg = lw_classes(task)
                physics = ("ovphysx", "newton_mjwarp")[i % 2]
                tokens = ["physics=" + physics, "env.scene.num_envs=32"]
                if alg in {"AmpPPO", "CommandAmpPPO", "AmpRoaPPO"}:
                    tokens.append("agent.use_velocity_estimation=false")
                if alg == "RoaPPO":
                    tokens.append("agent.actor.use_velocity_estimation=false")
                cfg, agent = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=tokens)
                if hasattr(agent, "resolve_amp_policy"):
                    agent.resolve_amp_policy()
                identity = dict(task=task, runner=runner, algorithm=alg, backend="rsl_rl",
                                training=dict(command=["--task", task, *tokens], hydra_overrides=tokens))
                sources = {k: {"content_utf8": yaml.dump(to_dict(v), Dumper=_Dumper, sort_keys=False)}
                           for k, v in (("agent", agent), ("environment", cfg))}
                config = dict(source_files=sources, log_directory="/fixture", resolved_identity=dict(
                    runner_class=agent.class_name, algorithm_class=agent.algorithm.class_name))
                plan = SimpleNamespace(checkpoint={"path": "/fixture/model_13.pt"}, scenario_contract=SCENARIO)
                entry, backend, overrides = lw_replay_options(identity, config)
                self.assertEqual(physics, backend)
                live, restored = resolve_config(task, SCENARIO, entry=entry, physics=backend, overrides=overrides)
                check_configuration(live, restored, identity, config, plan)
                if i == 0:
                    live.scene.export_usd_path = "/fixture/forbidden.usd"
                    with self.assertRaisesRegex(ValueError, "export scene"):
                        check_configuration(live, restored, identity, config, plan)
                    live.scene.export_usd_path = None
                    restored.clip_actions = 13.
                    with self.assertRaisesRegex(ValueError, "clip_actions"):
                        check_configuration(live, restored, identity, config, plan)
