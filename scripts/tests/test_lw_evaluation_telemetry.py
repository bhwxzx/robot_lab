# SPDX-License-Identifier: BSD-3-Clause
"""CPU transition contracts, including auto-reset boundaries and invalid evidence."""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reinforcement_learning/rsl_rl"))
from policy_evaluation_evidence import EvaluationEvidenceError, validate_lw_transition_data, validate_roa_sensor_delay
from policy_evaluation_telemetry import RoaSensorDelay
from scripts.reinforcement_learning.rsl_rl.evaluation import telemetry as capture
from scripts.reinforcement_learning.rsl_rl.evaluation.diagnostics import capture_roa_diagnostics
from scripts.tests.test_lw_roa_model import build_runner


def synthetic_transitions(artifact=None, policy=None, obs=None, limit=1e-5):
    links = ["left_foot_link", "right_foot_link"]
    rec = SimpleNamespace(names=links, substeps=[])
    raw = SimpleNamespace(num_envs=1, step_dt=.02, scene={"robot": SimpleNamespace(joint_names=capture.LW_JOINT_NAMES)},
                          device="cpu", recorder_manager=SimpleNamespace(get_term=lambda name: rec))
    scenario = dict(num_envs=1, duration_steps=3, scenario_overrides={},
                    command_schedule=[dict(start_step=0, end_step=2, command=[0., 0., 0.])])
    with patch.object(capture, "joint_limits", return_value=([[20.]*10], [[10.]*10])):
        log = capture.Telemetry(raw, scenario, 0)
    for i in range(3):
        vector = torch.zeros(1, 3)
        action = torch.full((1, 10), float(i))
        values = {}
        if artifact is not None:
            with torch.inference_mode():
                reference = policy(obs[:1])
                action = artifact(obs["policy"][:1])
                delta = action - reference
            values = dict(action_error=delta, native_action=reference, max_abs_action_error_all_envs=delta.abs().amax(1))
        rec.step = i+1
        rec.truncated = torch.tensor([i == 1])
        rec.terminated = torch.tensor([False])
        rec.terms = {"time_out": rec.truncated}
        rec.state = dict(root_position_w=vector, root_quaternion_w=torch.tensor([[0., 0., 0., 1.]]),
                         root_linear_velocity_b=vector, root_angular_velocity_b=vector,
                         projected_gravity_b=torch.tensor([[0., 0., -1.]]), episode_step=torch.tensor([1+i%2]),
                         joint_position=action, joint_velocity=action, applied_action=action, applied_torque=action*2,
                         foot_ground=torch.tensor([[[0., .1, 0.], [10., .02, .1]]]))
        log.add(i, vector, action, values, torch.tensor([.5]), rec.truncated, {}, vector+1)
    metadata = {}
    if artifact is not None:
        metadata["deployment"] = dict(device="cpu", reference_device="cuda:0", sample_count=3,
                                      limit=limit, artifact_sha256=artifact.sha256, kind=artifact.kind)
    result, telemetry = log.report("OnPolicyRunner", metadata, 1.)
    result.update(control_steps=3, physics="ovphysx", physics_steps=12, physics_dt_s=.005)
    return result, telemetry, scenario


class TelemetryTests(unittest.TestCase):
    def test_deployment_error_coverage_and_tampering(self):
        from tensordict import TensorDict

        class Fixture:
            kind = "onnx"
            sha256 = "7"*64

            def __call__(self, frame):
                return frame[:, :10] + 2e-6

        obs = TensorDict({"policy": torch.zeros(1, 390)}, batch_size=[1])
        result, telemetry, scenario = synthetic_transitions(Fixture(), lambda x: x["policy"][:, :10], obs)
        validate_lw_transition_data(result, telemetry, scenario)
        self.assertAlmostEqual(result["metrics"]["max_abs_action_error"], 2e-6)
        for name, value in (("native_action", [1.]*10), ("action_error", [0.]*10),
                            ("max_abs_action_error_all_envs", 0.), ("max_abs_action_error_all_envs", 1.01e-5)):
            data = copy.deepcopy(telemetry)
            data["samples"][1][name] = value
            with self.subTest(name=name), self.assertRaises(EvaluationEvidenceError):
                validate_lw_transition_data(result, data, scenario)
        for name, value in (("sample_count", 2), ("limit", .001), ("artifact_sha256", "unknown"),
                            ("reference_device", ""), ("device", "cuda:0")):
            binding = dict(result["deployment"], **{name: value})
            with self.subTest(name=name), self.assertRaises(EvaluationEvidenceError):
                validate_lw_transition_data(dict(result, deployment=binding), dict(telemetry, deployment=binding), scenario)
        result["metrics"]["max_abs_action_error"] = 0.
        with self.assertRaisesRegex(EvaluationEvidenceError, "peak"):
            validate_lw_transition_data(result, telemetry, scenario)

    def test_final_physics_frame_precedes_reset(self):
        result, telemetry, scenario = synthetic_transitions()
        validate_lw_transition_data(result, telemetry, scenario)
        self.assertEqual(result["body_jitter_evidence"]["excluded_transitions"]["reset"], 1)
        self.assertEqual(result["joint_limit_evidence"]["sample_count"], 30)
        reset = telemetry["samples"][1]
        self.assertTrue(reset["timeout"])
        self.assertEqual(reset["root_position_w"], [0.]*3)
        self.assertEqual(reset["reset_root_position_w"], [1.]*3)
        self.assertIsNone(telemetry["samples"][2]["action_delta"])
        self.assertIsNone(reset["foot_ground"]["left_foot_link"]["contact_slip_speed_m_s"])

    def test_invalid_or_missing_signals(self):
        result, telemetry, scenario = synthetic_transitions()
        for key, value in (("step", 3), ("done", False), ("root_quaternion_w", [0.]*4),
                           ("command", [1.]*3), ("action_delta", [0.]*10),
                           ("joint_velocity", [float("nan")]*10), ("applied_torque", None)):
            with self.subTest(key=key), self.assertRaises(EvaluationEvidenceError):
                other = copy.deepcopy(telemetry)
                other["samples"][1][key] = value
                validate_lw_transition_data(result, other, scenario)
        with self.assertRaises(EvaluationEvidenceError):
            validate_lw_transition_data(result, dict(telemetry, samples=[]), scenario)
        with self.assertRaises(EvaluationEvidenceError):
            validate_lw_transition_data(result, dict(telemetry, missing_required_signals=["applied_torque"]), scenario)

    def test_cross_checks_limits_resets_and_aggregate_statistics(self):
        result, telemetry, scenario = synthetic_transitions()
        for key, value in (("timeouts", 0), ("inputs", {"task": "other"}),
                           ("joint_limit_evidence", dict(result["joint_limit_evidence"], sample_count=10)),
                           ("metrics", dict(result["metrics"], max_joint_effort_utilization=.9))):
            with self.subTest(key=key), self.assertRaises(EvaluationEvidenceError):
                validate_lw_transition_data(dict(result, **{key: value}), telemetry, scenario)
        telemetry["samples"][2]["episode_step"] = 3
        with self.assertRaises(EvaluationEvidenceError):
            validate_lw_transition_data(result, telemetry, scenario)

    def test_leg_delay_keeps_current_gait_commands_and_actions(self):
        adapter = RoaSensorDelay(1, .02)
        samples = []
        for step in range(4):
            frame = torch.arange(41).float() + step*100
            obs = {"policy": frame.repeat(1, 10)}
            from tensordict import TensorDict
            adapted, snapshot = adapter.advance(TensorDict(obs, [1]), step)
            live = adapted["policy"][:, -41:][0]
            torch.testing.assert_close(live[29:], frame[29:])
            torch.testing.assert_close(live[6:9], frame[6:9])
            samples.append(dict(step=step, done=False, **{k: t[0].tolist() for k, t in snapshot.items()}))
        telemetry = dict(stride=1, step_dt_seconds=.02, inputs={"resource_mode": {"telemetry_stride": 1}},
                         samples=samples, roa_diagnostics={"frame_dim": 41})
        validate_roa_sensor_delay(telemetry, 1)
        samples[-1]["roa_delayed_policy_frame"][-1] -= 1
        with self.assertRaises(EvaluationEvidenceError):
            validate_roa_sensor_delay(telemetry, 1)

    def test_disabled_velocity_head(self):
        runner, obs = build_runner(enabled=False)
        policy = runner.get_inference_policy()
        actual = policy.true_velocity(obs) / 2
        snapshots = capture_roa_diagnostics(policy, obs, actual, 2.)
        self.assertNotIn("roa_student_velocity_b", snapshots)
        with torch.no_grad():
            torch.testing.assert_close(snapshots["roa_student_action"], policy(obs))
        with self.assertRaisesRegex(ValueError, "explicit"):
            capture_roa_diagnostics(policy, obs, actual, 2., include_ablations=True)


class PublicationTests(unittest.TestCase):
    def test_native_batch_cli_and_immutable_publication(self):
        """Run the actual CLI and batch publisher inside a synthetic temporary repository."""
        import contextlib
        import hashlib
        import json
        import runpy
        import tempfile

        import yaml
        from isaaclab.utils import to_dict
        from isaaclab.utils.io.yaml import _Dumper
        from isaaclab_tasks.utils import resolve_task_config

        import capture_effective_training_config as config
        import capture_run_identity as identity
        import evidence_provenance as provenance
        import policy_evaluation_evidence as evidence
        import run_evaluation_batch as batch
        from evaluation import velocity
        from scripts.tests.test_lw_dwaq_model import build_runner
        from scripts.tests.test_lw_evaluation_video import camera_fixture

        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        repo = Path(temp.name).resolve()
        task = "RobotLab-Isaac-Velocity-Flat-LW-leg-normal-ppo-v0"
        cfg, agent = resolve_task_config(task, "rsl_rl_cfg_entry_point", overrides=[])
        cfg.seed = agent.seed = 42
        run = "synthetic-fixture"
        logs = repo / "logs/rsl_rl" / agent.experiment_name / run
        params = logs / "params"
        params.mkdir(parents=True)
        for name, obj in (("agent", agent), ("env", cfg)):
            (params / f"{name}.yaml").write_text(yaml.dump(to_dict(obj), Dumper=_Dumper, sort_keys=False))
        checkpoint = logs / "model_0.pt"
        runner, obs = build_runner("leg-normal-ppo")
        torch.save({"actor_state_dict": runner.get_inference_policy().state_dict()}, checkpoint)
        context = dict(version=2, task=task, run_id=run, seed=42, backend="rsl_rl", algorithm="PPO",
                       runner="OnPolicyRunner", host_id="test",
                       source=dict(repository_root=str(repo), branch="fixture", head="1"*40, dirty=False,
                                   dirty_paths=[], diff_sha256=None, patch_evidence=None),
                       training=dict(command=["fixture", "--task", task], hydra_overrides=[]),
                       config_files=[dict(path="fixture.py", sha256="2"*64)])
        context["identity_sha256"] = hashlib.sha256(identity._canonical_json(context).encode()).hexdigest()
        root = provenance.run_root(context)
        snapshot = config.capture_effective_config(context, logs)
        result, telemetry, scenario = synthetic_transitions()
        scenario.update(scenario_id="stand", seed=42)
        result.update(runner="OnPolicyRunner", algorithm="PPO")
        contract = dict(version=1, batch_id="cpu-test", run_identity=provenance.store_object(root, "context", context),
                        effective_config=provenance.store_object(root, "config", snapshot),
                        checkpoint=batch.file_ref(checkpoint),
                        cases=[dict(attempt_id="test", scenario=scenario, video=False, timeout_seconds=60)])
        for relative in provenance.evaluator_paths(native_lw=True, video=True):
            path = repo / relative
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes((batch.REPO_ROOT / relative).read_bytes())
        def transitions(env, runner, policy, scenario, index=0, **kwargs):
            video = env.unwrapped.recorder_manager.get_term("transition").video
            if video:
                for row in telemetry["samples"]:
                    video.capture(row["step"] + 1, row["root_position_w"])
            if not kwargs:
                return copy.deepcopy(result), copy.deepcopy(telemetry)
            deployed, data, _ = synthetic_transitions(policy=policy, obs=obs, **kwargs)
            deployed.update(runner="OnPolicyRunner", algorithm="PPO")
            return deployed, data

        def execute(argv, console, timeout):
            self.assertEqual(argv[1], "-B")
            console.write_text(json.dumps(argv))
            with (patch.object(sys, "argv", argv[2:]),
                  patch.object(velocity, "open_environment",
                               return_value=contextlib.nullcontext((SimpleNamespace(device="cpu", unwrapped=camera_fixture()), runner))),
                  patch.object(velocity, "rollout", side_effect=transitions),
                  patch("subprocess.run", return_value=SimpleNamespace(returncode=0, stdout="")),
                  self.assertRaises(SystemExit) as exited):
                runpy.run_path(argv[2], run_name="__main__")
            return exited.exception.code, None

        with (patch.object(batch, "REPO_ROOT", repo),
              patch.object(provenance.subprocess, "check_output", return_value="1"*40)):
            outcome = batch.run_batch(contract, execute=execute)
            self.assertTrue(outcome["all_completed"])
            with self.assertRaises(FileExistsError):
                batch.run_batch(contract, execute=execute)
        path = root / "evaluations/cpu-test/raw/test/result.json"
        evidence.validate_evaluation_bundle(path)
        published = json.loads(path.read_bytes())
        self.assertEqual(published["metrics"], result["metrics"])
        self.assertIsNone(published["outputs"]["video"])
        self.assertEqual(published["outputs"]["telemetry"]["sha256"],
                         provenance.digest(path.with_name("telemetry.json.gz").read_bytes()))
        from scripts.tests.test_lw_artifact_evaluation import exercise_publication
        with (patch.object(batch, "REPO_ROOT", repo),
              patch.object(provenance.subprocess, "check_output", return_value="1"*40)):
            exercise_publication(self, path, contract, execute, runner, obs)
            deployed = root / "evaluations/deploy/raw/jit/result.json"
            receipt = json.loads(deployed.read_bytes())["inputs"]["export_receipt"]
            cases = [dict(contract["cases"][0], video=True, attempt_id=kind, artifact_kind=kind,
                          **({} if kind == "native" else dict(export_receipt=receipt))) for kind in ("native", "jit", "onnx")]
            outcome = batch.run_batch(dict(contract, cases=cases, batch_id="movie"), execute=execute)
            self.assertTrue(outcome["all_completed"], outcome)
        for case in cases:
            movie = root / "evaluations/movie/raw" / case["attempt_id"] / "result.json"
            evidence.validate_evaluation_bundle(movie)
            recorded = json.loads(movie.read_bytes())
            self.assertEqual(recorded["video"]["frames"], 3)
            self.assertEqual(recorded["video"]["sha256"], recorded["outputs"]["video"]["sha256"])
        self.assertIn("3 帧", (root / "evaluations/movie/report.md").read_text())
        movie.with_name("video.mp4").write_bytes(b"broken")
        with self.assertRaises(evidence.EvaluationEvidenceError):
            evidence.validate_evaluation_bundle(movie)
        for key, value in (("physics", "newton_mjwarp"), ("algorithm", "AmpPPO"), ("checkpoint_sha256", "a"*64)):
            with self.subTest(key=key), self.assertRaises(evidence.EvaluationEvidenceError):
                broken = repo / (key + ".json")
                broken.write_text(json.dumps(dict(published, **{key: value})))
                evidence.validate_evaluation_bundle(broken, canonical_result_path=path)
