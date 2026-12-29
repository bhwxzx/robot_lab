"""Regression tests for provenance reuse, publication and finite batch failures."""
import copy
import gzip
import json
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evidence_provenance as P
import run_evaluation_batch as B
import summarize_evaluation_batch as S
import policy_evaluation_evidence as E
import test_policy_export_evidence as fixture
from test_policy_export_evidence import CONFIG, EXPORT, IDENTITY


class EvaluationBatchTests(unittest.TestCase):
    def setUp(self):
        fixture.PolicyExportEvidenceTests.setUp(self)
        self.transitions = None
        self.root = self.repo_root / "learnings/policy_tuning" / self.task / self.run_id
        self.context = copy.deepcopy(self.identity)
        self.context["version"] = 2
        del self.context["evaluation_scenario"]
        self.rehash(self.context)
        self.context_ref = P.store_object(self.root, "context", self.context)
        self.config = CONFIG.capture_effective_config(self.context, self.log_dir)
        self.config_ref = P.store_object(self.root, "config", self.config)
        files = []
        for name in ("scripts/reinforcement_learning/rsl_rl/evaluate_policy.py",
                     "scripts/reinforcement_learning/rsl_rl/policy_evaluation_evidence.py",
                     "scripts/reinforcement_learning/rsl_rl/policy_evaluation_telemetry.py",
                     ".agents/skills/monitor-tune-isaaclab-training/scripts/evidence_provenance.py"):
            path = self.repo_root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("fixture source\n")
            files.append({"path": name, "sha256": P.digest(path.read_bytes()), "content_utf8": path.read_text()})
        self.source = P.store_object(self.root, "source", {"version": 1, "repository_root": str(self.repo_root), "head": "1" * 40, "files": files})

    @staticmethod
    def rehash(identity):
        identity.pop("identity_sha256", None)
        identity["identity_sha256"] = IDENTITY._sha256_bytes(IDENTITY._canonical_json(identity).encode())

    def contract(self, batch="turning-001", count=6):
        cases = []
        for index in range(count):
            scenario = {**self.scenario, "scenario_id": f"turn-{index}", "command_schedule": [
                {"start_step": 0, "end_step": 7, "command": [0.0, 0.0, 0.5 if index % 2 else -0.5]}]}
            cases.append({"attempt_id": f"case-{index}-a01", "scenario": scenario, "video": False, "timeout_seconds": 30})
        return {"version": 1, "batch_id": batch, "run_identity": self.context_ref,
                "effective_config": self.config_ref, "checkpoint": {"path": str(self.checkpoint), "sha256": self.checkpoint_sha256}, "cases": cases}

    def publish(self, contract, case, paths, scenario_ref=None):
        if scenario_ref is None:
            scenario_ref = P.capture_scenario(self.context, case["scenario"], self.source)
        plan = E.preflight_evaluation(repo_root=self.repo_root, task=self.task, run_id=self.run_id,
            batch_id=contract["batch_id"], evaluation_id=case["attempt_id"], result_path=Path(paths["play_result"]),
            telemetry_path=Path(paths["telemetry"]), video_path=None, checkpoint_path=self.checkpoint,
            checkpoint_sha256=self.checkpoint_sha256, artifact_kind="native", artifact_path=self.checkpoint,
            artifact_sha256=self.checkpoint_sha256, run_identity_path=Path(self.context_ref["path"]),
            run_identity_file_sha256=self.context_ref["sha256"], scenario_contract=case["scenario"],
            effective_config=self.config_ref, scenario_evidence=scenario_ref)
        binding = {"task": self.task, "run_id": self.run_id, "batch_id": contract["batch_id"],
                   "evaluation_id": case["attempt_id"], "candidate_id": "model_10", "runner": self.context["runner"]}
        inputs = {"checkpoint": plan.checkpoint, "artifact": {"kind": "native", **plan.artifact},
                  "run_identity": plan.run_identity, "effective_config": self.config_ref, "scenario_evidence": scenario_ref,
                  "scenario": {"contract": case["scenario"], "sha256": plan.scenario_sha256},
                  "resource_mode": {"training_overlap": False, "idle_gpu_required": True, "video_requested": False, "telemetry_requested": True}}
        if self.transitions is None:
            result = {"telemetry_status": "complete", "metrics": {"tracking_yaw_rmse": 0.5}}
            telemetry = {"samples": [{"step": 0, "value": 1.2345678901234567}]}
        else:
            result, telemetry = copy.deepcopy(self.transitions)
            inputs["resource_mode"].update(device="cpu", num_envs=1, telemetry_env_index=0,
                                           telemetry_stride=1, follow_robot_camera=False)
            result.update(runner=self.context["runner"], algorithm=self.context["algorithm"], seed=self.context["seed"],
                          duration_steps=case["scenario"]["duration_steps"], scenario_id=case["scenario"]["scenario_id"],
                          artifact="native", scenario_sha256=plan.scenario_sha256,
                          checkpoint_sha256=self.checkpoint_sha256, checkpoint_path=str(self.checkpoint),
                          artifact_sha256=self.checkpoint_sha256, artifact_path=str(self.checkpoint))
        result.update(version=3, layout_version=2, status="completed", evaluation=binding, inputs=inputs)
        telemetry.update(version=4, evaluation=binding, inputs=inputs)
        with E.EvaluationPublisher(plan) as publisher:
            result = publisher.publish(result, telemetry=telemetry, video_source=None)
        return result, telemetry

    def execute_fake(self, argv, console, timeout):
        console.write_text("fixture evaluation\n")
        def arg(name):
            return argv[argv.index(name) + 1]
        contract = self.active_contract
        case = next(c for c in contract["cases"] if c["attempt_id"] == arg("--evaluation_id"))
        if case["attempt_id"] == "case-2-a01":
            return 1, "injected failure"
        self.publish(contract, case, {"play_result": arg("--result_path"), "telemetry": arg("--telemetry_path")},
                     json.loads(arg("--scenario_evidence_reference_json")))
        return 0, None

    def native_batch(self, batch="turning-001", count=6):
        """Exercise real LW publication and validation with CPU transitions and no simulator."""
        from scripts.tests.test_lw_evaluation_telemetry import synthetic_transitions

        self.task = "RobotLab-Isaac-Velocity-Flat-LW-leg-normal-ppo-v0"
        self.context.update(task=self.task, runner="OnPolicyRunner", algorithm="PPO", backend="rsl_rl")
        self.context["training"].update(command=["python", "train.py", "--task", self.task], hydra_overrides=[])
        self.rehash(self.context)
        self.root = P.run_root(self.context)
        (self.log_dir / "params/env.yaml").write_text(fixture.ENV_YAML +
            "sim:\n  physics:\n    class_type: isaaclab_ov.physics.ovphysx_manager:OvPhysxManager\n")
        (self.log_dir / "params/agent.yaml").write_text(
            "seed: 42\nexperiment_name: export-test\nclass_name: OnPolicyRunner\nalgorithm: {class_name: PPO}\n"
            "actor: {}\ncritic: {}\nobs_groups: {actor: [policy], critic: [critic]}\n")
        self.context_ref = P.store_object(self.root, "context", self.context)
        self.config_ref = P.store_object(self.root, "config", CONFIG.capture_effective_config(self.context, self.log_dir))
        for relative in P.evaluator_paths(native_lw=True):
            path = self.repo_root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("fixture source\n")
        result, telemetry, scenario = synthetic_transitions()
        self.transitions = result, telemetry
        contract = self.contract(batch, count)
        for case in contract["cases"]:
            case["scenario"] = dict(scenario, seed=42, scenario_id=case["scenario"]["scenario_id"])
        return contract

    def native_case(self, *, command_amp=False, agent_args=(), velocity=False):
        if command_amp:
            task = "RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0"
            runner, algorithm = "OnPolicyRunner", "robot_lab.rl.algorithms.command_amp_ppo:CommandAmpPPO"
        else:
            task = "RobotLab-Isaac-Velocity-Flat-LW-leg-Amp-Roa-v0"
            runner, algorithm = "robot_lab.rl.runners.roa_runner:RoaRunner", "robot_lab.rl.algorithms.amp_roa_ppo:AmpRoaPPO"
        context = copy.deepcopy(self.context)
        context.update(task=task, runner=runner.split(":")[-1], algorithm=algorithm.split(":")[-1])
        tokens = ["env.observations.policy.enable_corruption=false", "agent.num_steps_per_env=18"]
        context["training"].update(command=["python", "train.py", "--task", task, *agent_args, *tokens],
                                   hydra_overrides=tokens)
        self.rehash(context)
        root = P.run_root(context)
        (self.log_dir / "params/env.yaml").write_text(fixture.ENV_YAML +
            "sim:\n  physics:\n    class_type: isaaclab_newton.physics.newton_manager:NewtonManager\n"
            "    solver_cfg: {solver_type: mujoco_warp}\n")
        flag = str(velocity).lower()
        (self.log_dir / "params/agent.yaml").write_text(
            f"seed: 42\nexperiment_name: export-test\nclass_name: {runner}\nalgorithm:\n  class_name: {algorithm}\n"
            f"use_velocity_estimation: {flag}\nactor: {{use_velocity_estimation: {flag}}}\n")
        config = CONFIG.capture_effective_config(context, self.log_dir)
        contract = self.contract(count=1)
        contract.update(run_identity=P.store_object(root, "context", context),
                        effective_config=P.store_object(root, "config", config))
        if not command_amp:
            contract["cases"][0]["scenario"]["scenario_overrides"] = {"evaluation.roa_mode": "student"}
        return contract, context

    def test_motion_source_generations_and_dispatch(self):
        context = copy.deepcopy(self.context)
        task = "RobotLab-Isaac-BeyondMimic-Flat-LW-leg-v0"
        context.update(task=task, runner="OnPolicyRunner", algorithm="PPO")
        context["training"].update(command=["python", "train.py", "--task", task], hydra_overrides=[])
        self.rehash(context)
        root = P.run_root(context)
        (self.log_dir / "params/env.yaml").write_text(fixture.ENV_YAML +
            "sim:\n  physics:\n    class_type: isaaclab_ov.physics.ovphysx_manager:OvPhysxManager\n")
        (self.log_dir / "params/agent.yaml").write_text(
            "seed: 42\nexperiment_name: export-test\nclass_name: OnPolicyRunner\nalgorithm: {class_name: PPO}\n"
            "actor: {}\ncritic: {}\nobs_groups: {actor: [policy], critic: [critic]}\n")
        config = CONFIG.capture_effective_config(context, self.log_dir)
        contract = self.contract(count=1)
        contract.update(run_identity=P.store_object(root, "context", context),
                        effective_config=P.store_object(root, "config", config))
        case = contract["cases"][0]
        case["scenario"].update(command_schedule=[], num_envs=1, scenario_overrides={
            "evaluation.motion_mode": "nominal_start", "evaluation.motion_sha256": "a"*64})
        self.assertEqual(B.validate_contract(contract), context)
        paths = [self.repo_root / p for p in P.evaluator_paths(motion=True)]
        for path in paths:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text("fixture")
        with patch.object(P.subprocess, "check_output", return_value="1"*40):
            source = P.capture_evaluator_source(root, self.repo_root, paths)
            missing = P.capture_evaluator_source(root, self.repo_root, [p for p in paths if p.name != "motion_data.py"])
        self.assertEqual(P.read_reference(source)["version"], 6)
        old = [self.repo_root / p for p in P.evaluator_paths(motion=True, legacy_motion=True)]
        with patch.object(P.subprocess, "check_output", return_value="1"*40):
            prior = P.capture_evaluator_source(root, self.repo_root, old)
        self.assertEqual(P.read_reference(prior)["version"], 5)
        P.validate_evaluator_source(context, prior)
        with self.assertRaisesRegex(ValueError, "read-only"):
            P.validate_evaluator_source(context, prior, live=True)
        P.validate_evaluator_source(context, source, live=True)
        with self.assertRaisesRegex(ValueError, "required"):
            P.validate_evaluator_source(context, missing, live=True)
        video_contract = {**contract, "cases": [{**case, "video": True}]}
        self.assertEqual(B.validate_contract(video_contract), context)
        with self.assertRaisesRegex(ValueError, "video"):
            B.validate_contract({**video_contract, "resource_mode": "training_overlap"})
        for changes in (dict(artifact_kind="onnx"), dict(artifact_kind="jit")):
            with self.assertRaises(ValueError):
                B.validate_contract({**contract, "cases": [{**case, **changes}]})

    def test_motion_cli_cpu_publication_and_readback(self):
        """Use the actual CLI, runner, publisher and reader without launching physics."""
        import runpy
        from contextlib import nullcontext
        from types import SimpleNamespace

        import torch
        from tensordict import TensorDict
        from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner
        import diagnose_motion_policy_symmetry as diagnostic
        from evaluation import motion
        from evaluation.native import resolve_config
        from scripts.tests.test_lw_motion_evaluation_runtime import fixture as make_fixture
        from scripts.tests.test_lw_motion_evaluation_telemetry import MotionTelemetryTests

        task = "RobotLab-Isaac-BeyondMimic-Flat-LW-leg-v0"
        context = copy.deepcopy(self.context)
        context.update(task=task, runner="OnPolicyRunner", algorithm="PPO", run_id="synthetic-cpu")
        context["training"].update(command=["synthetic", "--task", task], hydra_overrides=[])
        self.rehash(context)
        root = P.run_root(context)
        scenario = MotionTelemetryTests.short_scenario()
        cfg, agent = resolve_config(task, scenario, physics="ovphysx", device="cpu")
        log_dir = self.repo_root / "logs/rsl_rl" / agent.experiment_name / context["run_id"]
        checkpoint, _ = make_fixture(log_dir, task, cfg, agent)
        config = CONFIG.capture_effective_config(context, log_dir)
        case = dict(attempt_id="cpu-01", scenario=scenario, video=False, timeout_seconds=30)
        contract = dict(version=1, batch_id="synthetic", checkpoint=checkpoint, cases=[case],
                        run_identity=P.store_object(root, "context", context),
                        effective_config=P.store_object(root, "config", config))
        self.assertEqual(B.validate_contract(contract), context)
        paths = []
        for name in P.evaluator_paths(motion=True, deployment=True):
            target = self.repo_root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((fixture.REPO_ROOT / name).read_bytes())
            paths.append(target)
        with patch.object(P.subprocess, "check_output", return_value=context["source"]["head"]):
            source = P.capture_evaluator_source(root, self.repo_root, paths)
        scenario_ref = P.capture_scenario(context, scenario, source)
        layout = B.prepare_batch_layout(root.parents[1], task=task, run_id=context["run_id"],
                                        batch_id=contract["batch_id"], evaluation_id=case["attempt_id"])
        with patch.object(B, "REPO_ROOT", self.repo_root):
            argv = B.evaluation_argv(contract, context, case, layout["paths"], scenario_ref)
        self.assertEqual(argv[:2], [sys.executable, "-B"])
        argv[argv.index("--device") + 1] = "cpu"

        def cpu_environment(name, env_cfg, agent_cfg, *, video=False):
            self.assertFalse(video)
            self.assertEqual((name, agent_cfg.device), (task, "cpu"))
            obs = TensorDict({"policy": torch.zeros(1, 590), "critic": torch.zeros(1, 146)}, batch_size=[1])
            env = SimpleNamespace(cfg=env_cfg, unwrapped=SimpleNamespace(), device="cpu", num_actions=10, num_envs=1, get_observations=lambda: obs)
            return nullcontext((env, create_rsl_rl_runner(env, agent_cfg, inference=True)))

        def cpu_transitions(env, runner, actor, contract, digest, artifact=None, limit=1e-5):
            self.assertEqual((contract, digest), (scenario, checkpoint["sha256"]))
            self.assertFalse(actor.training or runner.alg.optimizer.state)
            result, telemetry = MotionTelemetryTests.cpu_rollout(checkpoint, artifact)
            obs = torch.tensor([row["actor_input"] for row in telemetry["samples"]])
            with torch.inference_mode():
                torch.testing.assert_close(actor({"policy": obs}),
                                           torch.tensor([row["mean_action"] for row in telemetry["samples"]]))
            return result, telemetry

        with (patch.object(sys, "argv", argv[2:]), patch.object(motion, "open_environment", cpu_environment),
              patch.object(motion, "rollout", cpu_transitions), self.assertRaises(SystemExit) as exit_code):
            runpy.run_path(argv[2], run_name="__main__")
        self.assertEqual(exit_code.exception.code, 0)
        path = Path(layout["paths"]["play_result"])
        receipt = E.validate_evaluation_bundle(path)
        self.assertEqual(receipt["artifact"], checkpoint)
        result = json.loads(path.read_text())
        with gzip.open(layout["paths"]["telemetry"], "rt") as stream:
            telemetry = json.load(stream)
        self.assertEqual((result["version"], telemetry["version"]), (3, 4))
        self.assertEqual(telemetry["inputs"], result["inputs"])
        self.assertEqual(result["inputs"]["scenario_evidence"], scenario_ref)
        self.assertEqual(result["inputs"]["effective_config"], contract["effective_config"])
        self.assertEqual(result["metrics"]["failed_episodes"], 1)
        self.assertEqual(result["metrics"]["censored_episodes"], 1)
        self.assertNotIn("omni.kit.app", sys.modules)
        env_path, agent_path = log_dir / "params/env.yaml", log_dir / "params/agent.yaml"
        env_ref, agent_ref = diagnostic.file_binding(env_path), diagnostic.file_binding(agent_path)
        _, _, std = diagnostic.load_actor(checkpoint["path"], diagnostic.read_config(agent_path))
        diagnostic.check_native_inputs(telemetry, env_ref, agent_ref, std)
        with self.assertRaisesRegex(ValueError, "environment YAML"):
            diagnostic.check_native_inputs(telemetry, agent_ref, agent_ref, std)
        with self.assertRaisesRegex(ValueError, "agent YAML"):
            diagnostic.check_native_inputs(telemetry, env_ref, env_ref, std)
        with self.assertRaisesRegex(ValueError, "distribution"):
            diagnostic.check_native_inputs(telemetry, env_ref, agent_ref, [0.] * 10)
        # Read private copies as the publisher would, leaving the published bundle intact.
        bad_config = {**contract["effective_config"], "sha256": "0" * 64}
        for field, value in (("scenario_sha256", "0" * 64), ("artifact_path", str(self.checkpoint)),
                             ("inputs", {**result["inputs"], "effective_config": bad_config}),
                             ("checkpoint_sha256", "0" * 64), ("physics", "newton_mjwarp"),
                             ("missing_required_signals", ["actor_input"]), ("metric_availability", {}),
                             ("metrics", {**result["metrics"], "failed_episodes": 0})):
            with self.subTest(field=field):
                candidate = self.repo_root / f"invalid-{field}.json"
                candidate.write_text(json.dumps({**result, field: value}))
                with self.assertRaises(E.EvaluationEvidenceError):
                    E.validate_evaluation_bundle(candidate, canonical_result_path=path)
        self.assertEqual(E.validate_evaluation_bundle(path), receipt)
        self._motion_export_and_evaluate(contract, context, path, source, cpu_environment, cpu_transitions)

    def _motion_export_and_evaluate(self, contract, context, native_path, source, environment, transitions):
        """Run both production CLIs and re-open their published bundles in the isolated repository."""
        import runpy
        import torch
        from evaluation import export, motion, native, velocity
        from evaluation.parity import Corpus
        from scripts.tests.test_lw_motion_evaluation_telemetry import MotionTelemetryTests

        task, run = context["task"], context["run_id"]
        checkpoint = contract["checkpoint"]
        report = self.repo_root / "synthetic-report.json"
        report_hash = fixture.write_json(report, dict(version=1, advisory_only=True,
                                         inventory=[dict(**checkpoint, step=0, stable=True)]))
        selection = EXPORT.expected_selection_path(self.repo_root, task=task, run_id=run, selection_id="test")
        selection.parent.mkdir(parents=True, exist_ok=True)
        common = dict(approved_at="2026-12-28T00:00:00+08:00", checkpoint_id="model_0",
                      checkpoint_path=Path(checkpoint["path"]), checkpoint_sha256=checkpoint["sha256"],
                      selection_report_path=report, selection_report_sha256=report_hash,
                      run_identity_path=Path(contract["run_identity"]["path"]),
                      run_identity_file_sha256=contract["run_identity"]["sha256"],
                      effective_config_path=Path(contract["effective_config"]["path"]),
                      effective_config_sha256=contract["effective_config"]["sha256"], tensor_contract="auto")
        EXPORT.record_checkpoint_selection(selection_id="test", evaluation_result_paths=[native_path],
                                           output_path=selection, **common)
        targets = EXPORT.expected_export_paths(self.repo_root, task=task, run_id=run, export_id="test")
        targets["export_dir"].mkdir(parents=True)
        script = self.repo_root / fixture.SCRIPT_DIR.relative_to(fixture.REPO_ROOT) / "rsl_rl_export_policy.py"
        argv = [str(script), "--task", task, "--run_id", run, "--export_run_id", "test", "--device", "cpu",
                "--checkpoint", checkpoint["path"], "--checkpoint_id", "model_0", "--checkpoint_sha256", checkpoint["sha256"],
                "--selection_receipt_path", str(selection), "--selection_receipt_sha256", P.digest(selection.read_bytes()),
                "--jit_path", str(targets["jit"]), "--onnx_path", str(targets["onnx"]), "--result_path", str(targets["receipt"]),
                "--history_contract", "flat_term_major_history", "--normalization_contract", "none",
                "--reset_contract", "environment_history_reset", "--onnx_export_profile", "static_batch_1_opset18",
                "--parity_steps", "3", "--reset_step", "2", "--minimum_parity_samples", "3",
                "--max_abs_action_error", "1e-5", "--num_envs", "1", "--seed", "42"]

        def collect(env, actor, tensor, window):
            _, data = MotionTelemetryTests.cpu_rollout(checkpoint)
            corpus = Corpus(3, 2, 1)
            for row in data["samples"]:
                obs = {"policy": torch.tensor([row["actor_input"]])}
                corpus.add(obs, actor(obs))
            return corpus

        with (patch.object(sys, "argv", argv), patch.object(native, "open_environment", environment),
              patch.object(export, "sample_window", collect), patch.object(velocity, "backend_name", return_value="ovphysx"),
              patch.object(P.subprocess, "check_output", return_value=context["source"]["head"]),
              self.assertRaises(SystemExit) as exported):
            runpy.run_path(str(script), run_name="__main__")
        self.assertEqual(exported.exception.code, 0)
        bundle = EXPORT.validate_export_bundle(targets["receipt"])
        self.assertEqual(bundle["document"]["version"], 6)
        self.assertEqual(bundle["document"]["inputs"]["export_source"], source)
        ref = S.file_ref(targets["receipt"])
        for field, value in (("version", 5), ("parity", {**bundle["document"]["parity"], "sample_count": 4})):
            bad_path = self.repo_root / f"bad-export-{field}.json"
            fixture.write_json(bad_path, {**bundle["document"], field: value})
            with self.assertRaises(EXPORT.PolicyExportEvidenceError):
                EXPORT.validate_export_bundle(bad_path, canonical_receipt_path=targets["receipt"])
        contract = {**contract, "batch_id": "mixed"}
        cases = contract["cases"]
        for kind in ("jit", "onnx"):
            cases.append(dict(cases[0], attempt_id=kind, artifact_kind=kind, export_receipt=ref))

        def execute(argv, console, timeout):
            argv[argv.index("--device") + 1] = "cpu"
            console.write_text(json.dumps(dict(argv=argv)))
            with (patch.object(sys, "argv", argv[2:]), patch.object(motion, "open_environment", environment),
                  patch.object(motion, "rollout", transitions), self.assertRaises(SystemExit) as evaluated):
                runpy.run_path(argv[2], run_name="__main__")
            return evaluated.exception.code, None

        with (patch.object(B, "REPO_ROOT", self.repo_root),
              patch.object(P.subprocess, "check_output", return_value=context["source"]["head"])):
            batch = B.run_batch(contract, execute=execute)
        manifest = S.validate_batch(Path(batch["batch"]["path"]), expected_sha256=batch["batch"]["sha256"])
        self.assertTrue(batch["all_completed"], manifest["cases"])
        self.assertEqual(len(manifest["cases"]), 3)
        self.assertIn("partial_successes", Path(manifest["report"]["path"]).read_text())
        for item in manifest["cases"][1:]:
            kind = item["attempt_id"]
            result_path = Path(item["result"]["path"])
            valid = E.validate_evaluation_bundle(result_path)
            self.assertEqual(valid["artifact"], S.file_ref(targets[kind]))
            result = P.read_reference(valid["result"])
            self.assertEqual(result["inputs"]["export_receipt"], ref)
            self.assertLessEqual(result["metrics"]["max_abs_action_error"], 1e-5)
            self.assertEqual(S.motion_metrics(result)["early_terminations"], 1)
            bad = EXPORT.expected_selection_path(self.repo_root, task=task, run_id=run, selection_id=kind)
            bad.parent.mkdir(parents=True, exist_ok=True)
            with self.assertRaisesRegex(EXPORT.PolicyExportEvidenceError, "Native"):
                EXPORT.record_checkpoint_selection(selection_id=kind, evaluation_result_paths=[result_path],
                                                   output_path=bad, **common)
        for change in ({"evaluation.motion_action_mode": "sample"}, {"evaluation.motion_sha256": "0"*64}):
            invalid = copy.deepcopy(contract)
            invalid["cases"][-1]["scenario"]["scenario_overrides"].update(change)
            with self.assertRaises(ValueError):
                B.validate_contract(invalid)

    def test_native_batch_replays_configuration_and_refuses_cross_run_inputs(self):
        contract, context = self.native_case()
        self.assertEqual(B.validate_contract(contract), context)
        paths = {"play_result": "/tmp/result.json", "telemetry": "/tmp/telemetry.json.gz"}
        argv = B.evaluation_argv(contract, context, contract["cases"][0], paths, self.source)
        self.assertEqual(argv[argv.index("--physics") + 1], "newton_mjwarp")
        self.assertIn("agent.use_velocity_estimation=false", argv)
        i = argv.index("env.observations.policy.enable_corruption=false")
        self.assertEqual(argv[i:i+2], context["training"]["hydra_overrides"])
        bad = copy.deepcopy(contract)
        bad["cases"][0]["video"] = True
        bad["cases"][0]["scenario"]["num_envs"] = 2
        with self.assertRaisesRegex(ValueError, "video"):
            B.validate_contract(bad)
        bad = copy.deepcopy(contract)
        bad["cases"][0]["scenario"]["scenario_overrides"] = {"evaluation.dwaq_mode": "true_velocity"}
        with self.assertRaisesRegex(ValueError, "algorithm"):
            B.validate_contract(bad)
        other = self.repo_root / "model_10.pt"
        other.write_bytes(self.checkpoint.read_bytes())
        contract["checkpoint"]["path"] = str(other)
        with self.assertRaisesRegex(ValueError, "training run"):
            B.validate_contract(contract)

    def test_lw_follow_video_is_single_env_and_idle_only(self):
        contract, context = self.native_case()
        case = contract["cases"][0]
        case.update(video=True)
        case["scenario"]["num_envs"] = 1
        self.assertEqual(B.validate_contract(contract), context)
        paths = dict(play_result="result.json", telemetry="telemetry.json.gz", video="video.mp4")
        argv = B.evaluation_argv(contract, context, case, paths, self.source)
        self.assertEqual(argv[-3:], ["--video_path", "video.mp4", "--follow_robot_camera"])
        self.assertIn("--require_idle_gpu", argv)
        with self.assertRaisesRegex(ValueError, "video"):
            B.validate_contract(dict(contract, resource_mode="training_overlap"))

    def test_artifacts_require_receipt_and_cannot_select_privileged_controllers(self):
        contract, _ = self.native_case()
        case = contract["cases"][0]
        for kind in ("jit", "onnx"):
            case.update(artifact_kind=kind)
            with self.assertRaisesRegex(ValueError, "receipt"):
                B.validate_contract(contract)
        case.update(export_receipt={"path": "unknown", "sha256": "1"*64})
        case["scenario"]["scenario_overrides"]["evaluation.roa_mode"] = "teacher"
        with self.assertRaisesRegex(ValueError, "intervention"):
            B.validate_contract(contract)
        case.update(artifact_kind="native")
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            B.validate_contract(contract)

    def test_native_source_scope_and_live_drift(self):
        contract, context = self.native_case()
        root = P.run_root(context)
        case = contract["cases"][0]["scenario"]
        paths = [self.repo_root / entry for entry in P.evaluator_paths(native_lw=True)]
        for path in paths:
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_text("source fixture")
        def capture(paths):
            with patch.object(P.subprocess, "check_output", return_value="1"*40):
                source = P.capture_evaluator_source(root, self.repo_root, paths)
            return P.capture_scenario(context, case, source)
        scenario = capture(paths)
        P.validate_provenance(context, contract["effective_config"], scenario, case, live=True)
        video_paths = [self.repo_root / entry for entry in P.evaluator_paths(native_lw=True, video=True)]
        for path in set(video_paths) - set(paths):
            path.write_text("extra source")
        video = capture(video_paths)
        P.validate_provenance(context, contract["effective_config"], video, case, live=True)
        self.assertEqual(P.read_reference(P.read_reference(video)["evaluator_source"])["version"], 4)
        with self.assertRaisesRegex(ValueError, "required LW"):
            P.validate_provenance(context, contract["effective_config"],
                                  capture([p for p in video_paths if p.name != "artifacts.py"]), case)
        next(p for p in video_paths if p.name == "video.py").write_text("changed viewer")
        with self.assertRaisesRegex(ValueError, "drift"):
            P.validate_provenance(context, contract["effective_config"], video, case, live=True)
        incomplete = capture([path for path in paths if path.name != "commands.py"])
        with self.assertRaisesRegex(ValueError, "required LW"):
            P.validate_provenance(context, contract["effective_config"], incomplete, case)
        next(p for p in paths if p.name == "velocity.py").write_text("changed")
        with self.assertRaisesRegex(ValueError, "drift"):
            P.validate_provenance(context, contract["effective_config"], scenario, case, live=True)
        P.validate_provenance(context, contract["effective_config"], scenario, case)

    def test_six_cases_one_event_failure_and_retry_preserve_evidence(self):
        self.active_contract = self.native_batch()
        with patch.object(B, "REPO_ROOT", self.repo_root), patch.object(P.subprocess, "check_output", return_value="1"*40):
            receipt = B.run_batch(self.active_contract, execute=self.execute_fake)
            self.assertFalse(receipt["all_completed"])
            batch = S.validate_batch(Path(receipt["batch"]["path"]))
            self.assertEqual([c["status"] for c in batch["cases"]].count("completed"), 5)
            self.assertEqual(len(list((self.root / "events").glob("*.json"))), 1)
            self.assertEqual(len(list((self.root / "evaluations/turning-001/raw").glob("*/console.log"))), 6)
            with self.assertRaises(FileExistsError):
                B.run_batch(self.active_contract, execute=self.execute_fake)
            old_manifest = Path(receipt["batch"]["path"]).read_bytes()
            self.active_contract = dict(self.active_contract, batch_id="turning-002", cases=self.active_contract["cases"][:1])
            self.assertTrue(B.run_batch(self.active_contract, execute=self.execute_fake)["all_completed"])
            self.assertEqual(old_manifest, Path(receipt["batch"]["path"]).read_bytes())
        self.assertEqual(len(list((self.root / "provenance").glob("config-*.json"))), 1)
        self.assertIn("turning-001/report.md", (self.root / "index.md").read_text())
        result_path = Path(batch["cases"][0]["result"]["path"])
        result = json.loads(result_path.read_bytes())
        telemetry = Path(result["outputs"]["telemetry"]["path"])
        telemetry.write_bytes(telemetry.read_bytes() + b"tamper")
        with self.assertRaises(ValueError):
            S.validate_batch(Path(receipt["batch"]["path"]))

    def test_native_incomplete_signals_block_selection_and_assessment(self):
        from assess_training_run import _play_gate_results
        from select_checkpoint_candidates import compare_evaluations

        path = str(self.checkpoint.resolve())
        for missing in (["applied_torque"], None, {}):
            result = dict(status="completed", runner="RoaRunner", checkpoint_path=path,
                          metrics={"termination_rate": 0.}, telemetry_status="complete",
                          missing_required_signals=missing)
            selection = compare_evaluations([{"path": path}], [result], {"termination_rate": "minimize"})
            self.assertIn(path, selection["incomplete_telemetry"])
            gates = {"termination_rate": {"op": "<=", "value": .1}}
            assessment = _play_gate_results([result], gates, runner=result["runner"])
            self.assertFalse(assessment["eligible_for_convergence"])

    def test_lossless_gzip_and_new_selection_validator(self):
        contract = self.contract(count=1)
        case = contract["cases"][0]
        layout = B.prepare_batch_layout(self.root.parents[1], task=self.task, run_id=self.run_id, batch_id=contract["batch_id"], evaluation_id=case["attempt_id"])
        result, original = self.publish(contract, case, layout["paths"])
        compressed = Path(layout["paths"]["telemetry"]).read_bytes()
        self.assertEqual(json.loads(gzip.decompress(compressed)), original)
        self.assertEqual(compressed[4:8], b"\0\0\0\0")
        output = self.selection_path.parent / "selection-new-context.json"
        EXPORT.record_checkpoint_selection(selection_id="new-context", approved_at="2026-09-08T00:00:00Z",
            checkpoint_id="model_10", checkpoint_path=self.checkpoint, checkpoint_sha256=self.checkpoint_sha256,
            selection_report_path=self.report_path, selection_report_sha256=self.report_sha256,
            run_identity_path=Path(self.context_ref["path"]), run_identity_file_sha256=self.context_ref["sha256"],
            effective_config_path=Path(self.config_ref["path"]), effective_config_sha256=self.config_ref["sha256"],
            evaluation_result_paths=[Path(result["result_path"])], tensor_contract=self.tensor_contract, output_path=output)
        EXPORT.validate_checkpoint_selection(output, expected_sha256=P.digest(output.read_bytes()))
        with self.assertRaises(ValueError):
            B.prepare_batch_layout(self.root.parents[1], task=self.task, run_id=self.run_id, batch_id=contract["batch_id"], evaluation_id=case["attempt_id"])

    def test_context_source_drift_does_not_duplicate_config(self):
        changed = copy.deepcopy(self.context)
        changed["source"]["head"] = "3" * 40
        self.rehash(changed)
        other_context = P.store_object(self.root, "context", changed)
        other_config = CONFIG.capture_effective_config(changed, self.log_dir)
        self.assertNotEqual(other_context, self.context_ref)
        self.assertEqual(P.store_object(self.root, "config", other_config), self.config_ref)
        scenario = self.contract(count=1)["cases"][0]["scenario"]
        ref = P.capture_scenario(self.context, scenario, self.source)
        path = self.repo_root / "scripts/reinforcement_learning/rsl_rl/evaluate_policy.py"
        path.write_text("changed source")
        with self.assertRaisesRegex(ValueError, "drift"):
            P.validate_provenance(self.context, self.config_ref, ref, scenario, live=True)
        P.validate_provenance(self.context, self.config_ref, ref, scenario, live=False)

    def test_content_addressed_tamper_and_symlink_rejected(self):
        path = Path(self.config_ref["path"])
        path.write_text("{}")
        with self.assertRaises(ValueError):
            P.store_object(self.root, "config", self.config)
        target = self.root / "unsafe"
        target.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(ValueError):
            P.write_bytes(target / "new.json", b"{}")
        with self.assertRaises(ValueError):
            P.write_bytes(self.root / ".." / "escape.json", b"{}")

    def test_interruption_records_not_run_and_query_reads_v5(self):
        import query_tuning_experience as Q
        contract = self.native_batch("interrupt-001", count=3)
        def interrupt(argv, console, timeout):
            console.write_text("interrupted fixture")
            return -15, "KeyboardInterrupt"
        with patch.object(B, "REPO_ROOT", self.repo_root), patch.object(P.subprocess, "check_output", return_value="1"*40):
            receipt = B.run_batch(contract, execute=interrupt)
        batch = S.validate_batch(Path(receipt["batch"]["path"]))
        self.assertEqual([case["status"] for case in batch["cases"]], ["failed", "not_run", "not_run"])
        query = Q.query_tuning_experience(self.root.parents[1], run_identity=self.context,
            effective_config_path=Path(self.config_ref["path"]), effective_config_sha256=self.config_ref["sha256"],
            observation_fingerprint="known-obs", deployment_fingerprint="known-deployment")
        self.assertFalse(query["invalid_events"])
        self.assertFalse(query["candidate_events"])
        report = Path(batch["report"]["path"])
        report.write_text("tampered report")
        with self.assertRaisesRegex(ValueError, "report"):
            S.validate_batch(Path(receipt["batch"]["path"]))

    def test_empty_or_duplicate_batch_never_publishes_manifest(self):
        contract = self.contract(count=1)
        with self.assertRaises(ValueError):
            S.seal_batch(self.root, "empty-001", [])
        self.assertFalse((self.root / "evaluations/empty-001/manifest.json").exists())
        contract["cases"] *= 2
        with self.assertRaisesRegex(ValueError, "duplicate"):
            B.validate_contract(contract)

    def test_legacy_contract_is_read_only(self):
        contract = self.contract(count=1)
        self.assertEqual(B.validate_contract(contract), self.context)
        with patch.object(B, "REPO_ROOT", self.repo_root), self.assertRaisesRegex(ValueError, "LW training task"):
            B.run_batch(contract, execute=self.execute_fake)
        self.assertFalse((self.root / "evaluations" / contract["batch_id"]).exists())

    def test_default_idle_and_explicit_overlap_argv(self):
        contract, context = self.native_case()
        case = contract["cases"][0]
        paths = {"play_result": "/tmp/result.json", "telemetry": "/tmp/telemetry.json.gz"}
        B.validate_contract(contract)
        argv = B.evaluation_argv(contract, context, case, paths, self.source)
        self.assertEqual(argv[:2], [sys.executable, "-B"])
        self.assertEqual(argv[argv.index("--agent") + 1], "rsl_rl_cfg_entry_point")
        self.assertIn("--require_idle_gpu", argv)
        self.assertNotIn("--allow_training_overlap", argv)
        contract["resource_mode"] = "training_overlap"
        B.validate_contract(contract)
        argv = B.evaluation_argv(contract, context, case, paths, self.source)
        self.assertIn("--allow_training_overlap", argv)
        self.assertNotIn("--require_idle_gpu", argv)

    def test_batch_uses_the_recorded_agent_entry_point(self):
        entry = "rsl_rl_velocity_cfg_entry_point"
        paths = {"play_result": "/tmp/result.json", "telemetry": "/tmp/telemetry.json.gz"}
        for option in (["--agent", entry], [f"--agent={entry}"]):
            with self.subTest(option=option), patch.object(B, "REPO_ROOT", self.repo_root):
                contract, identity = self.native_case(command_amp=True, agent_args=option, velocity=True)
                B.validate_contract(contract, for_execution=True)
                argv = B.evaluation_argv(contract, identity, contract["cases"][0], paths, self.source)
                self.assertEqual(argv[argv.index("--agent") + 1], entry)

    def test_validate_only_and_execution_check_registry_before_reserving(self):
        path = self.repo_root / "batch.json"
        with (patch.object(B, "REPO_ROOT", self.repo_root),
              patch.object(sys, "argv", [B.__file__, str(path), "--validate-only"]),
              patch.object(sys, "stdout", io.StringIO()) as output, patch.object(sys, "stderr", io.StringIO()) as errors):
            contract, context = self.native_case()
            path.write_bytes(P.encode(contract))
            self.assertEqual(B.main(), 0)
            self.assertEqual(json.loads(output.getvalue()), {"status": "valid", "cases": 1})
            destination = P.run_root(context) / "evaluations" / contract["batch_id"]
            self.assertFalse(destination.exists())
            bad, _ = self.native_case(agent_args=["--agent=env_cfg_entry_point"])
            path.write_bytes(P.encode(bad))
            with self.assertRaises(SystemExit) as error:
                B.main()
            self.assertEqual(error.exception.code, 2)
            self.assertIn("Unregistered RSL-RL agent", errors.getvalue())
            with self.assertRaisesRegex(ValueError, "Unregistered RSL-RL agent"):
                B.run_batch(bad, execute=self.execute_fake)
            self.assertFalse(destination.exists())

    def test_command_amp_replays_the_saved_velocity_setting(self):
        paths = {"play_result": "/tmp/result.json", "telemetry": "/tmp/telemetry.json.gz"}
        for setting in (True, False):
            with self.subTest(setting=setting):
                contract, identity = self.native_case(command_amp=True, velocity=setting)
                argv = B.evaluation_argv(contract, identity, contract["cases"][0], paths, self.source)
                self.assertIn(f"agent.use_velocity_estimation={str(setting).lower()}", argv)
        saved = P.read_reference(contract["effective_config"])
        saved["source_files"]["agent"]["content_utf8"] = "policy: {class_name: CommandAmpVelocityActorCritic}"
        contract["effective_config"] = P.store_object(P.run_root(identity), "config", saved)
        with self.assertRaisesRegex(ValueError, "missing saved velocity"):
            B.evaluation_argv(contract, identity, contract["cases"][0], paths, self.source)

    def test_overlap_limits_and_unknown_mode_rejected(self):
        contract, _ = self.native_case()
        contract['resource_mode'] = 'training_overlap'
        contract['cases'][0]['scenario']['num_envs'] = 1
        contract['cases'][0]['scenario']['command_schedule'] = []
        for field, value in (('num_envs', 2), ('duration_steps', 2001)):
            changed = copy.deepcopy(contract)
            changed['cases'][0]['scenario'][field] = value
            with self.assertRaisesRegex(ValueError, 'training-overlap'):
                B.validate_contract(changed)
        changed = copy.deepcopy(contract)
        changed['cases'][0]['video'] = True
        with self.assertRaisesRegex(ValueError, 'idle GPU'):
            B.validate_contract(changed)
        for mode in ('unchecked', None, []):
            contract['resource_mode'] = mode
            with self.assertRaisesRegex(ValueError, 'resource_mode'):
                B.validate_contract(contract)

    def test_batch_rejects_result_with_wrong_resource_mode(self):
        self.active_contract = self.native_batch('overlap-mismatch-001', count=1)
        self.active_contract['resource_mode'] = 'training_overlap'
        with patch.object(B, "REPO_ROOT", self.repo_root), patch.object(P.subprocess, "check_output", return_value="1"*40):
            receipt = B.run_batch(self.active_contract, execute=self.execute_fake)
        batch = S.validate_batch(Path(receipt['batch']['path']))
        self.assertFalse(receipt['all_completed'])
        self.assertEqual(batch['cases'][0]['status'], 'failed')
        self.assertIn('resource mode', batch['cases'][0]['reason'])

    def test_supervisor_abort_preserves_unrun_cases(self):
        contract = self.native_batch('supervisor-abort-001', count=2)
        def abort(argv, console, timeout):
            console.write_text('owned evaluator stopped by resource supervisor\n')
            return -15, 'SupervisorAbort'
        with patch.object(B, "REPO_ROOT", self.repo_root), patch.object(P.subprocess, "check_output", return_value="1"*40):
            receipt = B.run_batch(contract, execute=abort)
        batch = S.validate_batch(Path(receipt['batch']['path']))
        self.assertEqual([case['status'] for case in batch['cases']], ['failed', 'not_run'])


if __name__ == "__main__":
    unittest.main()
