"""Regression tests for provenance reuse, publication and finite batch failures."""
import copy
import gzip
import json
import os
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

    def publish(self, contract, case, paths):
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
        result = {"version": 3, "layout_version": 2, "status": "completed", "evaluation": binding,
                  "inputs": inputs, "telemetry_status": "complete", "metrics": {"tracking_yaw_rmse": 0.5}}
        telemetry = {"version": 4, "evaluation": binding, "inputs": inputs, "samples": [{"step": 0, "value": 1.2345678901234567}]}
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
        self.publish(contract, case, {"play_result": arg("--result_path"), "telemetry": arg("--telemetry_path")})
        return 0, None

    def native_case(self):
        task = "RobotLab-Isaac-Velocity-Flat-LW-leg-Amp-Roa-v0"
        context = copy.deepcopy(self.context)
        context.update(task=task, runner="RoaRunner", algorithm="AmpRoaPPO")
        tokens = ["env.observations.policy.enable_corruption=false", "agent.num_steps_per_env=18"]
        context["training"].update(command=["python", "train.py", "--task", task, *tokens],
                                   hydra_overrides=tokens)
        self.rehash(context)
        root = P.run_root(context)
        (self.log_dir / "params/env.yaml").write_text(fixture.ENV_YAML +
            "sim:\n  physics:\n    class_type: isaaclab_newton.physics.newton_manager:NewtonManager\n"
            "    solver_cfg: {solver_type: mujoco_warp}\n")
        (self.log_dir / "params/agent.yaml").write_text(
            "seed: 42\nexperiment_name: export-test\nclass_name: robot_lab.rl.runners.roa_runner:RoaRunner\n"
            "algorithm:\n  class_name: robot_lab.rl.algorithms.amp_roa_ppo:AmpRoaPPO\n"
            "use_velocity_estimation: false\nactor: {use_velocity_estimation: false}\n")
        config = CONFIG.capture_effective_config(context, self.log_dir)
        contract = self.contract(count=1)
        contract.update(run_identity=P.store_object(root, "context", context),
                        effective_config=P.store_object(root, "config", config))
        contract["cases"][0]["scenario"]["scenario_overrides"] = {"evaluation.roa_mode": "student"}
        return contract, context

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
        self.active_contract = self.contract()
        with patch.object(B, "REPO_ROOT", self.repo_root), patch.dict(os.environ, {"CONDA_DEFAULT_ENV": "isaacsim-5.1"}), patch.object(B, "capture_evaluator_source", return_value=self.source):
            receipt = B.run_batch(self.active_contract, execute=self.execute_fake)
            self.assertFalse(receipt["all_completed"])
            batch = S.validate_batch(Path(receipt["batch"]["path"]))
            self.assertEqual([c["status"] for c in batch["cases"]].count("completed"), 5)
            self.assertEqual(len(list((self.root / "events").glob("*.json"))), 1)
            self.assertEqual(len(list((self.root / "evaluations/turning-001/raw").glob("*/console.log"))), 6)
            with self.assertRaises(FileExistsError):
                B.run_batch(self.active_contract, execute=self.execute_fake)
            old_manifest = Path(receipt["batch"]["path"]).read_bytes()
            self.active_contract = self.contract("turning-002", count=1)
            B.run_batch(self.active_contract, execute=self.execute_fake)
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
        contract = self.contract("interrupt-001", count=3)
        def interrupt(argv, console, timeout):
            console.write_text("interrupted fixture")
            return -15, "KeyboardInterrupt"
        with patch.object(B, "REPO_ROOT", self.repo_root), patch.dict(os.environ, {"CONDA_DEFAULT_ENV": "isaacsim-5.1"}), patch.object(B, "capture_evaluator_source", return_value=self.source):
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

    def test_default_idle_and_explicit_overlap_argv(self):
        contract = self.contract(count=1)
        case = contract['cases'][0]
        case['scenario']['num_envs'] = 1
        paths = {'play_result': '/tmp/result.json', 'telemetry': '/tmp/telemetry.json.gz'}
        B.validate_contract(contract)
        argv = B.evaluation_argv(contract, self.context, case, paths, self.source)
        self.assertNotIn('--agent', argv)
        self.assertIn('--require_idle_gpu', argv)
        self.assertNotIn('--allow_training_overlap', argv)
        contract['resource_mode'] = 'training_overlap'
        B.validate_contract(contract)
        argv = B.evaluation_argv(contract, self.context, case, paths, self.source)
        self.assertIn('--allow_training_overlap', argv)
        self.assertNotIn('--require_idle_gpu', argv)

    def test_batch_uses_the_recorded_agent_entry_point(self):
        contract = self.contract(count=1)
        entry = "rsl_rl_velocity_cfg_entry_point"
        paths = {"play_result": "/tmp/result.json", "telemetry": "/tmp/telemetry.json.gz"}
        for option in (["--agent", entry], [f"--agent={entry}"]):
            with self.subTest(option=option):
                identity = copy.deepcopy(self.context)
                identity["training"]["command"] += option
                argv = B.evaluation_argv(contract, identity, contract["cases"][0], paths, self.source)
                self.assertEqual(argv[argv.index("--agent") + 1], entry)

    def test_command_amp_replays_the_saved_velocity_setting(self):
        contract = self.contract(count=1)
        paths = {"play_result": "/tmp/result.json", "telemetry": "/tmp/telemetry.json.gz"}
        identity = copy.deepcopy(self.context)
        identity["task"] = "RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0"
        identity["training"]["command"] += ["--agent=rsl_rl_velocity_cfg_entry_point"]
        for setting, actor, expected in (
            ("true", "ActorCritic", "true"), ("false", "CommandAmpVelocityActorCritic", "false"),
            (None, "ActorCritic", "false"), (None, "CommandAmpVelocityActorCritic", "true"),
        ):
            with self.subTest(setting=setting, actor=actor):
                saved_yaml = f"policy:\n  class_name: {actor}\n"
                if setting is not None:
                    saved_yaml += f"use_velocity_estimation: {setting}\n"
                saved = {"source_files": {"agent": {"content_utf8": saved_yaml}}}
                contract["effective_config"] = P.store_object(self.root, "config", saved)
                argv = B.evaluation_argv(contract, identity, contract["cases"][0], paths, self.source)
                self.assertIn(f"agent.use_velocity_estimation={expected}", argv)

    def test_overlap_limits_and_unknown_mode_rejected(self):
        contract = self.contract(count=1)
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
        with self.assertRaisesRegex(ValueError, 'training-overlap'):
            B.validate_contract(changed)
        for mode in ('unchecked', None, []):
            contract['resource_mode'] = mode
            with self.assertRaisesRegex(ValueError, 'resource_mode'):
                B.validate_contract(contract)

    def test_batch_rejects_result_with_wrong_resource_mode(self):
        self.active_contract = self.contract('overlap-mismatch-001', count=1)
        self.active_contract['resource_mode'] = 'training_overlap'
        self.active_contract['cases'][0]['scenario']['num_envs'] = 1
        with patch.object(B, 'REPO_ROOT', self.repo_root), patch.dict(os.environ, {'CONDA_DEFAULT_ENV': 'isaacsim-5.1'}), patch.object(B, 'capture_evaluator_source', return_value=self.source):
            receipt = B.run_batch(self.active_contract, execute=self.execute_fake)
        batch = S.validate_batch(Path(receipt['batch']['path']))
        self.assertFalse(receipt['all_completed'])
        self.assertEqual(batch['cases'][0]['status'], 'failed')
        self.assertIn('resource mode', batch['cases'][0]['reason'])

    def test_supervisor_abort_preserves_unrun_cases(self):
        contract = self.contract('supervisor-abort-001', count=2)
        def abort(argv, console, timeout):
            console.write_text('owned evaluator stopped by resource supervisor\n')
            return -15, 'SupervisorAbort'
        with patch.object(B, 'REPO_ROOT', self.repo_root), patch.dict(os.environ, {'CONDA_DEFAULT_ENV': 'isaacsim-5.1'}), patch.object(B, 'capture_evaluator_source', return_value=self.source):
            receipt = B.run_batch(contract, execute=abort)
        batch = S.validate_batch(Path(receipt['batch']['path']))
        self.assertEqual([case['status'] for case in batch['cases']], ['failed', 'not_run'])


if __name__ == "__main__":
    unittest.main()
