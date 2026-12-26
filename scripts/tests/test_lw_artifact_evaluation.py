# SPDX-License-Identifier: BSD-3-Clause
"""The CLI fixture uses real CPU actor weights and both real serializers in a temporary repository."""

import contextlib
import copy
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from scripts.reinforcement_learning.rsl_rl import policy_evaluation_evidence  # noqa: F401
from scripts.reinforcement_learning.rsl_rl.evaluation.contracts import JOINTS
import evidence_provenance as provenance
import policy_export_evidence as exports
import run_evaluation_batch as batch


def exercise_publication(test, native_path, batch_contract, execute, runner, observations):
    from evaluation import native

    ctx, cfg = batch_contract["run_identity"], batch_contract["effective_config"]
    identity = provenance.read_reference(ctx)
    root = provenance.run_root(identity)
    repo = Path(identity["source"]["repository_root"])
    scope = dict(task=identity["task"], run_id=identity["run_id"])
    checkpoint = batch_contract["checkpoint"]
    selection = exports.expected_selection_path(repo, **scope, selection_id="test")
    selection.parent.mkdir(parents=True)
    report = dict(version=1, advisory_only=True, inventory=[dict(checkpoint, step=0, stable=True)])
    advisory = provenance.write_bytes(selection.parent / "test.json", provenance.encode(report))
    arguments = dict(selection_id="test", approved_at="2026-01-01T00:00:00+00:00", checkpoint_id="model_0",
                     checkpoint_path=Path(checkpoint["path"]), checkpoint_sha256=checkpoint["sha256"],
                     selection_report_path=Path(advisory["path"]), selection_report_sha256=advisory["sha256"],
                     run_identity_path=Path(ctx["path"]), run_identity_file_sha256=ctx["sha256"],
                     effective_config_path=Path(cfg["path"]), effective_config_sha256=cfg["sha256"],
                     evaluation_result_paths=[native_path], output_path=selection, tensor_contract="auto")
    exports.record_checkpoint_selection(**arguments)
    tensor = json.loads(selection.read_bytes())["tensor_contract"]
    paths = exports.expected_export_paths(repo, **scope, export_id="cpu")
    paths["export_dir"].mkdir(parents=True)
    script = repo / ".agents/skills/monitor-tune-isaaclab-training/scripts/rsl_rl_export_policy.py"
    args = dict(**scope, checkpoint=checkpoint["path"], checkpoint_id="model_0", checkpoint_sha256=checkpoint["sha256"],
                export_run_id="cpu", selection_receipt_path=selection,
                selection_receipt_sha256=exports.sha256_file(selection), jit_path=paths["jit"],
                onnx_path=paths["onnx"], result_path=paths["receipt"], max_abs_action_error=1e-5,
                minimum_parity_samples=128, parity_steps=32, reset_step=16, num_envs=4, seed=42, device="cpu",
                onnx_export_profile="static_batch_1_opset18",
                **{k: tensor[k] for k in ("history_contract", "normalization_contract", "reset_contract")})
    argv = [str(script)] + [value for k, v in args.items() for value in ("--" + k, str(v))]
    terms = tensor["observation_terms"]
    manager = SimpleNamespace(active_terms={"policy": [t["name"] for t in terms]},
                              group_obs_term_dim={"policy": [(t["width"]*10,) for t in terms]})
    sim = SimpleNamespace(backend_manager=type("OvPhysxManager", (), {})())
    raw = SimpleNamespace(observation_manager=manager, scene={"robot": SimpleNamespace(joint_names=JOINTS)}, sim=sim)
    env = SimpleNamespace(num_envs=4, num_actions=10, device="cpu", unwrapped=raw, get_observations=lambda: observations,
                          step=lambda a: (observations, None, torch.zeros(4, dtype=torch.bool), {}),
                          reset=lambda: (observations, {}))
    with (patch.object(sys, "argv", argv), patch.object(sys, "path", sys.path.copy()),
          patch.object(native, "open_environment", return_value=contextlib.nullcontext((env, runner))),
          test.assertRaises(SystemExit) as exited):
        runpy.run_path(str(script), run_name="__main__")
    test.assertEqual(exited.exception.code, 0)
    document = exports.validate_export_bundle(paths["receipt"])["document"]
    test.assertEqual(document["version"], 5)
    ref = batch.file_ref(paths["receipt"])
    for kind in ("jit", "onnx"):
        artifact, _ = exports.bound_artifact(ref, kind, checkpoint, ctx, cfg)
        test.assertEqual(artifact, batch.file_ref(paths[kind]))
    with test.assertRaises(ValueError):
        exports.bound_artifact(ref, "jit", dict(checkpoint, sha256="1"*64), ctx, cfg)
    with test.assertRaises(ValueError):
        exports.bound_artifact(dict(ref, sha256="f"*64), "jit", checkpoint, ctx, cfg)
    for i, (keys, value) in enumerate([
        (("version",), 4), (("export", "algorithm"), "AmpPPO"), (("export", "physics"), "newton_mjwarp"),
        (("inputs", "tensor_contract", "history_order"), "time"),
        (("parity", "jit", "artifact_sha256"), "a"*64), (("parity", "onnx", "input_shape"), [128, 390]),
        (("parity", "native_device_to_cpu_max_abs_action_error"), 1e-4),
        (("parity", "jit", "max_abs_action_error"), -1), (("parity", "boundaries", 2, "step"), 15),
    ]):
        broken = copy.deepcopy(document)
        parent = broken
        for key in keys[:-1]:
            parent = parent[key]
        parent[keys[-1]] = value
        path = repo / f"mutated-{i}.json"
        path.write_text(json.dumps(broken))
        with test.subTest(keys=keys), test.assertRaises(exports.PolicyExportEvidenceError):
            exports.validate_export_bundle(path, canonical_receipt_path=paths["receipt"])
    cases = [dict(batch_contract["cases"][0], attempt_id=k, artifact_kind=k, export_receipt=ref) for k in ("jit", "onnx")]
    deployed = dict(batch_contract, batch_id="deploy", cases=cases)
    outcome = batch.run_batch(deployed, execute=execute)
    test.assertTrue(outcome["all_completed"], outcome)
    results = []
    for kind in ("jit", "onnx"):
        path = root / "evaluations/deploy/raw" / kind / "result.json"
        data = json.loads(path.read_bytes())
        test.assertEqual(data["artifact"], kind)
        test.assertEqual(data["inputs"]["export_receipt"], ref)
        test.assertLessEqual(data["metrics"]["max_abs_action_error"], 1e-5)
        results.append(data)
        with test.assertRaisesRegex(exports.PolicyExportEvidenceError, "Native"):
            exports.record_checkpoint_selection(**dict(arguments, evaluation_result_paths=[path]))
    import assess_training_run as assessment
    import select_checkpoint_candidates as selection_tool

    def compare(rows):
        return selection_tool.compare_evaluations([checkpoint], rows, {"max_abs_action_error": "min"})

    def assess(rows):
        return assessment._play_gate_results(rows, {}, runner="OnPolicyRunner")

    for row in results:
        test.assertEqual(compare([row])["recommended_checkpoint"], checkpoint["path"])
        test.assertTrue(assess([row])["telemetry_complete"])
    incomplete = copy.deepcopy(results[0])
    del incomplete["inputs"]["export_receipt"]
    for rows in (results, [incomplete], [results[0], json.loads(native_path.read_bytes())]):
        with test.assertRaises(selection_tool.SelectionError):
            compare(rows)
        with test.assertRaises(assessment.AssessmentError):
            assess(rows)
    with test.assertRaises(selection_tool.SelectionError):
        compare([results[0], results[0]])


class DeploymentGuardTests(unittest.TestCase):
    def test_refuse_unbound_artifact_before_deserialization(self):
        from scripts.reinforcement_learning.rsl_rl.evaluation.artifacts import Artifact

        for kind in ("jit", "onnx"):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                Artifact(kind, b"untrusted", "0"*64, {})
