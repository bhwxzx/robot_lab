#!/usr/bin/env python3
"""Exercise the LW exporter CLI without starting a simulator or using a real checkpoint."""

from __future__ import annotations

import io
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SCRIPT_DIR = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))
import rsl_rl_export_policy as exporter  # noqa: E402


TASK = "RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0"
ENTRY = "rsl_rl_velocity_cfg_entry_point"
FLAGS = [
    "--task=" + TASK, "--run_id=run", "--checkpoint_id=model_1", "--checkpoint=model_1.pt",
    "--checkpoint_sha256=" + "a" * 64, "--export_run_id=export", "--selection_receipt_path=selection.json",
    "--selection_receipt_sha256=" + "b" * 64, "--jit_path=policy.pt", "--onnx_path=policy.onnx",
    "--result_path=receipt.json", "--max_abs_action_error=1e-5", "--minimum_parity_samples=32",
    "--history_contract=history", "--normalization_contract=none", "--reset_contract=environment_history_reset",
    "--onnx_export_profile=static_batch_1_opset18", "--parity_steps=32", "--reset_step=16",
    "--num_envs=1", "--seed=42", "--device=cpu", "--headless",
]


class ExportInterfaceTests(unittest.TestCase):
    def test_help_uses_run_checkpoint_and_export_identifiers(self):
        result = subprocess.run([sys.executable, "-E", "-B", exporter.__file__, "--help"],
                                check=True, capture_output=True, text=True, timeout=15)
        for option in ("--run_id", "--checkpoint_id", "--export_run_id", "--selection_receipt_path",
                       "--selection_receipt_sha256", "--parity_steps", "--reset_step", "--reset_contract",
                       "--onnx_export_profile", "static_batch_1_opset18", "--physics", "--device", "--headless"):
            self.assertIn(option, result.stdout)
        for option in ("--trial_id", "--candidate_id", "--resume", "--logger", "--enable_cameras"):
            self.assertNotIn(option, result.stdout)

    def test_lw_help_does_not_import_kit(self):
        probe = """
import sys
import rsl_rl_export_policy as exporter
try:
    exporter.main(["--task", sys.argv[1], "--help"])
except SystemExit as exc:
    assert exc.code == 0
else:
    raise AssertionError("help did not exit")
assert {"isaacsim", "omni.kit.app", "torch", "warp", "rsl_rl"}.isdisjoint(sys.modules)
"""
        subprocess.run([sys.executable, "-E", "-B", "-c", probe, TASK], cwd=SCRIPT_DIR,
                       capture_output=True, text=True, check=True, timeout=15)

    def test_new_identifiers_are_required_parser_arguments(self):
        with redirect_stderr(io.StringIO()):
            for key in ("--run_id", "--checkpoint", "--checkpoint_id", "--export_run_id",
                        "--selection_receipt_path", "--selection_receipt_sha256", "--parity_steps",
                        "--reset_step", "--reset_contract", "--onnx_export_profile"):
                with self.subTest(key=key), self.assertRaises(SystemExit):
                    exporter._parse_arguments([arg for arg in FLAGS if arg.partition("=")[0] != key])
            for extra in (["--resume"], ["--logger=tensorboard"], ["--enable_cameras"], ["--task", TASK],
                          ["--agent=x", "--agent=" + ENTRY], ["--device=invalid"]):
                with self.subTest(extra=extra), self.assertRaises(SystemExit):
                    exporter._parse_arguments([*FLAGS, *extra])

    def test_invalid_tasks_and_busy_gpu_never_claim_an_export(self):
        with (patch.object(exporter, "preflight_export") as plan, patch.object(exporter, "ExportPublisher") as publish,
              patch.object(exporter.subprocess, "run") as gpu, redirect_stderr(io.StringIO())):
            for task in ("CartPole-v1", TASK.replace("-v0", "-Play-v0"), TASK.replace("CommandAmp", "Removed"),
                         "RobotLab-Isaac-BeyondMimic-Flat-LW-wheel-dynamic-v0"):
                with self.subTest(task=task):
                    self.assertEqual(exporter.main(["--task", task, *FLAGS[1:]]), 2)
            gpu.assert_not_called()
            for response in (SimpleNamespace(returncode=1, stderr="unavailable"),
                             SimpleNamespace(returncode=0, stdout="1234\n")):
                gpu.return_value = response
                self.assertEqual(exporter.main([*FLAGS, "--device=cuda:1", "--require_idle_gpu"]), 2)
                self.assertIn("1", gpu.call_args.args[0])
            plan.assert_not_called()
            publish.assert_not_called()

    def test_selected_agent_physics_and_override_order_before_publication(self):
        identity = dict(task=TASK, backend="rsl_rl", runner="OnPolicyRunner", algorithm="CommandAmpPPO",
                        training=dict(command=["train.py", "--task", TASK, "--agent", ENTRY],
                                      hydra_overrides=["env.scene.num_envs=1", "agent.use_velocity_estimation=true"]))
        config = {"source_files": {
            "environment": {"content_utf8": "sim:\n  physics:\n    class_type: isaaclab_ov.physics.ovphysx_manager:OvPhysxManager\n"},
            "agent": {"content_utf8": "use_velocity_estimation: true\n"},
        }}
        plan = SimpleNamespace(task=TASK, repo_root=exporter.REPO_ROOT, paths={"receipt": Path("receipt.json")},
                               selection_receipt={"run_identity": {"document": identity},
                                                  "effective_config": {"path": "config.json", "sha256": "a"*64}})
        with (patch.object(exporter, "preflight_export", return_value=plan) as preflight,
              patch.object(exporter, "read_reference", return_value=config),
              patch.object(exporter, "ExportPublisher") as publisher,
              patch("evaluation.export.export_selected") as export,
              redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO())):
            tokens = identity["training"]["hydra_overrides"]
            for extra in (["--agent=rsl_rl_cfg_entry_point"], ["--physics=newton_mjwarp"], tokens[::-1]):
                with self.subTest(extra=extra):
                    self.assertEqual(exporter.main([*FLAGS, *extra]), 2)
            with patch.dict(identity["training"], command=["train.py", "--agent=env_cfg_entry_point"]):
                self.assertEqual(exporter.main(FLAGS), 2)
            publisher.assert_not_called()
            export.assert_not_called()
            self.assertEqual(exporter.main([*FLAGS, *tokens]), 0)
            self.assertEqual(preflight.call_args.kwargs["reset_step"], 16)
            self.assertEqual(preflight.call_args.kwargs["parity_steps"], 32)
            self.assertEqual(export.call_args.args[1:], (tokens, plan, publisher.return_value.__enter__.return_value))
            export.side_effect = ValueError("parity failed")
            self.assertEqual(exporter.main([*FLAGS, "--agent=" + ENTRY, "--physics=ovphysx"]), 2)
            self.assertEqual(publisher.return_value.__exit__.call_count, 2)


if __name__ == "__main__":
    unittest.main()
