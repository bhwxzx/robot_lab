# SPDX-License-Identifier: BSD-3-Clause
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import gymnasium as gym
import yaml
from isaaclab.utils import to_dict
from isaaclab.utils.io.yaml import _Dumper
import robot_lab.tasks  # noqa: F401

from scripts.reinforcement_learning.rsl_rl import policy_evaluation_evidence  # noqa: F401
from scripts.reinforcement_learning.rsl_rl.evaluation import native
from scripts.reinforcement_learning.rsl_rl.evaluation.contracts import live_contract, saved_contract
from scripts.reinforcement_learning.rsl_rl.evaluation.export import export_selected
from scripts.reinforcement_learning.rsl_rl.evaluation.native import resolve_config
from algorithm_profiles import lw_classes, lw_task

TASKS = sorted(t for t in gym.registry if lw_task(t) and "-Play-" not in t)
SWITCHES = {"AmpPPO", "CommandAmpPPO", "RoaPPO", "AmpRoaPPO"}


def resolve(task, enabled=None):
    runner, algorithm = lw_classes(task)
    options = []
    if enabled is not None:
        key = "actor." if algorithm == "RoaPPO" else ""
        options.append(f"agent.{key}use_velocity_estimation={str(enabled).lower()}")
    scenario = dict(seed=42, num_envs=4, scenario_overrides={})
    cfg, agent = resolve_config(task, scenario, overrides=options)
    identity = dict(task=task, backend="rsl_rl", runner=runner, algorithm=algorithm)
    return cfg, agent, identity


class DeploymentConfigTests(unittest.TestCase):
    def test_registered_and_velocity_disabled_snapshots(self):
        self.assertEqual(len(TASKS), 21)
        variants = [(t, None) for t in TASKS] + [(t, False) for t in TASKS if lw_classes(t)[1] in SWITCHES]
        self.assertEqual(len(variants), 30)
        for task, flag in variants:
            with self.subTest(task=task, flag=flag):
                cfg, agent, identity = resolve(task, flag)
                sources = {k: {"content_utf8": yaml.dump(to_dict(v), Dumper=_Dumper, sort_keys=False)}
                           for k, v in (("agent", agent), ("environment", cfg))}
                contract = live_contract(task, cfg, agent)
                self.assertEqual(contract, saved_contract(identity, dict(source_files=sources)))
                self.assertEqual(contract["output_width"], 10)
                self.assertEqual(contract["control_dt_s"], .02)
                self.assertEqual(contract["policy_key"] == "student", "-student-" in task)
                if "-LW-wheel-" in task:
                    widths = {"Dwaq": 195, "Roa": 390, "teacher": 256, "student": 390}
                    self.assertEqual(contract["input_width"], widths[task.split("-")[-2]])
                if flag is False:
                    self.assertIs(contract["use_velocity_estimation"], False)

    def test_wheel_export_rejects_changed_scene_with_identical_tensor_contract(self):
        task = "RobotLab-Isaac-Velocity-Flat-LW-wheel-Dwaq-v0"
        cfg, agent, identity = resolve(task)
        contract = live_contract(task, cfg, agent)
        identity["training"] = dict(command=["--task", task], hydra_overrides=[])
        cfg.scene.base_contact_forces.history_length = 3
        sources = {k: {"content_utf8": yaml.dump(to_dict(v), Dumper=_Dumper, sort_keys=False)}
                   for k, v in (("agent", agent), ("environment", cfg))}
        config = dict(source_files=sources, log_directory="/fixture", resolved_identity=dict(
            runner_class=agent.class_name, algorithm_class=agent.algorithm.class_name))
        self.assertEqual(contract, saved_contract(identity, config))
        selection = dict(run_identity=dict(document=identity), effective_config=dict(path="/fixture", sha256="a"*64))
        plan = SimpleNamespace(task=task, selection_receipt=selection, tensor_contract=contract,
                               checkpoint={"path": "/fixture/model_7.pt"}, parity_contract=dict(seed=42, num_envs=4))
        args = SimpleNamespace(task=task, agent=None, physics=None, device="cpu")
        publisher = Mock()
        with (patch("evidence_provenance.read_reference", return_value=config),
              patch("evidence_provenance.capture_evaluator_source") as capture,
              patch.object(native, "open_environment") as launch,
              self.assertRaisesRegex(ValueError, "base_contact_forces.history_length.*training=3, current=4")):
            export_selected(args, [], plan, publisher)
        capture.assert_not_called()
        launch.assert_not_called()
        publisher.publish.assert_not_called()
