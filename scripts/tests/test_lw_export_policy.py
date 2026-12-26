# SPDX-License-Identifier: BSD-3-Clause
import unittest
import torch

from scripts.tests.test_lw_export_cfg import TASKS, SWITCHES, resolve
from scripts.tests.test_lw_amp_algorithm import build
from scripts.tests.test_lw_amp_combined_cfg import combined
from scripts.tests.test_lw_roa_model import build_runner as roa
from scripts.tests.test_lw_distil_checkpoint import build as distill
from scripts.tests.test_lw_dwaq_model import build_runner as dwaq
from scripts.reinforcement_learning.rsl_rl.evaluation.contracts import live_contract
from scripts.reinforcement_learning.rsl_rl.evaluation.export import encode_pair, load_pair
from scripts.reinforcement_learning.rsl_rl.evaluation.parity import max_error
from algorithm_profiles import lw_classes
from onnx_export_contract import (DYNAMIC_BATCH, STATIC_BATCH_1_OPSET18, STATIC_BATCH_1_SIMPLIFIED,
                                  get_onnx_export_contract)


def disabled(task):
    rough = "Rough" in task
    if "-Amp-Roa-" in task:
        return combined("Roa", rough, velocity=False, inference=True)
    if "-Roa-" in task:
        return roa("wheel" if "wheel" in task else "leg", "Rough" if rough else "Flat", enabled=False)
    return build(rough, command="CommandAmp" in task, velocity=False, inference=True)


class ExportPolicyTests(unittest.TestCase):
    @torch.inference_mode()
    def evaluate(self, task, runner, obs, profile_name, flag=None):
        cfg, agent, _ = resolve(task, flag)
        contract = live_contract(task, cfg, agent)
        policy = runner.get_inference_policy()
        profile = get_onnx_export_contract(profile_name)
        payloads, info = encode_pair(policy, contract, profile)
        self.assertEqual(info["contract"], profile)
        artifacts = load_pair(payloads, contract, profile)
        self.assertEqual(set(artifacts), {"jit", "onnx"})
        for size in (1, 4):
            ref = policy(obs[:size])
            for artifact in artifacts.values():
                actual = artifact(obs["policy"][:size])
                self.assertLessEqual(max_error(ref, actual), 1e-5)

    def test_all_disabled_velocity_policies(self):
        tasks = [task for task in TASKS if lw_classes(task)[1] in SWITCHES]
        self.assertEqual(len(tasks), 9)
        for task in tasks:
            with self.subTest(task=task):
                self.evaluate(task, *disabled(task), STATIC_BATCH_1_OPSET18, flag=False)

    def test_legacy_graph_profiles_are_explicit(self):
        for profile in (DYNAMIC_BATCH, STATIC_BATCH_1_SIMPLIFIED):
            with self.subTest(profile=profile):
                self.evaluate("RobotLab-Isaac-Velocity-Flat-LW-wheel-Dwaq-v0", *dwaq(), profile)

    def test_teacher_embeds_nonidentity_normalization_and_student_needs_no_teacher(self):
        for role in ("teacher", "student"):
            runner, obs = distill("leg", role)
            if role == "teacher":
                norm = runner.get_inference_policy().obs_normalizer
                norm._mean.fill_(.5)
                norm._std.fill_(2.)
                norm._var.fill_(4.)
            self.evaluate(f"RobotLab-Isaac-Velocity-Rough-LW-leg-{role}-v0", runner,
                          obs.select("policy"), STATIC_BATCH_1_OPSET18)
