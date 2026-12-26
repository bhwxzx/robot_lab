# SPDX-License-Identifier: BSD-3-Clause
import unittest

import gymnasium as gym
import yaml
from isaaclab.utils import to_dict
from isaaclab.utils.io.yaml import _Dumper
import robot_lab.tasks  # noqa: F401

from scripts.reinforcement_learning.rsl_rl import policy_evaluation_evidence  # noqa: F401
from scripts.reinforcement_learning.rsl_rl.evaluation.contracts import live_contract, saved_contract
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
                if flag is False:
                    self.assertIs(contract["use_velocity_estimation"], False)
