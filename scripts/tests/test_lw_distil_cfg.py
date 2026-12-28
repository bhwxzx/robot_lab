# SPDX-License-Identifier: BSD-3-Clause
"""Configuration and launcher checks. Stub all Python invocations made by the shell."""

import os
import shlex
import subprocess
import sys
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
from isaaclab.managers import ObservationTermCfg, RewardTermCfg
from isaaclab_rl.entrypoints.backends import train_rsl_rl
from isaaclab_tasks.utils import resolve_task_config

import robot_lab.tasks  # noqa: F401
from scripts.reinforcement_learning.rsl_rl import cli_args

PREFIX = "RobotLab-Isaac-Velocity-Rough-LW-"
ROOT = Path(__file__).resolve().parents[2]
ENTRY = "rsl_rl_cfg_entry_point"


def resolve(mode, role, play=False, backend="ovphysx"):
    task = f"{PREFIX}{mode}-{role}{'-Play' if play else ''}-v0"
    return resolve_task_config(task, ENTRY, play_mode=play, overrides=[f"physics={backend}"])


def signatures(group):
    return [(k, v.func, v.scale, v.clip, repr(v.params)) for k, v in vars(group).items()
            if isinstance(v, ObservationTermCfg)]


class DistillationConfigTests(unittest.TestCase):
    def test_all_pairs(self):
        tasks = [t for t in gym.registry if t.startswith(PREFIX) and ("-teacher-" in t or "-student-" in t)]
        self.assertEqual(len(tasks), 8)
        for mode, play, backend in product(("leg", "wheel"), (True, False), ("ovphysx", "newton_mjwarp")):
            with self.subTest(mode=mode, play=play, backend=backend):
                env, ppo = resolve(mode, "teacher", play, backend)
                sim, dist = resolve(mode, "student", play, backend)
                ppo.validate()
                dist.validate()
                self.assertEqual(ppo.obs_groups, {"actor": ["policy"], "critic": ["critic"]})
                self.assertEqual(dist.obs_groups, {"student": ["policy"], "teacher": ["teacher"]})
                self.assertEqual(ppo.actor.to_dict(), dist.teacher.to_dict())
                self.assertEqual((ppo.class_name, dist.class_name), ("OnPolicyRunner", "DistillationRunner"))
                self.assertEqual((ppo.max_iterations, dist.max_iterations), (50000, 20000 if mode == "leg" else 30000))
                self.assertEqual(ppo.experiment_name, f"LW_{mode}_rough_teacher")
                self.assertEqual(dist.experiment_name, f"LW_{mode}_rough_student")
                noise = (ppo.actor.distribution_cfg.init_std, dist.student.distribution_cfg.init_std)
                self.assertEqual(noise, (1, 0.1))
                self.assertEqual((dist.algorithm.loss_type, dist.algorithm.gradient_length), ("mse", 1))
                self.assertTrue(all(m.obs_normalization for m in (ppo.actor, ppo.critic, dist.student, dist.teacher)))
                self.assertEqual(env.actions.to_dict(), sim.actions.to_dict())
                self.assertEqual(signatures(env.observations.policy), signatures(sim.observations.teacher))
                self.assertEqual(signatures(env.observations.critic), signatures(sim.observations.teacher))
                self.assertFalse(sim.observations.teacher.enable_corruption)
                policy = sim.observations.policy
                self.assertEqual(policy.enable_corruption, not play)
                self.assertEqual((policy.history_length, policy.flatten_history_dim), (10, True))
                self.assertEqual((policy.history_order, policy.history_newest_first), ("term", False))
                self.assertFalse(any(isinstance(v, RewardTermCfg) for v in vars(sim.rewards).values()))
                for cfg in (env, sim):
                    expected = "OvPhysxCfg" if backend == "ovphysx" else "NewtonCfg"
                    self.assertEqual(type(cfg.sim.physics).__name__, expected)
                    contact = cfg.scene.base_contact_forces
                    self.assertTrue(contact.prim_path.endswith("/base_link"))
                    part = "wheel" if mode == "leg" else "foot"
                    self.assertEqual(contact.filter_prim_paths_expr, [
                        f"{{ENV_REGEX_NS}}/Robot/{side}_{part}_link" for side in ("right", "left")
                    ])
                    delay = cfg.events.randomize_actuator_delays.params["strategy"]
                    self.assertEqual(delay, "off" if play else "random")

    def test_isolation(self):
        _, s = resolve("leg", "student")
        s.teacher.hidden_dims[0] = 7
        s.student.distribution_cfg.init_std = 5
        _, t = resolve("leg", "teacher")
        _, other = resolve("leg", "student")
        self.assertEqual(t.actor.hidden_dims, [512, 256, 128])
        self.assertEqual(other.teacher.to_dict(), t.actor.to_dict())
        self.assertEqual(other.student.distribution_cfg.init_std, 0.1)


class LaunchTests(unittest.TestCase):
    def invoke(self, *flags, scenario="ok", success=True):
        # The mock replaces both the validator and trainer. The actual validator is tested in memory.
        script = r"""
python() {
    if [[ $1 == - ]]; then
        cat >/dev/null
        if [[ $3 == *-teacher-v0 && $# == 3 ]]; then echo 12; return; fi
        [[ $SCENARIO != incomplete ]] || return 4
        echo "$2/model_42.pt"
        return
    fi
    printf 'TRAIN'; printf ' %q' "$@"; printf '\n'
    if [[ $SCENARIO == interrupted ]]; then kill -INT "$BASHPID"; fi
    if [[ $SCENARIO == failed ]]; then return 3; fi
    return 0
}
source scripts/start_distil.sh "$@"
"""
        result = subprocess.run(
            ["bash", "-c", script, "test", *flags], cwd=ROOT, text=True, capture_output=True,
            env={**os.environ, "SCENARIO": scenario}, timeout=15,
        )
        self.assertEqual(result.returncode == 0, success, result.stderr + result.stdout)
        return [shlex.split(line)[2:] for line in result.stdout.splitlines() if line.startswith("TRAIN ")]

    def test_pipeline_and_native_arguments(self):
        for mode, backend in (("leg", "ovphysx"), ("wheel", "newton_mjwarp")):
            teacher, student = self.invoke("--type", mode, "--physics", backend, "--num_envs=4")
            stamp = teacher[teacher.index("--run_timestamp") + 1]
            self.assertEqual(student[student.index("--run_timestamp") + 1], stamp)
            self.assertNotIn("--resume", student)
            self.assertNotIn("--checkpoint", teacher)
            self.assertEqual(student[student.index("--checkpoint") + 1],
                             str(ROOT / "logs/rsl_rl" / f"LW_{mode}_rough_teacher" / stamp / "model_42.pt"))
            for role, flags in (("teacher", teacher), ("student", student)):
                with patch.object(sys, "argv", ["test"]):
                    args = train_rsl_rl._parse_args(cli_args.native_argv(flags))
                    self.assertEqual(args.task, f"{PREFIX}{mode}-{role}-v0")
                    env, agent = resolve_task_config(args.task, args.agent)
                    self.assertEqual(args.run_timestamp, stamp)
                    self.assertEqual(args.logger, "tensorboard")
                    self.assertEqual(agent.experiment_name, f"LW_{mode}_rough_{role}")
                    self.assertEqual(agent.run_name, "")
                    self.assertEqual(args.num_envs, 4)
                    self.assertEqual(type(env.sim.physics).__name__, "NewtonCfg" if mode == "wheel" else "OvPhysxCfg")

    def test_no_handoff_after_failure_or_interrupt(self):
        for scenario in ("failed", "interrupted", "incomplete"):
            self.assertEqual(len(self.invoke(scenario=scenario, success=False)), 1)
        for flags in (("--type", "bad"), ("--physics", "bad"), ("--stage", "student"), ("--resume",)):
            self.assertEqual(self.invoke(*flags, success=False), [])

    def test_manual_stages_and_resume(self):
        file = str(Path(__file__).resolve())  # Existing stand-in for the shell's file check only.
        self.assertEqual(len(self.invoke("--stage=teacher")), 1)
        for resume in ([], ["--resume"]):
            student, = self.invoke("--stage", "student", "--checkpoint", file, *resume)
            self.assertEqual("--resume" in student, bool(resume))
            self.assertIn(file, student)
        teacher, student = self.invoke("--resume", "--checkpoint", file)
        self.assertIn("--resume", teacher)
        self.assertNotIn("--resume", student)
        self.assertNotIn(file, student)


if __name__ == "__main__":
    unittest.main()
