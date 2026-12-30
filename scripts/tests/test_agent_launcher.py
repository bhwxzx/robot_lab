# SPDX-License-Identifier: Apache-2.0
"""Exercise the zero and random agent launcher without starting Python or simulation from Bash."""

import os
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/start_test_agent.sh"
DEFAULT_TASK = "RobotLab-Isaac-Velocity-Flat-LW-wheel-Dwaq-v0"
OTHER_TASK = "RobotLab-Isaac-Velocity-Rough-LW-wheel-Roa-v0"

# Capture exec and preserve argument boundaries, including whitespace in Hydra overrides.
CAPTURE = r"""
exec() { printf '%s\0' "$PWD" "$@"; }
python() { exit 99; }
source "$0" "$@"
"""


def invoke(*flags):
    return subprocess.run(
        ["bash", "-c", CAPTURE, str(SCRIPT), *flags],
        cwd=ROOT.parent,
        capture_output=True,
        text=True,
        timeout=10,
    )


class AgentLauncherTests(unittest.TestCase):
    def arguments(self, *flags):
        result = invoke(*flags)
        self.assertEqual(result.returncode, 0, result.stderr)
        parts = result.stdout.split("\0")
        self.assertEqual(parts[:3], [str(ROOT), "python", "-B"])
        self.assertEqual(parts[-1], "")
        return parts[3:-1]

    def assert_rejected(self, *flags):
        result = invoke(*flags)
        self.assertEqual(result.returncode, 2, result.stdout)
        self.assertEqual(result.stdout, "")
        self.assertIn("start_test_agent.sh:", result.stderr)

    def test_executable_and_help(self):
        self.assertTrue(os.access(SCRIPT, os.X_OK))
        for flag in ("--help", "-h"):
            with self.subTest(flag=flag):
                result = invoke(flag)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("--agent zero|random", result.stdout)
                self.assertIn("--max_steps", result.stdout)
                self.assertNotIn("\0", result.stdout)

    def test_defaults_from_outside_repository(self):
        self.assertEqual(
            self.arguments(),
            ["scripts/tools/zero_agent.py", f"--task={DEFAULT_TASK}", "--num_envs=500"],
        )

    def test_both_agents_and_option_forms(self):
        for agent in ("zero", "random"):
            for joined in (False, True):
                with self.subTest(agent=agent, joined=joined):
                    flags = []
                    options = (("--agent", agent), ("--task", OTHER_TASK), ("--num_envs", "4"), ("--max_steps", "8"))
                    for key, value in options:
                        flags.extend([f"{key}={value}"] if joined else [key, value])
                    self.assertEqual(
                        self.arguments(*flags),
                        [f"scripts/tools/{agent}_agent.py", f"--task={OTHER_TASK}", "--num_envs=4", "--max_steps=8"],
                    )

    def test_native_flags_and_hydra_overrides_keep_their_boundaries(self):
        for physics in (["--physics", "ovphysx"], ["--physics=newton_mjwarp"]):
            with self.subTest(physics=physics):
                extra = ["--viz=none", "--device", "cuda:0", 'env.log_dir="/path with spaces/run"', "env.seed=42"]
                self.assertEqual(
                    self.arguments(*physics, "--agent=random", "--max_steps", "3", *extra),
                    [
                        "scripts/tools/random_agent.py",
                        f"--task={DEFAULT_TASK}",
                        "--num_envs=500",
                        *physics,
                        "--max_steps=3",
                        *extra,
                    ],
                )

    def test_reject_abbreviations_that_can_override_full_options(self):
        # Native argparse can otherwise consume a forwarded prefix and keep its last value.
        for key, value, override in (
            ("--task", DEFAULT_TASK, OTHER_TASK),
            ("--agent", "zero", "random"),
            ("--num_envs", "4", "40"),
            ("--max_steps", "8", "800"),
        ):
            for end in range(3, len(key)):
                prefix = key[:end]
                with self.subTest(key=key, prefix=prefix):
                    self.assert_rejected(key, value, f"{prefix}={override}")
                    self.assert_rejected(prefix, override)

    def test_reject_duplicate_and_missing_values(self):
        for key, value in (("--agent", "zero"), ("--task", DEFAULT_TASK), ("--num_envs", "2"), ("--max_steps", "8")):
            with self.subTest(key=key):
                self.assert_rejected(key, value, f"{key}={value}")
                self.assert_rejected(key)
                self.assert_rejected(f"{key}=")
                self.assert_rejected(key, "--viz=none")

    def test_reject_unknown_agent_and_nonpositive_or_fractional_counts(self):
        self.assert_rejected("--agent", "unknown")
        for key in ("--num_envs", "--max_steps"):
            for value in ("0", "-1", "2.5", "invalid"):
                with self.subTest(key=key, value=value):
                    self.assert_rejected(f"{key}={value}")


if __name__ == "__main__":
    unittest.main()
