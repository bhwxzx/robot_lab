# SPDX-License-Identifier: Apache-2.0

"""Check installed package provenance without launching a simulator."""

import importlib.metadata as metadata
import subprocess
import sys
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class ImportTests(unittest.TestCase):
    def test_package_is_passive(self):
        subprocess.run(
            [
                sys.executable,
                "-IBc",
                "import sys, robot_lab, robot_lab.assets; "
                "assert {'robot_lab.tasks', 'omni.ext', 'omni.kit.app', 'isaacsim'}.isdisjoint(sys.modules)",
            ],
            check=True,
        )

    def test_editable_checkout_and_assets(self):
        import robot_lab
        from robot_lab.assets import ISAACLAB_ASSETS_DATA_DIR
        from robot_lab.assets.LW import LW_URDF_PATH, LW_USD_PATH

        source = ROOT / "source/robot_lab"
        self.assertEqual(Path(robot_lab.__file__).resolve().parent, source / "robot_lab")
        self.assertEqual(Path(ISAACLAB_ASSETS_DATA_DIR), source / "data")
        description = source / "data/Robots/LW/LW_description"
        self.assertEqual(Path(LW_USD_PATH), description / "usd/LW.usda")
        self.assertTrue(Path(LW_USD_PATH).is_file() and Path(LW_URDF_PATH).is_file())

    def test_runtime_matches_lock(self):
        import numba
        import numpy as np
        import rsl_rl

        self.assertEqual(sys.version_info[:2], (3, 12))
        lock = tomllib.loads((ROOT / "uv.lock").read_text())
        for package in lock["package"]:
            # The Conda checkout has the components but no dependency-only umbrella package.
            if package["name"] == "isaaclab-dev":
                continue
            with self.subTest(package=package["name"]):
                self.assertEqual(metadata.version(package["name"]), package["version"])
        official = metadata.distribution("rsl-rl-lib-extras").locate_file("rsl_rl/__init__.py")
        self.assertTrue(official.samefile(rsl_rl.__file__))
        self.assertEqual(numba.njit(lambda x: x.sum())(np.arange(4)), 6)


if __name__ == "__main__":
    unittest.main()
