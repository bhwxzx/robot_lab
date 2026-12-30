# SPDX-License-Identifier: Apache-2.0

"""Check installed package provenance without launching a simulator."""

import importlib.metadata as metadata
import io
import json
import subprocess
import sys
import tomllib
import unittest
from contextlib import redirect_stdout
from importlib import util
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SETUP = ROOT / ".vscode/tools/setup_vscode.py"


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

    def test_default_lock_includes_video_and_onnx(self):
        # Packages installed separately on a workstation can hide gaps in the project lock.
        lock = tomllib.loads((ROOT / "uv.lock").read_text())
        packages = {pkg["name"]: pkg for pkg in lock["package"]}
        dev = {dep["name"]: dep for dep in packages["robot-lab"]["dev-dependencies"]["dev"]}
        self.assertIn("video", dev["isaaclab-dev"]["extra"])
        self.assertLessEqual({"imageio-ffmpeg", "onnxruntime", "onnxsim"}, dev.keys())
        self.assertLessEqual({"moviepy", "imageio-ffmpeg", "onnxruntime", "onnxsim"}, packages.keys())

    def test_video_and_onnx_runtime(self):
        import onnxruntime
        from imageio_ffmpeg import get_ffmpeg_exe
        from moviepy.video.io.ImageSequenceClip import ImageSequenceClip
        from onnxsim import simplify

        encoder = Path(get_ffmpeg_exe()).resolve()
        self.assertTrue(callable(ImageSequenceClip))
        self.assertTrue(encoder.is_file() and encoder.is_relative_to(Path(sys.prefix).resolve()), encoder)
        self.assertTrue(callable(simplify))
        self.assertIn("CPUExecutionProvider", onnxruntime.get_available_providers())


class VSCodeSetupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = util.spec_from_file_location("setup_vscode", SETUP)
        cls.setup = util.module_from_spec(spec)
        spec.loader.exec_module(cls.setup)

    def test_tasks_use_selected_interpreter(self):
        config = json.loads((ROOT / ".vscode/tasks.json").read_text())
        tasks = {task["label"]: task for task in config["tasks"]}
        for label, flags in (("check_python_env", ["--check"]), ("setup_python_env", [])):
            task = tasks[label]
            self.assertEqual(task["type"], "process")
            self.assertEqual(task["command"], "${command:python.interpreterPath}")
            self.assertEqual(task["args"], ["-B", "${workspaceFolder}/.vscode/tools/setup_vscode.py", *flags])

    def test_help_and_environment_are_passive(self):
        help_text = subprocess.check_output([sys.executable, "-IBS", SETUP, "--help"], text=True)
        self.assertIn("--check", help_text)
        subprocess.run(
            [
                sys.executable,
                "-IBc",
                "import runpy, sys; before = sys.path.copy(); "
                "runpy.run_path(sys.argv[1])['environment_paths'](); "
                "assert before == sys.path; "
                "assert {'isaaclab', 'isaacsim', 'omni.kit.app', 'robot_lab.tasks', 'rsl_rl'}.isdisjoint(sys.modules)",
                SETUP,
            ],
            cwd=ROOT.parent,
            check=True,
        )

    def test_reject_wrong_python_or_component_version(self):
        with patch.object(sys, "version_info", (3, 10)), self.assertRaisesRegex(ValueError, "Python 3.12"):
            self.setup.environment_paths()
        with patch.object(metadata, "version", return_value="0.0"), self.assertRaisesRegex(ValueError, "uv.lock"):
            self.setup.environment_paths()

    def test_reject_shadowed_sources(self):
        for module in ("robot_lab", "isaaclab_ov", "rsl_rl"):
            spec = util.spec_from_file_location(module, ROOT / "legacy" / module / "__init__.py")
            with self.subTest(module=module), patch.dict(sys.modules, {module: util.module_from_spec(spec)}):
                with self.assertRaisesRegex(ValueError, "PYTHONPATH"):
                    self.setup.environment_paths()

    def test_check_then_create_and_repeat(self):
        paths = self.setup.environment_paths()
        for name in ("robot_lab", "isaaclab", "isaaclab_ov", "isaaclab_newton"):
            self.assertTrue(any((ROOT / path / name / "__init__.py").is_file() for path in paths), name)
        self.assertNotIn("rsl_rl", paths)
        with TemporaryDirectory(prefix="robot lab ") as tmp, redirect_stdout(io.StringIO()) as output:
            folder = Path(tmp)
            tools = folder / "tools"
            tools.symlink_to(SETUP.parent, target_is_directory=True)
            with patch.object(self.setup, "TOOLS", tools), patch.object(sys, "argv", [str(SETUP), "--check"]):
                self.setup.main()
            self.assertEqual(list(folder.iterdir()), [tools])
            self.assertIn("settings.json: missing", output.getvalue())

            interpreter = folder / "selected python"
            interpreter.symlink_to(sys.executable)
            with patch.object(sys, "executable", str(interpreter)):
                self.setup.configure(folder, paths, check=False)
                settings = json.loads((folder / "settings.json").read_text())
                self.assertEqual(settings["python.defaultInterpreterPath"], str(interpreter))
                self.assertEqual(settings["python.analysis.extraPaths"], paths)
                self.assertNotIn("ros.distro", settings)
                self.assertEqual((folder / "launch.json").read_bytes(), (tools / "launch.template.json").read_bytes())
                self.setup.configure(folder, paths, check=False)
                self.assertIn("settings.json: matches template", output.getvalue())

    def test_preserve_local_jsonc_and_symlinks(self):
        with TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as output:
            folder = Path(tmp)
            settings = folder / "settings.json"
            personal = b'// Personal settings\r\n{"ros.distro": "humble",}\r\n'
            settings.write_bytes(personal)
            launch = folder / "launch.json"
            launch.symlink_to(folder / "missing")
            for check in (True, False):
                self.setup.configure(folder, [], check=check)
                self.assertEqual(settings.read_bytes(), personal)
                self.assertTrue(launch.is_symlink())
                self.assertFalse(launch.exists())
            self.assertIn("settings.json: differs from template", output.getvalue())
            self.assertIn("launch.json: keeping symlink", output.getvalue())
            link = folder / "workspace-link"
            link.symlink_to(folder, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "symlink"):
                self.setup.configure(link, [], check=False)


if __name__ == "__main__":
    unittest.main()
