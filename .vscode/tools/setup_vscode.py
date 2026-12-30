# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check the selected Python environment and create missing VS Code workspace files."""

from __future__ import annotations

import argparse
import json
import sys
from importlib import metadata, util
from pathlib import Path

TOOLS = Path(__file__).absolute().parent
ROOT = TOOLS.parents[1]
# Native physics, RL, tasks and their asset/schema imports. The dependency-only
# isaaclab-dev package has no Python module and is absent on the workstation.
COMPONENTS = (
    "isaaclab",
    "isaaclab-tasks",
    "isaaclab-rl",
    "isaaclab-ov",
    "isaaclab-newton",
    "isaaclab-assets",
    "isaaclab-isaacsim",
)


def check_source(module: str, source: str) -> None:
    """Check import resolution without initializing a simulator or loading tasks."""
    expected = (ROOT / source / module / "__init__.py").resolve()
    origin = getattr(util.find_spec(module), "origin", None)
    if not origin or Path(origin).resolve() != expected or not expected.is_file():
        raise ValueError(f"Expected {module} at {expected}, found {origin}. Check the interpreter and PYTHONPATH.")


def environment_paths() -> list[str]:
    """Validate editable sources before using them for Python analysis."""
    if sys.version_info[:2] != (3, 12):
        raise ValueError(f"Select Python 3.12 for Isaac Lab 3.1. Found {sys.version.split()[0]} at {sys.executable}.")

    import tomllib

    paths = ["source/robot_lab"]
    check_source("robot_lab", paths[0])
    from robot_lab.rl.rsl_rl_runtime import check_rsl_rl_installation

    check_rsl_rl_installation()
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    packages = {p["name"]: p for p in lock["package"]}
    for name in COMPONENTS:
        package = packages[name]
        installed = metadata.version(name)
        if installed != package["version"]:
            raise ValueError(f"Expected {name} {package['version']} from uv.lock, found {installed}.")
        source = package["source"]["editable"]
        check_source(name.replace("-", "_"), source)
        paths.append(source)
    return paths


def configure(vscode: Path, paths: list[str], *, check: bool) -> None:
    """Compare both files with the templates. Only create missing files on explicit setup."""
    if vscode.is_symlink():
        raise ValueError(f"Refusing to follow a workspace directory symlink at {vscode}.")
    settings = json.loads((TOOLS / "settings.template.json").read_text(encoding="utf-8"))
    # Preserve the selected venv executable, even when it links to the base Python.
    settings["python.defaultInterpreterPath"] = sys.executable
    settings["python.analysis.extraPaths"] = paths
    files = {
        "settings.json": (json.dumps(settings, indent=4, ensure_ascii=False) + "\n").encode("utf-8"),
        "launch.json": (TOOLS / "launch.template.json").read_bytes(),
    }
    for name, content in files.items():
        target = vscode / name
        if target.is_symlink():
            print(f"{name}: keeping symlink")
        elif target.exists():
            if not target.is_file():
                raise ValueError(f"Expected a regular file at {target}.")
            status = "matches template" if target.read_bytes() == content else "differs from template"
            print(f"{name}: {status}, keeping existing file")
        elif check:
            print(f"{name}: missing")
        else:
            # Exclusive creation also protects a file or link that appears after the check.
            with target.open("xb") as stream:
                stream.write(content)
            print(f"{name}: created")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--check", action="store_true", help="Check the environment and workspace without writing.")
    args = parser.parse_args()
    try:
        paths = environment_paths()
        print(f"Python {sys.version.split()[0]}, RSL-RL {metadata.version('rsl-rl-lib-extras')}")
        print("python.defaultInterpreterPath:", sys.executable)
        print("python.analysis.extraPaths:", json.dumps(paths, indent=4))
        configure(TOOLS.parent, paths, check=args.check)
    except KeyError as error:
        parser.exit(1, f"{parser.prog}: missing entry {error} in uv.lock\n")
    except (ImportError, OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    main()
