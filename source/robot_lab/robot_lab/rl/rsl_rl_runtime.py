# SPDX-License-Identifier: BSD-3-Clause
"""Check the installed LW backend using only the standard library, before importing RSL-RL."""

import argparse
from importlib import metadata, util
from pathlib import Path


def check_rsl_rl_installation() -> None:
    """Reject an incompatible distribution or a module shadowing the installed package."""
    try:
        dist = metadata.distribution("rsl-rl-lib-extras")
        version = dist.version
    except metadata.PackageNotFoundError as error:
        raise ValueError("LW requires the official rsl-rl-lib-extras 6.x package") from error
    if not version or not version.startswith("6."):
        raise ValueError(f"LW requires RSL-RL 6.x, found {version}")

    try:
        expected = Path(dist.locate_file("rsl_rl/__init__.py")).resolve(strict=True)
        origin = getattr(util.find_spec("rsl_rl"), "origin", None)
        if isinstance(origin, str) and origin and Path(origin).resolve() == expected:
            return
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        raise ValueError(f"Cannot locate RSL-RL. Check PYTHONPATH and the active environment. {error}") from error
    raise ValueError(f"Expected RSL-RL from {expected}, got {origin}. Check PYTHONPATH and the active environment.")


def check_rsl_rl_cli() -> None:
    """Report startup errors consistently for command-line entry points."""
    try:
        check_rsl_rl_installation()
    except ValueError as error:
        argparse.ArgumentParser(add_help=False).error(str(error))


if __name__ == "__main__":
    check_rsl_rl_cli()
