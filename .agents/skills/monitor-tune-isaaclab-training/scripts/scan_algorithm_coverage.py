#!/usr/bin/env python3
"""Check LW training and evaluation profiles against registered RSL-RL configurations."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

from algorithm_profiles import (
    DEFAULT_REGISTRY_PATH,
    ProfileError,
    check_lw_identity,
    class_name,
    load_registry,
    match_profile,
    require_lw_runtime,
)

ROOT = Path(__file__).resolve().parents[4]
LAUNCHERS = ROOT / "scripts/reinforcement_learning/rsl_rl"
sys.path.insert(0, str(LAUNCHERS))
from cli_args import validate_lw_task  # noqa: E402


def _registered_agents(config_root: Path, backend: str):
    """Resolve each training ID and agent entry once, without creating an environment."""
    require_lw_runtime()
    import gymnasium as gym
    import robot_lab.tasks
    from isaaclab_tasks.utils import resolve_task_config

    if config_root.resolve() != Path(robot_lab.__file__).resolve().parent:
        raise ProfileError(f"robot_lab was not imported from {config_root}")
    tasks = sorted(task for task in gym.registry if task.startswith("RobotLab-") and "-Play-" not in task)
    for task in tasks:
        entries = gym.registry[task].kwargs
        if "rsl_rl_cfg_entry_point" not in entries:
            raise ProfileError(f"missing default RSL-RL agent for {task}")
        for entry in sorted(k for k in entries if k.startswith("rsl_rl_") and k.endswith("_cfg_entry_point")):
            try:
                _, agent = resolve_task_config(task, entry, play_mode=False, overrides=[])
                if hasattr(agent, "resolve_amp_policy"):
                    agent.resolve_amp_policy()
                agent.validate()
                runner = class_name(agent.class_name)
                algorithm = class_name(agent.algorithm.class_name)
            except (ValueError, TypeError, AttributeError, ImportError, KeyError, RuntimeError) as exc:
                raise ProfileError(f"cannot resolve {task} / {entry}: {exc}") from exc
            yield dict(task=task, agent=entry, source=entries[entry], backend=backend,
                       runner=runner, algorithm=algorithm)


def scan(
    registry: dict[str, Any],
    entrypoint: Path,
    evaluation_entrypoint: Path,
    config_root: Path,
    backend: str,
) -> dict[str, Any]:
    """Compare registered runner/algorithm pairs with the evaluator's identity and profile checks."""
    if backend not in {"rsl_rl", "isaaclab"}:
        raise ProfileError("expected the native RSL-RL backend")
    for path, name in ((entrypoint, "train.py"), (evaluation_entrypoint, "evaluate_policy.py")):
        if not path.is_file() or path.resolve() != LAUNCHERS / name:
            raise ProfileError(f"expected this checkout's native launcher {LAUNCHERS / name}")
    configured = list(_registered_agents(config_root, backend))
    if not configured:
        raise ProfileError("no registered RobotLab training configurations")

    runners = {row["runner"] for row in configured}
    specific = {
        runner for profile in registry["profiles"] if not profile["is_generic"]
        for runner in profile["match"]["runner_classes"] if runner != "*"
    }
    supported = set()
    unmatched = []
    rejected = []
    for row in configured:
        profile = match_profile(registry, backend, row["algorithm"], row["runner"])
        if profile["is_generic"]:
            unmatched.append({**row, "matched_profile": profile["id"]})
        try:
            validate_lw_task(row["task"], row["agent"])
            check_lw_identity(row)
        except ValueError as exc:
            # A shared runner may still support other algorithms or tasks.
            rejected.append({**row, "reason": str(exc)})
        else:
            supported.add(row["runner"])

    return {
        "schema_version": 1,
        "backend": backend,
        "entrypoint": str(entrypoint),
        "entrypoint_runners": sorted(runners),
        "evaluation_entrypoint": str(evaluation_entrypoint),
        "evaluation_entrypoint_runners": sorted(supported),
        "specific_profile_runners": sorted(specific),
        "uncovered_entrypoint_runners": sorted(runners - specific),
        "uncovered_evaluation_runners": sorted(runners - supported),
        "configured_identities": configured,
        "unmatched_configured_identities": unmatched,
        "uncovered_evaluation_identities": rejected,
        "upgrade_candidate_required": bool(runners - specific or rejected or unmatched),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--entrypoint",
        default="scripts/reinforcement_learning/rsl_rl/train.py",
    )
    parser.add_argument(
        "--config-root",
        default="source/robot_lab/robot_lab",
    )
    parser.add_argument(
        "--evaluation-entrypoint",
        default="scripts/reinforcement_learning/rsl_rl/evaluate_policy.py",
    )
    parser.add_argument("--backend", default="rsl_rl")
    parser.add_argument("--registry", default=str(DEFAULT_REGISTRY_PATH))
    parser.add_argument("--fail-on-uncovered", action="store_true")
    args = parser.parse_args()
    try:
        # Keep the CLI output machine-readable when Isaac Lab reports configuration paths.
        with redirect_stdout(sys.stderr):
            result = scan(
                load_registry(args.registry),
                Path(args.entrypoint),
                Path(args.evaluation_entrypoint),
                Path(args.config_root),
                args.backend,
            )
    except (ValueError, ImportError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False))
    if args.fail_on_uncovered and result["upgrade_candidate_required"]:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
