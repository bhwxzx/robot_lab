# SPDX-License-Identifier: BSD-3-Clause
"""Strict, inference-only checkpoint selection for the installed RSL-RL runners."""

import hashlib
import io

import torch


def policy_key(runner):
    from rsl_rl.runners import DistillationRunner

    return "student" if isinstance(runner, DistillationRunner) else "actor"


def load_policy(runner, payload: bytes, digest: str, device):
    # Deserialize the same bytes that were hashed. In particular a teacher
    # checkpoint must never turn into a randomly initialized student policy.
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("checkpoint SHA-256 mismatch")
    key = policy_key(runner)
    state = torch.load(io.BytesIO(payload), weights_only=True, map_location="cpu")
    if not isinstance(state, dict) or not state.get(key + "_state_dict"):
        raise ValueError(f"expected RSL-RL 6.x {key} checkpoint")
    runner.alg.load(state, load_cfg={key: True}, strict=True)
    policy = runner.get_inference_policy(device=device)
    if policy.training or any(not torch.isfinite(t).all() for t in policy.state_dict().values()):
        raise ValueError("invalid inference policy or nonfinite weights")
    return policy


def check_configuration(cfg, agent, identity, config, plan):
    """Reject source/config or checkpoint drift before opening a simulator."""
    import re
    from copy import deepcopy
    from pathlib import Path

    import yaml
    from isaaclab.app.sim_launcher import validate_launch
    from isaaclab.utils import to_dict
    from isaaclab.utils.io.yaml import _Dumper

    from algorithm_profiles import check_lw_identity, class_name
    from capture_effective_training_config import _parse_yaml, velocity_switch
    from .native import launch_options

    if cfg.video_recorders or cfg.scene.export_usd_path is not None or cfg.export_io_descriptors:
        raise ValueError("LW evaluation cannot use post-reset recorders or export scene files")
    # validate_launch resolves backend defaults in place. Keep the configuration
    # used for snapshot comparison and the actual launch unchanged.
    probe = deepcopy(cfg)
    _, kit_sources = validate_launch(probe, launch_options(probe, video=getattr(plan, "video_path", None) is not None))
    if kit_sources:
        raise ValueError(f"LW Native evaluation cannot launch Kit: {kit_sources}")
    pair = check_lw_identity(identity)
    if (class_name(agent.class_name), class_name(agent.algorithm.class_name)) != pair:
        raise ValueError("registered LW runner/algorithm mismatch")
    path = Path(plan.checkpoint["path"])
    if path.parent != Path(config["log_directory"]) or not re.fullmatch(r"model_[0-9]+\.pt", path.name):
        raise ValueError("checkpoint outside the effective training run")
    resolved = config["resolved_identity"]
    if (class_name(resolved["runner_class"]), class_name(resolved["algorithm_class"])) != pair:
        raise ValueError("saved LW runner/algorithm mismatch")
    options = getattr(plan, "scenario_contract", {}).get("scenario_overrides", {})
    if "evaluation.dwaq_mode" in options and pair[1] not in {"DwaqPPO", "AmpDwaqPPO"}:
        raise ValueError("DWAQ controller requires a DWAQ algorithm")
    if "evaluation.roa_mode" in options and pair[1] not in {"RoaPPO", "AmpRoaPPO"}:
        raise ValueError("ROA controller requires a ROA algorithm")

    def snapshot(part):
        return _parse_yaml(config["source_files"][part]["content_utf8"], label=part)

    def live(part):
        return _parse_yaml(yaml.dump(to_dict(part), Dumper=_Dumper, sort_keys=False), label="resolved")

    saved, saved_agent = snapshot("agent")
    actual, live_agent = live(agent)
    if velocity_switch(saved) != velocity_switch(actual):
        raise ValueError("velocity estimation differs from effective configuration")
    for key in ("actor", "student", "obs_groups", "clip_actions", "critic", "teacher"):
        if saved_agent["items"].get(key) != live_agent["items"].get(key):
            raise ValueError(f"inference configuration differs from saved agent.{key}")
    _, saved_env = snapshot("environment")
    _, live_env = live(cfg)
    # Compare the observation and action contracts, excluding only explicit
    # scenario changes. Training population, RSI, rendering and log paths differ.
    for key in options:
        if key.startswith("evaluation."):
            continue
        parts = key.removeprefix("env.").split(".")
        if parts[0] not in {"observations", "actions"}:
            continue
        if getattr(plan, "export_inputs", None) and (parts[0] == "actions" or "params" in parts):
            # A changed joint selector can permute channels while preserving every tensor shape.
            continue
        for node in (saved_env, live_env):
            for component in parts[:-1]:
                node = node["items"][component]
            node["items"].pop(parts[-1])
    for key in ("observations", "actions", "decimation"):
        if saved_env["items"][key] != live_env["items"][key]:
            raise ValueError(f"inference configuration differs from saved env.{key}")
    for key in ("dt", "gravity"):
        if saved_env["items"]["sim"]["items"][key] != live_env["items"]["sim"]["items"][key]:
            raise ValueError(f"simulation configuration differs from saved env.sim.{key}")
