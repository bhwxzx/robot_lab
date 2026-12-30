# SPDX-License-Identifier: Apache-2.0
"""LW playback configuration and CPU checks that run before simulation starts."""

import json
import warnings
from pathlib import Path

import torch
import yaml
from tensordict import TensorDict

from robot_lab.rl.rsl_rl_runtime import check_rsl_rl_installation

if __package__:
    from .cli_args import is_lw_velocity
    from .evaluation import policy as policy_checks
    from .evaluation.contracts import JOINTS, live_contract
    from .evaluation.motion_contracts import TERMS
else:
    from cli_args import is_lw_velocity
    from evaluation import policy as policy_checks
    from evaluation.contracts import JOINTS, live_contract
    from evaluation.motion_contracts import TERMS


def export_directory(request, checkpoint: Path) -> Path | None:
    """A bare --export_dir means the historical sibling of the selected checkpoint."""
    if request is None:
        return None
    directory = checkpoint.parent / "exported" if request is True else Path(request).expanduser()
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(f"Export directory already exists: {directory.absolute()}")
    return directory.resolve()


def prepare_motion(cfg, mode: str, show_reference: bool) -> None:
    if __package__:
        from .evaluation.motion import digest, prepare
    else:
        from evaluation.motion import digest, prepare

    motion = cfg.commands.motion
    motion.debug_vis = show_reference
    scenario = {
        "num_envs": 1,
        "command_schedule": [],
        "scenario_overrides": {
            "evaluation.motion_mode": mode,
            "evaluation.motion_sha256": digest(Path(motion.motion_file)),
        },
    }
    prepare(cfg, scenario, record=False)


def _check_metadata(directory: Path, task: str, entry: str, cfg, agent) -> None:
    """Check provenance when present, including tasks with identical actor shapes."""
    run = directory / "run.json"
    if run.is_file():
        meta = json.loads(run.read_text(encoding="utf-8"))
        if (not isinstance(meta, dict) or meta.get("task") != task or meta.get("library") != "rsl_rl"
                or not isinstance(meta.get("metadata", {}), dict)
                or meta.get("metadata", {}).get("agent", entry) != entry):
            raise ValueError(f"Checkpoint run does not match {task} / {entry}: {run}")
    params = directory / "params" / "agent.yaml"
    if is_lw_velocity(task):
        missing = []
        for path in (params, params.with_name("env.yaml")):
            if not path.exists() and not path.is_symlink():
                missing.append(str(path))
                continue
            try:
                root = yaml.compose(path.read_text(encoding="utf-8"))
                if path == params:
                    policy_checks.check_velocity_agent(root, agent)
                else:
                    policy_checks.check_velocity_environment(root, cfg, wheel=policy_checks.is_wheel_velocity(task))
            except (OSError, ValueError, yaml.YAMLError) as error:
                raise ValueError(f"Incompatible configuration snapshot {path}: {error}") from error
        if missing:
            warnings.warn(f"Missing {', '.join(missing)}. Cannot verify all training settings for {task}.",
                          RuntimeWarning, stacklevel=2)
    elif params.is_file():
        saved = yaml.load(params.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
        if (not isinstance(saved, dict) or "policy" in saved
                or saved.get("class_name") != agent.class_name or not isinstance(saved.get("algorithm"), dict)
                or saved.get("algorithm", {}).get("class_name") != agent.algorithm.class_name):
            raise ValueError(f"Incompatible runner or algorithm in {params}")


def _policy_schema(task, cfg, agent, role):
    """Build the selected 6.x model on meta tensors without allocating or sampling weights."""
    check_rsl_rl_installation()
    from rsl_rl.utils import resolve_callable

    if hasattr(cfg.commands, "motion"):
        policy = cfg.observations.policy
        terms = [k for k, v in policy.to_dict().items() if isinstance(v, dict) and "func" in v]
        if (terms != list(TERMS) or policy.history_length != 10 or policy.history_order != "term"
                or policy.history_newest_first
                or not policy.flatten_history_dim or not policy.concatenate_terms):
            raise ValueError("LW BeyondMimic requires ten term-major frames, oldest first")
        width = sum(TERMS.values()) * policy.history_length
    else:
        width = live_contract(task, cfg, agent)["input_width"]
    model_cfg = getattr(agent, role).to_dict()
    # The AMP algorithm injects the runner's velocity switch when constructing its actor.
    if hasattr(agent, "amp_history_length") and hasattr(agent, "use_velocity_estimation"):
        model_cfg["use_velocity_estimation"] = agent.use_velocity_estimation
    model = resolve_callable(model_cfg.pop("class_name"))
    with torch.device("meta"):
        fields = {"policy": torch.empty(1, width)}
        if "privileged" in agent.obs_groups:
            # ROA also constructs a privileged encoder, even for student inference.
            if "privileged" in agent.obs_groups["critic"]:
                privileged = agent.critic.privileged_dim
                critic = agent.critic.frame_dim * agent.critic.history_length
            else:
                privileged = 223 if "-Rough-LW-leg-" in task else 30
                critic = model_cfg["frame_dim"] + 3 + privileged
            fields["privileged"] = torch.empty(1, privileged)
            fields["critic"] = torch.empty(1, critic)
        return model(TensorDict(fields, batch_size=[1]), agent.obs_groups, role, len(JOINTS), **model_cfg)


def read_checkpoint(path: Path, task: str, entry: str, cfg, agent, role: str) -> dict:
    """Keep the checked CPU tensors for strict inference-only loading, avoiding a second file read."""
    check_rsl_rl_installation()
    _check_metadata(path.parent, task, entry, cfg, agent)
    data = torch.load(path, weights_only=True, map_location="cpu")
    if not isinstance(data, dict) or "model_state_dict" in data:
        raise ValueError("Expected an RSL-RL 6.x checkpoint. Convert legacy weights separately.")
    weights = data.get(f"{role}_state_dict")
    if not isinstance(weights, dict) or not weights or {"actor_state_dict", "student_state_dict"} <= data.keys():
        raise ValueError(f"Expected an unambiguous RSL-RL 6.x {role} checkpoint for {task}")
    policy_checks.check_policy_architecture(data, task, agent, role)
    model = _policy_schema(task, cfg, agent, role)
    schema = model.state_dict()
    if any(not isinstance(t, torch.Tensor) or (k in schema and t.dtype != schema[k].dtype)
           for k, t in weights.items()):
        raise ValueError(f"Incompatible {role} tensor type for {task}")
    try:
        model.load_state_dict(weights, strict=True, assign=True)
    except RuntimeError as error:
        raise ValueError(f"Incompatible {role} weights for {task}: {error}") from error
    if any(not torch.isfinite(t).all() for t in weights.values()):
        raise ValueError(f"Nonfinite {role} weights for {task}")
    return data
