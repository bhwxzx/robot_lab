# SPDX-License-Identifier: BSD-3-Clause
"""Strict, inference-only checkpoint selection for the installed RSL-RL runners."""

import hashlib
import io

import torch
import yaml


def is_wheel_velocity(task: str) -> bool:
    return task.startswith("RobotLab-Isaac-Velocity-") and "-LW-wheel-" in task


class _Snapshot(yaml.constructor.SafeConstructor):
    """Read Isaac Lab YAML nodes without constructing arbitrary Python objects."""

    def construct_mapping(self, node, deep=False):
        values = super().construct_mapping(node, deep=deep)
        if len(values) != len(node.value):
            raise ValueError("Duplicate key in configuration snapshot")
        return values


_Snapshot.add_constructor("tag:yaml.org,2002:python/tuple", yaml.constructor.SafeConstructor.construct_sequence)

_MISSING = object()
_ROBOT_FIELDS = (
    "sim.dt", "decimation", "scene.robot.joint_ordering", "scene.robot.body_ordering",
    "scene.robot.init_state.joint_pos", "scene.robot.init_state.joint_vel",
)
_SENSOR_PATHS = ("filter_prim_paths_expr", "sensor_shape_prim_expr", "filter_shape_prim_expr")
_DELAYS = "events.randomize_actuator_delays.params"
_RANDOMIZATION = {
    "events.randomize_reset_joints.params.position_range",
    "events.randomize_reset_joints.params.velocity_range",
    f"{_DELAYS}.strategy",
    f"{_DELAYS}.fixed_steps",
    *(f"{_DELAYS}.fixed_steps.{group}" for group in ("legs", "foots", "wheels")),
}


def _snapshot(root, name):
    if not isinstance(root, yaml.MappingNode):
        raise ValueError(f"Expected a mapping in params/{name}.yaml")
    try:
        return _Snapshot().construct_document(root)
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid params/{name}.yaml: {error}") from error


def _live_snapshot(cfg):
    from isaaclab.utils import to_dict
    from isaaclab.utils.dict import replace_slices_with_strings

    return replace_slices_with_strings(to_dict(cfg))


def _field(value, path, template=None):
    for key in path.split("."):
        if not isinstance(value, dict) or key not in value:
            return _MISSING
        value = value[key]
    if template is None:
        return value
    # InteractiveScene expands the macro in place before training writes params/env.yaml.
    from isaaclab.cloner import expand_env_regex_ns

    if key == "prim_path" and isinstance(value, str):
        return expand_env_regex_ns(value, template)
    if key in _SENSOR_PATHS and isinstance(value, list):
        return [expand_env_regex_ns(p, template) if isinstance(p, str) else p for p in value]
    return value


def _compare_field(path, saved, current, overrides):
    """Report the first differing leaf, retaining the order of channels and sensor partners."""
    if saved is not _MISSING and path in overrides:
        saved = overrides[path]
    if isinstance(saved, dict) and isinstance(current, dict):
        for key in sorted(saved.keys() | current.keys(), key=str):
            _compare_field(f"{path}.{key}", saved.get(key, _MISSING), current.get(key, _MISSING), overrides)
        if path in ("env.actions", "env.observations.policy"):
            # Manager terms are concatenated in declaration order. Scalar group settings are not channels.
            before = [k for k, v in saved.items() if isinstance(v, dict)]
            after = [k for k, v in current.items() if isinstance(v, dict)]
            _compare_field(f"{path}.term_order", before, after, overrides)
        return
    if isinstance(saved, (list, tuple)) and isinstance(current, (list, tuple)) and len(saved) == len(current):
        for i, (left, right) in enumerate(zip(saved, current, strict=True)):
            _compare_field(f"{path}[{i}]", left, right, overrides)
        return
    if saved is _MISSING or type(saved) is not type(current) or saved != current:
        before = "<missing>" if saved is _MISSING else repr(saved)
        after = "<missing>" if current is _MISSING else repr(current)
        raise ValueError(f"Configuration differs at {path}: training={before}, current={after}")


def check_velocity_agent(saved_root, agent):
    """Check the inference models and observation routing, independent of the training budget and logger."""
    saved, current = _snapshot(saved_root, "agent"), _live_snapshot(agent)
    if "policy" in saved:
        raise ValueError("Legacy policy in params/agent.yaml. Expected RSL-RL 6.x.")
    paths = ["class_name", "algorithm.class_name", "obs_groups", "clip_actions"]
    paths.extend(key for key in ("actor", "student", "critic", "teacher", "use_velocity_estimation")
                 if key in saved or key in current)
    for path in paths:
        _compare_field(f"agent.{path}", _field(saved, path), _field(current, path), {})


def check_policy_architecture(data, task, agent, role):
    """Check the AMP and ROA switches shared by playback and local training resume."""
    if hasattr(agent, "amp_history_length"):
        from rsl_rl.utils import resolve_callable

        algorithm = resolve_callable(agent.algorithm.class_name)
        amp = data.get("amp_contract")
        if (not isinstance(amp, dict) or amp.get("algorithm") != algorithm.__name__
                or amp.get("velocity_estimation") != getattr(agent, "use_velocity_estimation", True)
                or amp.get("terrain") != agent.critic.terrain_dim):
            raise ValueError(f"AMP checkpoint contract mismatch for {task}")
    elif "amp_contract" in data:
        raise ValueError(f"Unexpected AMP checkpoint for {task}")
    velocity = getattr(getattr(agent, role), "use_velocity_estimation", None)
    if "use_velocity_estimation" in data and data["use_velocity_estimation"] != velocity:
        raise ValueError("ROA velocity architecture mismatch")


def check_velocity_environment(saved_root, cfg, *, wheel):
    """Compare the channels seen by the policy before keyboard or other playback changes."""
    saved, current = _snapshot(saved_root, "env"), _live_snapshot(cfg)
    allowed = {}
    noise = "observations.policy.enable_corruption"
    if (type(cfg).__name__.endswith("_Play") and _field(current, noise) is False
            and _field(saved, noise) is True):
        allowed[f"env.{noise}"] = False
    paths = ["sim.gravity", "observations.policy", "actions"]
    if wheel:
        _check_wheel_fields(saved, current, cfg, playback=True, overrides=None)
    else:
        paths.extend(_ROBOT_FIELDS)
    for path in paths:
        _compare_field(f"env.{path}", _field(saved, path), _field(current, path), allowed)


def check_wheel_environment(saved_root, cfg, *, playback=False, overrides=None):
    """Compare the Wheel physical configuration before playback, evaluation or export."""
    _check_wheel_fields(_snapshot(saved_root, "env"), _live_snapshot(cfg), cfg, playback=playback, overrides=overrides)


def _check_wheel_fields(saved, current, cfg, *, playback, overrides):
    paths = [
        *_ROBOT_FIELDS, "scene.clone_cfg.clone_template", "scene.robot.prim_path",
        "scene.robot.spawn.usd_path", "scene.robot.spawn.func", "scene.robot.spawn.scale",
        "scene.robot.spawn.variants", "scene.robot.spawn.activate_contact_sensors",
        "scene.robot.spawn.articulation_props", "scene.robot.actuators",
        "events.randomize_reset_joints", "events.randomize_actuator_delays", "terminations.illegal_contact",
    ]
    for sensor in ("base_contact_forces", "contact_forces"):
        paths.extend(f"scene.{sensor}.{key}" for key in (
            "class_type", "prim_path", *_SENSOR_PATHS, "update_period", "history_length",
        ))
    if not playback:
        paths.append("rewards.undesired_contacts")

    # Only the explicitly requested randomization settings can differ. Never discard a whole
    # event, which would also mask a changed sampler or a disabled clearance check.
    allowed = {"env." + key.removeprefix("env."): value for key, value in (overrides or {}).items()
               if key.removeprefix("env.") in _RANDOMIZATION}
    template = cfg.scene.clone_cfg.clone_template
    strategy = f"{_DELAYS}.strategy"
    if playback and type(cfg).__name__.endswith("_Play") and _field(current, strategy) == "off":
        allowed[f"env.{strategy}"] = "off"
    for path in paths:
        _compare_field(f"env.{path}", _field(saved, path, template), _field(current, path, template), allowed)


def policy_key(runner):
    from rsl_rl.runners import DistillationRunner

    return "student" if isinstance(runner, DistillationRunner) else "actor"


def motion_distribution(actor):
    """Expose the learned parameter and the standard deviation used by the 6.x sampler."""
    from rsl_rl.modules.distribution import GaussianDistribution

    dist = actor.distribution
    if type(dist) is not GaussianDistribution or dist.std_type not in ("scalar", "log"):
        raise ValueError("LW tracking requires a Gaussian actor")
    param = (dist.std_param if dist.std_type == "scalar" else dist.log_std_param).detach()
    if param.shape != (10,) or not torch.isfinite(param).all():
        raise ValueError("invalid LW actor standard deviations")
    std = (param.clamp(*dist.std_range) if dist.std_type == "scalar" else param.clamp(*dist.log_std_range).exp())
    if not torch.isfinite(std).all() or not (std > 0).all():
        raise ValueError("invalid effective action standard deviations")
    return dict(noise_std_type=dist.std_type, parameter=param.tolist(), action_std=std.tolist())


def replay_actor(payload, digest, *, std_type, std_range=(1e-6, 1e6)):
    """Rebuild the approved 590-to-10 LW MLP for independent mean replay on CPU."""
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("LW replay checkpoint SHA-256 mismatch")
    data = torch.load(io.BytesIO(payload), weights_only=True, map_location="cpu")
    if not isinstance(data, dict) or "model_state_dict" in data or "actor_state_dict" not in data:
        raise ValueError("expected a native LW actor checkpoint")
    with torch.random.fork_rng(devices=[]):
        example = TensorDict({"policy": torch.zeros(1, 590)}, batch_size=[1])
        actor = MLPModel(example, {"actor": ["policy"]}, "actor", 10, hidden_dims=[512, 256, 128],
                         activation="elu", obs_normalization=False,
                         distribution_cfg=dict(class_name="GaussianDistribution", std_type=std_type, std_range=std_range))
    actor.load_state_dict(data["actor_state_dict"], strict=True)
    if any(not torch.isfinite(value).all() for value in actor.state_dict().values()):
        raise ValueError("nonfinite motion policy weights")
    return actor.eval().requires_grad_(False)


def load_policy(runner, payload: bytes, digest: str, device):
    # Deserialize the same bytes that were hashed. In particular a teacher
    # checkpoint must never turn into a randomly initialized student policy.
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("checkpoint SHA-256 mismatch")
    key = policy_key(runner)
    state = torch.load(io.BytesIO(payload), weights_only=True, map_location="cpu")
    if not isinstance(state, dict) or "model_state_dict" in state or not state.get(key + "_state_dict"):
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

    from isaaclab.app.sim_launcher import validate_launch
    from isaaclab.utils import to_dict
    from isaaclab.utils.io.yaml import _Dumper

    from algorithm_profiles import check_lw_identity, class_name, lw_motion_task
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
    saved_root, saved_env = snapshot("environment")
    _, live_env = live(cfg)
    if is_wheel_velocity(identity["task"]):
        check_wheel_environment(saved_root, cfg, overrides=options)
    if lw_motion_task(identity["task"]):
        for key in ("commands", "events", "terminations", "rewards"):
            if saved_env["items"][key] != live_env["items"][key]:
                raise ValueError(f"motion configuration differs from saved env.{key}")
        for key in ("robot", "contact_forces", "terrain"):
            if saved_env["items"]["scene"]["items"][key] != live_env["items"]["scene"]["items"][key]:
                raise ValueError(f"motion configuration differs from saved scene.{key}")
        if saved_env["items"]["sim"]["items"]["physics"] != live_env["items"]["sim"]["items"]["physics"]:
            raise ValueError("motion physics differs from training")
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
