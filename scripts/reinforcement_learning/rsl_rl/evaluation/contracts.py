# SPDX-License-Identifier: BSD-3-Clause
"""LW deployment interfaces. Offline receipt validation must work without a simulator."""

import json
import re

MAX_ERROR = 1e-5
JOINTS = [f"{side}_{part}_joint" for part in ("hip", "thigh", "shank", "foot", "wheel")
          for side in ("right", "left")]
BASE = dict(base_ang_vel=3, projected_gravity=3, velocity_commands=3, joint_pos=10, joint_vel=10, actions=10)
PRIVILEGED = dict(base_lin_vel=3, robot_joint_torque=10, robot_joint_acc=10, feet_lin_vel=6,
                  robot_mass=11, robot_inertia=99, robot_joint_pos=10, robot_joint_stiffness=10,
                  robot_joint_damping=10, robot_pos=3, robot_vel=6, robot_material_properties=33,
                  feet_contact_force=6)


def _channel(value, joint):
    if isinstance(value, dict):
        matches = [v for pattern, v in value.items() if re.fullmatch(pattern, joint)]
        if len(matches) != 1:
            raise ValueError(f"expected a single action setting for {joint}")
        return matches[0]
    return value


def _contract(task, algorithm, agent, policy, actions, init, dt, decimation, motion=None):
    if motion is not None:
        from .motion_contracts import motion_contract

        return motion_contract(task, algorithm, agent, policy, actions, init, dt, decimation, motion)
    teacher = "-teacher-" in task
    role = "student" if algorithm == "Distillation" else "actor"
    model = agent[role]
    if agent["obs_groups"][role] != ["policy"]:
        raise ValueError("LW deployment requires the policy observation group alone")
    terms = dict(BASE)
    if "-leg-" in task and "Amp" not in algorithm:
        terms["gait_phase"] = 2
    if teacher:
        terms.update(PRIVILEGED)
    active = [k for k, v in policy.items() if isinstance(v, dict) and "func" in v]
    if active != list(terms):
        raise ValueError(f"unexpected policy observation order: {active}")
    length = 1 if teacher else (5 if algorithm == "DwaqPPO" else 10)
    order = "term" if algorithm in {"PPO", "Distillation"} else "time"
    if ((policy["history_length"] or 1) != length or not policy["concatenate_terms"]
            or not policy["flatten_history_dim"] or (length > 1 and policy["history_order"] != order)
            or policy["history_newest_first"] or any(policy[k].get("history_newest_first") for k in terms)):
        raise ValueError("LW policy history length, layout or direction mismatch")
    frame = sum(terms.values())
    if model.get("frame_dim", frame) != frame or model.get("history_length", length) != length:
        raise ValueError("actor and observation history disagree")
    velocity = model.get("use_velocity_estimation", agent.get("use_velocity_estimation"))
    if algorithm in {"AmpPPO", "CommandAmpPPO", "RoaPPO", "AmpRoaPPO"}:
        if type(velocity) is not bool or agent.get("use_velocity_estimation", velocity) != velocity:
            raise ValueError("missing or conflicting velocity switch")
    elif velocity is not None:
        raise ValueError("unexpected velocity switch")
    if "Dwaq" in algorithm:
        features = ["encoded_velocity", "encoded_latent", "current_obs"]
    elif "Roa" in algorithm:
        features = ["current_obs"] + (["code_vel"] if velocity else []) + ["hist_latent"]
    else:
        features = ["current_obs" if teacher else "policy_history"] + (["estimated_velocity"] if velocity else [])
    channels = []
    for name, cfg in actions.items():
        if cfg is None:
            continue
        if name not in ("joint_pos", "joint_vel") or not cfg["preserve_order"] or cfg["asset_name"] != "robot":
            raise ValueError("unrecognized LW action group")
        for joint in cfg["joint_names"]:
            offset = init[name] if cfg["use_default_offset"] else cfg["offset"]
            channels.append(dict(joint=joint, mode=name, scale=_channel(cfg["scale"], joint),
                                 clip=_channel(cfg["clip"], joint), offset=_channel(offset, joint)))
    if [c["joint"] for c in channels] != JOINTS or [c["mode"] for c in channels] != ["joint_pos"]*8 + ["joint_vel"]*2:
        raise ValueError("LW action order mismatch")
    if dt != .005 or decimation != 4 or type(model["obs_normalization"]) is not bool:
        raise ValueError("invalid LW timing or normalization")
    fields = [dict(name=k, width=width, scale=policy[k]["scale"], clip=policy[k]["clip"],
                   function=policy[k]["func"]) for k, width in terms.items()]
    value = dict(history_contract="current_observation" if teacher else f"flat_{order}_major_history",
                 normalization_contract="embedded" if model["obs_normalization"] else "none",
                 reset_contract="stateless_environment_reset" if teacher else "environment_history_reset",
                 actor_input_order=features, policy_key=role, requires_privileged_observations=teacher,
                 controller="student" if "Roa" in algorithm or role == "student" else "actor",
                 use_velocity_estimation=velocity, frame_width=frame, history_length=length,
                 history_order="single" if teacher else order, newest_first=False, observation_terms=fields,
                 action_channels=channels, clip_actions=agent.get("clip_actions"), control_dt_s=dt*decimation,
                 input_width=frame*length, output_width=len(channels), dtype="float32")
    return json.loads(json.dumps(value, allow_nan=False))


def live_contract(task, cfg, agent):
    from isaaclab.utils import to_dict

    return _contract(task, agent.algorithm.class_name.split(":")[-1].split(".")[-1], to_dict(agent),
                     to_dict(cfg.observations.policy), to_dict(cfg.actions), to_dict(cfg.scene.robot.init_state),
                     cfg.sim.dt, cfg.decimation,
                     to_dict(cfg.commands.motion) if hasattr(cfg.commands, "motion") else None)


def saved_contract(identity, config):
    """Read ordered fields, including python/tuple tags, without constructing tagged classes."""
    import yaml
    from algorithm_profiles import check_lw_identity, lw_motion_task
    from capture_effective_training_config import _mapping_items, _path_node, _scalar_value

    _, algorithm = check_lw_identity(identity)

    def plain(node):
        if isinstance(node, yaml.ScalarNode):
            return _scalar_value(node, label="deployment")
        if isinstance(node, yaml.SequenceNode):
            return [plain(v) for v in node.value]
        return {k: plain(v) for k, v in _mapping_items(node, label="deployment").items()}

    def root(name):
        return yaml.compose(config["source_files"][name]["content_utf8"])

    env = root("environment")

    def field(path):
        return plain(_path_node(env, tuple(path.split(".")), label="deployment"))

    return _contract(identity["task"], algorithm, plain(root("agent")), field("observations.policy"),
                     field("actions"), field("scene.robot.init_state"), field("sim.dt"), field("decimation"),
                     field("commands.motion") if lw_motion_task(identity["task"]) else None)


def check_runtime(contract, env, obs):
    mgr = env.unwrapped.observation_manager
    fields = contract["observation_terms"]
    length = contract["history_length"]
    if (mgr.active_terms["policy"] != [term["name"] for term in fields]
            or [d[0] for d in mgr.group_obs_term_dim["policy"]] != [term["width"]*length for term in fields]
            or list(env.unwrapped.scene["robot"].joint_names) != JOINTS
            or env.num_actions != contract["output_width"]
            or obs["policy"].shape != (env.num_envs, contract["input_width"])):
        raise ValueError("runtime observation or action layout differs from the selected policy")


def interface_mismatches(contract, config):
    """Compare the observable part of a supplied rl_sar interface. Matching is not hardware approval."""
    channels = contract["action_channels"]
    expected = dict(num_observations=contract["frame_width"], num_of_dofs=len(channels),
                    observations_history=list(reversed(range(contract["history_length"]))),
                    observations_history_priority=contract["history_order"], joint_mapping=list(range(10)),
                    wheel_indices=[i for i, c in enumerate(channels) if c["mode"] == "joint_vel"],
                    action_scale=[a["scale"] for a in channels])
    names = dict(base_ang_vel="ang_vel", projected_gravity="gravity_vec", velocity_commands="commands",
                 joint_pos="dof_pos", joint_vel="dof_vel")
    terms = contract["observation_terms"]
    expected["observations"] = [names.get(t["name"], t["name"]) for t in terms]
    for key, index in (("ang_vel_scale", 0), ("dof_pos_scale", 3), ("dof_vel_scale", 4)):
        expected[key] = terms[index]["scale"]
    scale = terms[2]["scale"]
    expected["commands_scale"] = scale if isinstance(scale, list) else [scale]*3
    mismatches = [k for k, v in expected.items() if config.get(k) != v]
    defaults = config.get("default_dof_pos", [])
    if len(defaults) != len(channels) or any(c["offset"] != (defaults[i] if c["mode"] == "joint_pos" else 0)
                                           for i, c in enumerate(channels)):
        mismatches.append("default_dof_pos")
    for key, i in (("clip_actions_lower", 0), ("clip_actions_upper", 1)):
        if config.get(key) != [c["clip"][i] if c["clip"] else None for c in channels]:
            mismatches.append(key)
    if contract["clip_actions"] is not None:
        mismatches.append("raw_action_clip")
    clip = config.get("clip_obs")
    if type(clip) not in (int, float) or any(t["clip"] != [-clip, clip] for t in terms[:6]):
        mismatches.append("clip_obs")
    if not config.get("clip_obs_before_scale", False) and any(t["scale"] != 1 for t in terms[:6]):
        mismatches.append("clip_obs_before_scale")
    if contract["requires_privileged_observations"]:
        mismatches.append("privileged_observations")
    return mismatches
