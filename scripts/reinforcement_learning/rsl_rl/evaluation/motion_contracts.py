# SPDX-License-Identifier: Apache-2.0
"""The deterministic LW tracking actor consumes one already stacked observation."""

import hashlib
import json
from pathlib import Path

from .contracts import JOINTS, _channel

TERMS = dict(command=20, motion_anchor_ori_b=6, base_ang_vel=3, joint_pos=10, joint_vel=10, actions=10)
FUNCTIONS = ("generated_commands", "motion_anchor_ori_b", "base_ang_vel", "joint_pos_rel_without_wheel",
             "joint_vel_rel", "last_action")


def motion_contract(task, algorithm, agent, policy, actions, init, dt, decimation, motion):
    from algorithm_profiles import lw_motion_task
    from robot_lab.tasks.manager_based.beyondmimic.mdp.motion_data import LWMotion

    actor = agent["actor"]
    if (not lw_motion_task(task) or algorithm != "PPO" or agent["obs_groups"]["actor"] != ["policy"]
            or actor["class_name"] != "MLPModel" or list(actor["hidden_dims"]) != [512, 256, 128]
            or actor["activation"] != "elu" or actor["obs_normalization"] is not False
            or actor["distribution_cfg"]["class_name"] != "GaussianDistribution"
            or agent.get("clip_actions") is not None):
        raise ValueError("expected LW tracking PPO mean actor without normalization or action clipping")
    active = [k for k, v in policy.items() if isinstance(v, dict) and "func" in v]
    if (active != list(TERMS) or not policy["concatenate_terms"] or policy["concatenate_dim"] != -1
            or not policy["flatten_history_dim"] or policy["history_order"] != "term"
            or policy["history_newest_first"] or policy["history_length"] != 10):
        raise ValueError("unexpected LW motion history layout")
    fields = []
    start = 0
    for (key, width), function in zip(TERMS.items(), FUNCTIONS, strict=True):
        term = policy[key]
        params = term["params"]
        if (term["func"].split(":")[-1] != function or term["history_newest_first"]
                or term["scale"] is not None or list(term["clip"]) != [-100, 100]
                or term["delay_min_lag"] or term["delay_max_lag"] or term["modifiers"] or term["tensor_processors"]):
            raise ValueError(f"unsupported observation transform for {key}")
        if key in ("command", "motion_anchor_ori_b") and params["command_name"] != "motion":
            raise ValueError("expected the motion command")
        if key in ("joint_pos", "joint_vel"):
            asset = params["asset_cfg"]
            if asset["name"] != "robot" or not asset["preserve_order"] or list(asset["joint_names"]) != JOINTS:
                raise ValueError("unexpected tracking joint order")
        if key == "joint_pos" and list(params["wheel_asset_cfg"]["joint_names"]) != JOINTS[-2:]:
            raise ValueError("unexpected wheel mask")
        stop = start + width * 10
        fields.append(dict(name=key, width=width, start=start, stop=stop, function=term["func"],
                           scale=term["scale"], clip=term["clip"]))
        start = stop
    if list(actions) != ["joint_pos", "joint_vel"]:
        raise ValueError("unexpected position/velocity channel order")
    channels = []
    for name, joints, scale, action in (("joint_pos", JOINTS[:8], 0.25, "JointPositionAction"),
                                       ("joint_vel", JOINTS[8:], 1.0, "JointVelocityAction")):
        cfg = actions[name]
        if (cfg["asset_name"] != "robot" or not cfg["preserve_order"] or list(cfg["joint_names"]) != joints
                or not cfg["use_default_offset"] or cfg["class_type"].split(":")[-1] != action):
            raise ValueError("invalid LW tracking action channels")
        for joint in joints:
            clip = _channel(cfg["clip"], joint)
            if list(clip) != [-100, 100] or _channel(cfg["scale"], joint) != scale:
                raise ValueError("invalid LW action scale or clip")
            channels.append(dict(joint=joint, mode=name, scale=scale, clip=clip,
                                 offset=_channel(init[name], joint), use_default_offset=True))
    bodies = ["base_link", *[j.replace("_joint", "_link") for j in JOINTS[:8]]]
    if (dt != .005 or decimation != 4 or not motion["lw_motion"] or not motion["initialize_reset_targets"]
            or motion["anchor_body_name"] != "base_link" or list(motion["joint_names"]) != JOINTS
            or list(motion["body_names"]) != bodies or motion["asset_name"] != "robot"):
        raise ValueError("unexpected motion timing or tracking order")
    path = Path(motion["motion_file"]).resolve(strict=True)
    manifest = path.with_name("conversion_manifest.json")
    ref = LWMotion(path, bodies)
    if ref.time_step_total != 170:
        raise ValueError("unexpected reference length")
    tensor = dict(task=task, history_contract="flat_term_major_history", normalization_contract="none",
                  reset_contract="environment_history_reset", actor_input_order=["policy_history"],
                  policy_key="actor", controller="actor", action_mode="mean", requires_privileged_observations=False,
                  frame_width=59, history_length=10, history_order="term", newest_first=False,
                  observation_terms=fields, masked_position_joints=JOINTS[-2:], action_channels=channels,
                  clip_actions=None, control_dt_s=dt*decimation, physics_dt_s=dt, decimation=decimation,
                  input_width=start, output_width=len(channels), dtype="float32", body_names=bodies,
                  motion_file=dict(path=str(path), sha256=ref.sha256), frame_count=ref.time_step_total, fps=int(ref.fps),
                  conversion_manifest=dict(path=str(manifest), sha256=hashlib.sha256(manifest.read_bytes()).hexdigest()))
    return json.loads(json.dumps(tensor, allow_nan=False))


def export_scenario(contract, window):
    return dict(seed=window["seed"], num_envs=window["num_envs"], duration_steps=window["parity_steps"],
                command_schedule=[], scenario_overrides={"evaluation.motion_mode": "nominal_start",
                "evaluation.motion_action_mode": "mean", "evaluation.motion_sha256": contract["motion_file"]["sha256"]})
