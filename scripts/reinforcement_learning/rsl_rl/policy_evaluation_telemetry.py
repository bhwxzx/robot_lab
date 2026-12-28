#!/usr/bin/env python3
"""Track policy-evaluation signal availability without hiding capture errors."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from typing import Any


CAPTURE_ERRORS = (AttributeError, KeyError, IndexError, TypeError, ValueError, RuntimeError)
AMP_ROA_RUNNER = "OnPolicyRunnerAmpROA"
DEPLOYMENT_SIGNALS = ("native_action", "action_error", "max_abs_action_error_all_envs")
COMPLETE_RUNNERS = {AMP_ROA_RUNNER, "RoaRunner", "robot_lab.rl.runners.roa_runner:RoaRunner",
                    "robot_lab.rl.runners.roa_runner.RoaRunner"}

BASE_REQUIRED_SIGNALS = frozenset(
    {
        "command",
        "reward",
        "done",
        "timeout",
        "action",
    }
)
AMP_ROA_REQUIRED_SIGNALS = frozenset(
    {
        *BASE_REQUIRED_SIGNALS,
        "joint_names",
        "root_linear_velocity_b",
        "root_angular_velocity_b",
        "projected_gravity_b",
        "joint_position",
        "joint_velocity",
        "applied_torque",
        "joint_effort_limits",
        "joint_velocity_limits",
    }
)
TELEMETRY_SIGNALS = (
    "command",
    "reward",
    "done",
    "timeout",
    "root_position_w",
    "root_quaternion_w",
    "root_linear_velocity_b",
    "root_angular_velocity_b",
    "projected_gravity_b",
    "joint_names",
    "joint_position",
    "joint_velocity",
    "applied_torque",
    "joint_effort_limits",
    "joint_velocity_limits",
    "action",
)

# All diagnostic values describe the SAME observation before env.step(action).
ROA_DIAGNOSTIC_SIGNALS = (
    "roa_true_velocity_b", "roa_teacher_velocity_b", "roa_student_velocity_b",
    "roa_teacher_latent", "roa_student_latent",
    "roa_teacher_action", "roa_student_action",
)
ROA_ABLATION_MODES = ("student_true_velocity", "student_teacher_latent")
ROA_CONTROL_MODES = ("teacher", "student", *ROA_ABLATION_MODES)
ROA_ABLATION_SIGNALS = tuple(f"roa_{mode}_action" for mode in ROA_ABLATION_MODES)
DWAQ_CONTROL_MODES = ("estimated_velocity", "true_velocity")
DWAQ_DIAGNOSTIC_SIGNALS = (
    "dwaq_true_velocity_b", "dwaq_label_velocity_b", "dwaq_estimated_velocity_b",
    "dwaq_latent", "dwaq_estimated_velocity_action", "dwaq_true_velocity_action",
)

ROA_SENSOR_DELAY_OPTION = "evaluation.roa_sensor_delay_steps"
ROA_FOOT_OPTION = "evaluation.roa_foot_ground"
ROA_FOOT_NAMES = ("left_foot_link", "right_foot_link")


def foot_ground_measurement(clearance, link_position, link_twist, points, loads):
    """World-frame rigid-body velocity at the measured points on a static horizontal plane."""
    import numpy as np

    loads = np.asarray(loads, dtype=float)
    total = float(loads.sum())
    if not np.isfinite(loads).all() or np.any(loads < 0) or not math.isfinite(clearance):
        raise ValueError("invalid foot ground measurement")
    speed = None
    if total > 0:
        velocity = link_twist[:3] + np.cross(link_twist[3:], points - link_position)
        speed = float(loads @ np.linalg.norm(velocity[:, :2], axis=1) / total)
        if not math.isfinite(speed):
            raise ValueError("nonfinite loaded point speed")
    return {"normal_force_n": total, "sole_clearance_m": clearance, "contact_slip_speed_m_s": speed}
ROA_SENSOR_DELAY_SIGNALS = (
    "roa_sensor_source_step", "roa_sensor_age_s",
    "roa_fresh_policy_frame", "roa_delayed_policy_frame",
)
ROA_SENSOR_COLUMNS = (*range(6), *range(9, 29))
ROA_CURRENT_COLUMNS = (*range(6, 9), *range(29, 39))


class RoaSensorDelay:
    """One policy-tick sensor delay, after corruption/scaling, before history.

    This evaluation-only adapter leaves commands, previous raw actions, critic
    labels and privileged inputs unchanged. Each call consumes one pre-action
    frame. Startup and each reset fill with the first available new frame.
    Zero delay is an exact bypass, including the environment's full history.
    """

    def __init__(self, delay_steps, step_dt):
        if type(delay_steps) is not int or delay_steps not in (0, 1):
            raise ValueError("ROA sensor delay supports only zero or one policy step")
        if not math.isclose(step_dt, 0.02, rel_tol=0, abs_tol=1e-9):
            raise ValueError("ROA sensor delay requires the 20 ms control contract")
        self.delay_steps = delay_steps
        self.step_dt = step_dt
        self.last_step = -1
        self.frames = self.sources = self.history = self.initialized = None

    def reset(self, dones):
        import torch
        if self.initialized is not None:
            mask = torch.as_tensor(dones, device=self.initialized.device, dtype=torch.bool)
            if mask.shape != self.initialized.shape:
                raise ValueError("ROA sensor delay reset mask shape mismatch")
            self.initialized[mask] = False

    def advance(self, observations, step):
        import torch
        if type(step) is not int or step != self.last_step + 1:
            raise ValueError("ROA sensor delay must advance exactly once per policy step")
        original = observations["policy"]
        shape = original.shape
        if original.ndim == 2 and original.shape[1] in (390, 410):
            original = original.reshape(len(original), 10, -1)
        if original.ndim != 3 or original.shape[1] != 10 or original.shape[2] not in (39, 41):
            raise ValueError("ROA sensor delay requires 10 time-major frames of width 39 or 41")
        if not torch.isfinite(original).all():
            raise ValueError("nonfinite ROA sensor delay input")
        fresh = original[:, -1].detach().clone()
        if self.frames is None:
            self.frames = fresh[:, None].repeat(1, self.delay_steps + 1, 1)
            self.sources = torch.full(self.frames.shape[:2], step, device=fresh.device, dtype=torch.long)
            self.history = original.detach().clone()
            self.initialized = torch.zeros(fresh.shape[0], device=fresh.device, dtype=torch.bool)
        if fresh.shape != self.frames[:, 0].shape:
            raise ValueError("ROA sensor delay batch shape changed")
        self.frames = torch.cat((self.frames[:, 1:], fresh[:, None]), dim=1)
        self.sources = torch.cat((self.sources[:, 1:], torch.full_like(self.sources[:, :1], step)), dim=1)
        first = ~self.initialized
        self.frames[first] = fresh[first, None]
        self.sources[first] = step
        delayed = fresh.clone()
        delayed[:, ROA_SENSOR_COLUMNS] = self.frames[:, 0, ROA_SENSOR_COLUMNS]
        self.history = torch.cat((self.history[:, 1:], delayed[:, None]), dim=1)
        self.history[first] = delayed[first, None]
        self.initialized[:] = True
        self.last_step = step
        result = observations
        if self.delay_steps:
            result = observations.clone()
            result["policy"] = self.history.reshape(shape).clone()
        snapshot = {
            "roa_sensor_source_step": self.sources[:, :1].clone(),
            "roa_sensor_age_s": (step - self.sources[:, :1]).to(torch.float64) * self.step_dt,
            "roa_fresh_policy_frame": fresh,
            "roa_delayed_policy_frame": delayed,
        }
        return result, snapshot


MOTION_MODES = ("nominal_start", "randomized_start", "randomized_phase")


def check_motion_scenario(scenario):
    """Only explicitly supported native tracking interventions may change the saved task."""
    import re

    options = scenario["scenario_overrides"]
    allowed = {"evaluation.motion_mode", "evaluation.motion_action_mode", "evaluation.motion_sha256",
               "evaluation.motion_physics_window"}
    if (scenario["num_envs"] != 1 or scenario["command_schedule"] or set(options) - allowed
            or options.get("evaluation.motion_mode") not in MOTION_MODES
            or options.get("evaluation.motion_action_mode", "mean") not in ("mean", "sample")
            or not re.fullmatch("[0-9a-f]{64}", str(options.get("evaluation.motion_sha256", "")))):
        raise ValueError("expected one LW motion environment, bound reference and supported motion options only")
    if "evaluation.motion_physics_window" in options:
        window = options["evaluation.motion_physics_window"]
        if (not isinstance(window, list) or len(window) != 2 or any(type(i) is not int for i in window)
                or not 0 <= window[0] <= window[1] < 170):
            raise ValueError("invalid inclusive motion physics window")


class LandingPullPulse:
    """One pulse after a recorded airborne interval and bilateral wheel contact.

    Contact is observed after physics; the pulse starts on the NEXT substep.
    Only episode zero is eligible, including for the zero-force control case.
    """

    def __init__(self, config, physics_dt):
        self.config = config
        self.dt = physics_dt
        self.air_steps = math.ceil(config["airborne_time_s"] / physics_dt - 1e-9)
        self.pulse_steps = round(config["duration_s"] / physics_dt)
        if self.pulse_steps < 1 or not math.isclose(self.pulse_steps * physics_dt, config["duration_s"], abs_tol=1e-10):
            raise ValueError("pull duration must be an integer number of physics steps")
        self.air_count = 0
        self.airborne_seen = False
        self.start_step = None

    def observe(self, physics_step, episode_id, contact_z):
        if episode_id != 0 or self.start_step is not None:
            return
        threshold = self.config["contact_threshold_n"]
        self.air_count = self.air_count + 1 if all(f < threshold for f in contact_z) else 0
        self.airborne_seen |= self.air_count >= self.air_steps
        if self.airborne_seen and all(f >= threshold for f in contact_z[2:]):
            self.start_step = physics_step + 1

    def active(self, physics_step, episode_id):
        return (episode_id == 0 and self.start_step is not None
                and self.start_step <= physics_step < self.start_step + self.pulse_steps)


def summarize_landing_pull(records, config, physics_dt):
    """Describe first-episode motion; omit unavailable post-withdrawal horizons."""
    import numpy as np

    first = [r for r in records if r["episode_id"] == 0]
    scheduler = LandingPullPulse(config, physics_dt)
    for r in first:
        scheduler.observe(r["physics_step"], 0, np.asarray(r["contact_forces_w"]).reshape(4, 3)[:, 2])
    if scheduler.start_step is None:
        return {"status": "not_triggered", "airborne_seen": scheduler.airborne_seen}
    start = scheduler.start_step
    end = start + scheduler.pulse_steps
    anchor = next(r for r in first if r["physics_step"] == start - 1)
    heading = np.asarray(anchor["pull_forward_w"])
    origin = np.asarray(anchor["root_position_w"])
    eligible = [r for r in first if r["physics_step"] >= start]
    forward_speed = lambda r: float(np.dot(r["root_linear_velocity_w"], heading))
    displacement = lambda r: float(np.dot(np.asarray(r["root_position_w"]) - origin, heading))
    active = [r for r in eligible if r["pull_active"]]
    withdrawn = [r for r in eligible if r["physics_step"] >= end]
    summary = {"status": "triggered", "airborne_seen": True,
               "landing_observation_s": start * physics_dt,
               "pulse_start_s": start * physics_dt, "withdrawal_s": end * physics_dt,
               "applied_substeps": len(active), "expected_substeps": scheduler.pulse_steps,
               "complete_pulse": len(active) == scheduler.pulse_steps,
               "force_impulse_w_ns": (np.sum([r["pull_force_w"] for r in active], axis=0) * physics_dt).tolist(),
               "speed_before_m_s": forward_speed(anchor),
               "peak_forward_speed_m_s": max(map(forward_speed, eligible), default=forward_speed(anchor)),
               "final_forward_speed_m_s": forward_speed(first[-1]),
               "final_forward_displacement_m": displacement(first[-1]),
               "post_withdrawal_observation_s": max(0., first[-1]["sim_time_seconds"] - end * physics_dt),
               "horizons": {}}
    for horizon in (.2, .5, 1.):
        wanted = end * physics_dt + horizon
        hit = next((r for r in withdrawn if r["sim_time_seconds"] >= wanted - 1e-9), None)
        if hit is not None:
            summary["horizons"][str(horizon)] = {"time_s": hit["sim_time_seconds"],
                "forward_speed_m_s": forward_speed(hit), "forward_displacement_m": displacement(hit)}
    return summary

MOTION_VECTOR_WIDTHS = {
    "root_position_w": 3, "root_quaternion_w": 4,
    "root_linear_velocity_b": 3, "root_angular_velocity_b": 3,
    "projected_gravity_b": 3, "anchor_position_error": 3,
    "anchor_orientation_error": 1,
}
MOTION_JOINT_SIGNALS = (
    "joint_position", "joint_velocity", "reference_joint_position",
    "reference_joint_velocity", "joint_position_error", "joint_velocity_error",
    "applied_torque", "computed_torque",
)
MOTION_BODY_SIGNALS = {
    "body_position_w": 3, "body_quaternion_w": 4,
    "reference_body_position_w": 3, "reference_body_quaternion_w": 4,
    "body_position_error": 1, "body_orientation_error": 1,
}
MOTION_REQUIRED_SIGNALS = frozenset({
    *BASE_REQUIRED_SIGNALS, *MOTION_VECTOR_WIDTHS, *MOTION_JOINT_SIGNALS,
    *MOTION_BODY_SIGNALS, "frame_index", "episode_start_frame", "episode_id",
    "contact_forces_w", "termination_terms",
})

MOTION_PHYSICS_VECTOR_WIDTHS = {
    "contact_forces_w": 12, "wheel_center_position_w": 6,
    "wheel_center_velocity_w": 6, "wheel_center_velocity_before_w": 6,
}
NATIVE_MOTION_WIDTHS = {
    "actor_input": 590, "mean_action": 10, "policy_action": 10, "action_std": 10,
    "joint_position_target": 10, "joint_velocity_target": 10, "delay_steps": 10,
    "default_joint_position": 10, "default_joint_velocity": 10,
}
NATIVE_MOTION_SIGNALS = MOTION_REQUIRED_SIGNALS | frozenset(NATIVE_MOTION_WIDTHS)
MOTION_PHYSICS_JOINT_SIGNALS = (
    "joint_velocity", "joint_acceleration", "computed_torque", "applied_torque",
)


def motion_signals(deployed, video):
    required = NATIVE_MOTION_SIGNALS
    if deployed:
        required = required.union(DEPLOYMENT_SIGNALS)
    if video:
        required = required.union({"video_frame"})
    return required


def validate_native_motion(result, telemetry, scenario, motion, manifest, checkpoint):
    """Rebuild all mean actions from the recorded, potentially noisy policy inputs."""
    import hashlib
    from pathlib import Path

    import numpy as np
    import torch
    from evaluation.policy import motion_distribution, replay_actor
    from robot_lab.assets.LW import LW_BODY_NAMES, LW_JOINT_NAMES
    from robot_lab.tasks.manager_based.beyondmimic.mdp.motion_data import LWMotion
    from robot_lab.tasks.manager_based.beyondmimic.mdp.symmetry import POLICY_TERMS

    check_motion_scenario(scenario)
    rows = telemetry["samples"]
    metadata = telemetry["motion_diagnostics"]
    sampling = metadata["action_sampling"]
    opts = scenario["scenario_overrides"]
    mode = opts.get("evaluation.motion_action_mode", "mean")
    resource = result["inputs"]["resource_mode"]
    if (metadata["frame_count"] != 170 or metadata["fps"] != 50 or not rows or telemetry["stride"] != 1
            or telemetry["environment_index"] != 0 or telemetry["quaternion_order"] != "xyzw"
            or resource["num_envs"] != 1 or resource["telemetry_env_index"] != 0
            or result["algorithm"] != "PPO" or result["physics"] not in ("ovphysx", "newton_mjwarp")
            or result["control_steps"] != len(rows) or result["physics_steps"] != 4 * len(rows)
            or result["physics_dt_s"] != 0.005 or tuple(telemetry["joint_names"]) != LW_JOINT_NAMES
            or tuple(metadata["body_names"]) != LW_BODY_NAMES[:9]
            or metadata["joint_position_scale"] != 0.25 or metadata["wheel_velocity_scale"] != 1.0
            or telemetry["joint_effort_limits"] != [120.] * 6 + [27., 27., 40., 40.]):
        raise ValueError("native motion dimensions, order, timing or limits differ")
    if Path(manifest["path"]) != Path(motion["path"]).with_name("conversion_manifest.json"):
        raise ValueError("unexpected motion manifest")
    history = metadata["observation_history"]
    keys = [name for name, _ in POLICY_TERMS]
    if (history["term_order"]["policy"] != keys or history["history_lengths"]["policy"] != dict.fromkeys(keys, 10)
            or history["input_shapes"] != {"policy": [1, 590], "critic": [1, 146]}
            or history["flatten_order"] != "per-term history, oldest to newest"):
        raise ValueError("incorrect observation layout")
    deployed = result["artifact"] in ("jit", "onnx")
    video = resource["video_requested"]
    required = sorted(motion_signals(deployed, video))
    if video:
        if any(type(r.get("video_frame")) is not int or r["video_frame"] != i for i, r in enumerate(rows)):
            raise ValueError("video frame does not match pre-reset transition")
    elif any("video_frame" in r for r in rows):
        raise ValueError("unrequested motion video frames")
    if (telemetry["required_signals"] != required or telemetry["missing_required_signals"] != []
            or result["missing_required_signals"] != []
            or any(value["telemetry_required_for_complete_assessment"] is not True for value in (result, telemetry))
            or result["telemetry"] != {key: telemetry[key] for key in (
                "telemetry_status", "telemetry_required_for_complete_assessment", "required_signals",
                "missing_required_signals", "signal_status")}):
        raise ValueError("inconsistent Native motion signal report")
    for name in required:
        item = telemetry["signal_status"][name]
        if (not item["complete"] or not item["available"] or not item["required"]
                or item["error_count"] or item["error"] is not None
                or item["sample_count"] != len(rows) or item["expected_sample_count"] != len(rows)):
            raise ValueError(f"incomplete tracking signal {name}")
    if result["metric_availability"] != metric_availability_report(
            telemetry["signal_status"], dict.fromkeys(result["metrics"], required)):
        raise ValueError("inconsistent Native motion metric availability")

    def array(key, width):
        values = np.asarray([row[key] for row in rows])
        if values.dtype.kind not in "fiu" or values.shape != (len(rows), width) or not np.isfinite(values).all():
            raise ValueError(f"invalid motion signal {key}")
        return values

    def close(actual, expected, label, atol=2e-6):
        if not np.allclose(actual, expected, atol=atol, rtol=0):
            raise ValueError(f"inconsistent {label}")

    for name, width in NATIVE_MOTION_WIDTHS.items():
        array(name, width)
    reference = LWMotion(motion["path"], metadata["body_names"])
    if reference.sha256 != motion["sha256"] or hashlib.sha256(Path(manifest["path"]).read_bytes()).hexdigest() != manifest["sha256"]:
        raise ValueError("motion or conversion manifest drift")
    frames = [s["frame_index"] for s in rows]
    if any(type(f) is not int or not 0 <= f < 170 for f in frames):
        raise ValueError("invalid tracking reference frame")
    origin = np.asarray(metadata["environment_origin"])
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("invalid world origin")
    close(array("reference_body_position_w", 27).reshape(-1, 9, 3), reference.body_pos_w.numpy()[frames] + origin, "body positions")
    close(array("reference_body_quaternion_w", 36), reference.body_quat_w.numpy()[frames].reshape(-1, 36), "body rotations")
    for name in ("root_quaternion_w", "body_quaternion_w"):
        q = array(name, 4 if name.startswith("root") else 36).reshape(-1, 4)
        close(np.linalg.norm(q, axis=-1), 1, name, 1e-4)
    commands = []
    for name, values in (("position", reference.joint_pos), ("velocity", reference.joint_vel)):
        expected = values.numpy()[frames]
        commands.append(expected)
        close(array("reference_joint_" + name, 10), expected, name)
        close(array("joint_" + name + "_error", 10), expected - array("joint_" + name, 10), name + " errors", 2e-5)
    command = np.concatenate(commands, axis=1)
    close(array("command", 20), command, "motion command")
    policy = array("actor_input", 590)
    first = np.asarray([True] + [row["done"] for row in rows[:-1]], dtype=bool)
    offset = 0
    for key, width in POLICY_TERMS:
        slots = policy[:, offset:offset + width * 10].reshape(-1, 10, width)
        offset += width * 10
        close(slots[first], slots[first, -1:], "reset history", 0)
        close(slots[1:][~first[1:], :-1], slots[:-1][~first[1:], 1:], "rolling history", 0)
        if key == "command":
            close(slots[:, -1], np.clip(command, -100, 100), "policy command")
        if key == "joint_pos":
            close(slots[:, :, -2:], 0, "masked wheel angles", 0)
        if key == "actions":
            close(slots[first], 0, "reset actions", 0)
            close(slots[1:][~first[1:], -1], np.clip(array("action", 10)[:-1][~first[1:]], -100, 100), "last action")
    checks = history["reset_checks"]
    expected_checks = [-1] + [i for i, row in enumerate(rows) if row["done"]]
    if [c["after_control_step"] for c in checks] != expected_checks:
        raise ValueError("missing reset history verification")
    for entry in checks:
        index = entry["after_control_step"] + 1
        if (index < len(rows) and entry["reference_frame"] != frames[index]) or not 0 <= entry["reference_frame"] < 170:
            raise ValueError("reset frame mismatch")
    actor = replay_actor(Path(checkpoint["path"]).read_bytes(), checkpoint["sha256"], std_type=sampling["noise_std_type"])
    expected_sampling = dict(mode=mode, distribution="Normal", std_source="checkpoint",
                             checkpoint_sha256=checkpoint["sha256"], **motion_distribution(actor))
    if sampling != expected_sampling:
        raise ValueError("checkpoint sampling parameters differ")
    close(array("action_std", 10), sampling["action_std"], "effective sampling std")
    with torch.inference_mode():
        predicted = actor({"policy": torch.tensor(policy, dtype=torch.float32)}).numpy()
    mean = array("mean_action", 10)
    close(mean, predicted, "checkpoint mean replay", 1e-5 if deployed else 1e-4)
    selected = array("policy_action", 10)
    if deployed:
        from evaluation.artifacts import Artifact
        from onnx_export_contract import get_onnx_export_contract

        binding = result["deployment"]
        artifact = result["inputs"]["artifact"]
        limit = binding["limit"]
        if (mode != "mean" or binding != telemetry["deployment"] or binding["device"] != "cpu"
                or binding["kind"] != artifact["kind"] or binding["kind"] != result["artifact"]
                or binding["artifact_sha256"] != artifact["sha256"] or binding["reference_device"] != resource["device"]
                or type(binding["sample_count"]) is not int or binding["sample_count"] != len(rows)
                or type(limit) not in (float, int) or not 0 <= limit <= 1e-5):
            raise ValueError("motion artifact binding, action mode or coverage mismatch")
        close(array("native_action", 10), mean, "native reference action", 0)
        errors = selected.astype(np.float32) - mean.astype(np.float32)
        close(array("action_error", 10), errors, "deployment action error", 0)
        peaks = np.abs(errors).max(axis=1)
        if (any(type(r["max_abs_action_error_all_envs"]) not in (float, int)
                or r["max_abs_action_error_all_envs"] != float(v) for r, v in zip(rows, peaks, strict=True))
                or type(result["metrics"]["max_abs_action_error"]) not in (float, int)
                or result["metrics"]["max_abs_action_error"] != float(peaks.max()) or float(peaks.max()) > limit):
            raise ValueError("invalid motion deployment peak error")
        module = Artifact(artifact["kind"], Path(artifact["path"]).read_bytes(), artifact["sha256"],
                          dict(input_width=590, output_width=10), get_onnx_export_contract("static_batch_1_opset18"))
        replay = module(torch.tensor(policy, dtype=torch.float32))
        close(selected, replay.numpy(), "artifact action replay", 1e-5)
    else:
        if ("deployment" in result or "deployment" in telemetry or "max_abs_action_error" in result["metrics"]
                or any(set(DEPLOYMENT_SIGNALS).intersection(r) for r in rows)):
            raise ValueError("unexpected motion deployment evidence")
        if mode == "mean":
            close(selected, mean, "deterministic action", 0)
    clip = metadata["action_clip"]
    applied = selected if clip is None else np.clip(selected, -clip, clip)
    close(array("action", 10), applied, "applied action")
    for name, indices, scale in (("position", slice(0, 8), 0.25), ("velocity", slice(8, 10), 1.0)):
        target = applied[:, indices] * scale + array("default_joint_" + name, 10)[:, indices]
        close(array("joint_" + name + "_target", 10)[:, indices], np.clip(target, -100, 100), name + " targets", 1e-5)
    delays = array("delay_steps", 10)
    if delays.dtype.kind not in "iu" or np.any(delays < 0) or np.any(delays > 3):
        raise ValueError("invalid actuator delays")
    if metadata["mode"] == "nominal_start" and delays.any():
        raise ValueError("unexpected nominal delay")
    if np.any((delays[1:] != delays[:-1]) & ~first[1:, None]):
        raise ValueError("actuator delays changed without reset")


def summarize_motion_physics(samples, effort_limits, physics_dt):
    """Descriptive statistics for the recorded window, not hardware acceptance limits."""
    import numpy as np

    if not samples:
        return {"sample_count": 0}
    arr = lambda key: np.asarray([s[key] for s in samples], dtype=float)
    force = arr("contact_forces_w").reshape(-1, 4, 3)
    torque = np.abs(arr("applied_torque"))
    computed = np.abs(arr("computed_torque"))
    limits = np.asarray(effort_limits, dtype=float)
    return {
        "sample_count": len(samples),
        "physics_dt_seconds": physics_dt,
        "max_single_wheel_normal_force_n": float(np.linalg.norm(force[:, 2:], axis=2).max()),
        "max_summed_wheel_normal_force_z_n": float(force[:, 2:, 2].sum(axis=1).max()),
        "max_single_foot_normal_force_n": float(np.linalg.norm(force[:, :2], axis=2).max()),
        "max_wheel_downward_speed_before_m_s": float(np.maximum(0, -arr("wheel_center_velocity_before_w").reshape(-1, 2, 3)[:, :, 2]).max()),
        "max_abs_applied_torque_nm": float(torque.max()),
        "max_abs_computed_torque_nm": float(computed.max()),
        "max_applied_effort_utilization": float((torque / limits).max()),
        "computed_over_limit_joint_samples": int((computed > limits + 1e-5).sum()),
        "applied_over_limit_joint_samples": int((torque > limits + 1e-5).sum()),
        "computed_over_limit_counts_by_joint": (computed > limits + 1e-5).sum(axis=0).tolist(),
        "max_abs_applied_torque_by_joint_nm": torque.max(axis=0).tolist(),
    }


def summarize_motion_samples(samples, joint_names, effort_limits):
    """Descriptive control-step metrics; never count censored episodes as successes.

    Errors and forces are captured after physics and before automatic reset.
    Joint position tracking excludes wheels, whose unwrapped angles are not targets.
    Torque maxima refer to the sampled final physics substep of each control step.
    """
    import numpy as np

    if not samples:
        raise ValueError("motion samples must not be empty")
    position_ids = [i for i, name in enumerate(joint_names) if "wheel" not in name]
    wheel_ids = [i for i, name in enumerate(joint_names) if "wheel" in name]
    if not position_ids or not wheel_ids:
        raise ValueError("motion diagnostics require both position and wheel joints")
    arr = lambda key: np.asarray([sample[key] for sample in samples], dtype=float)
    rms = lambda a: float(np.sqrt(np.mean(np.square(a))))
    ended = [s for s in samples if s["done"]]
    success = lambda s: s["termination_terms"].get("motion_finished", False) and not any(
        value for name, value in s["termination_terms"].items()
        if name not in ("motion_finished", "time_out")
    ) and not s["termination_terms"].get("time_out", False)
    full = [s for s in ended if s["episode_start_frame"] == 0]
    torque = arr("applied_torque")
    limits = np.asarray(effort_limits, dtype=float)
    if limits.shape != (len(joint_names),) or not np.all(np.isfinite(limits) & (limits > 0)):
        raise ValueError("invalid motion effort limits")
    deltas = [np.asarray(b["action"]) - np.asarray(a["action"])
              for a, b in zip(samples, samples[1:]) if not a["done"]]
    metrics = {
        "mean_reward": float(arr("reward").mean()),
        "anchor_position_rmse_m": rms(np.linalg.norm(arr("anchor_position_error"), axis=1)),
        "anchor_orientation_rmse_rad": rms(arr("anchor_orientation_error")),
        "body_position_rmse_m": rms(arr("body_position_error")),
        "body_orientation_rmse_rad": rms(arr("body_orientation_error")),
        "position_joint_rmse_rad": rms(arr("joint_position_error")[:, position_ids]),
        "wheel_velocity_rmse_rad_s": rms(arr("joint_velocity_error")[:, wheel_ids]),
        "max_abs_applied_torque": float(np.abs(torque).max()),
        "max_joint_effort_utilization": float((np.abs(torque) / limits).max()),
        "torque_saturation_sample_fraction": float((np.abs(torque) >= limits * (1 - 1e-6)).mean()),
        "max_abs_action": float(np.abs(arr("action")).max()),
        "completed_episodes": len(ended),
        "successful_motion_episodes": sum(success(s) for s in ended),
        "failed_episodes": sum(not success(s) for s in ended),
        "censored_episodes": int(not samples[-1]["done"]),
        "frame_zero_completed_episodes": len(full),
        "frame_zero_successful_episodes": sum(success(s) for s in full),
    }
    if ended:
        metrics["motion_success_fraction"] = sum(success(s) for s in ended) / len(ended)
    if full:
        metrics["frame_zero_success_fraction"] = sum(success(s) for s in full) / len(full)
    if deltas:
        metrics["action_rate_rms"] = rms(deltas)
    for name in samples[0]["termination_terms"]:
        metrics[f"termination_count_{name}"] = sum(s["termination_terms"][name] for s in samples)
    return metrics


def capture_dwaq_diagnostics(policy, observations, actual_velocity, velocity_scale):
    """Replace only deterministic DWAQ velocity before actor normalization.

    No VAE sampling, history advance or model update occurs. Both candidate
    actions use the same latent/current observation and pre-action state.
    """
    import torch

    with torch.inference_mode():
        scale = torch.as_tensor(velocity_scale, device=actual_velocity.device,
                                dtype=actual_velocity.dtype)
        if scale.numel() not in (1, 3) or not torch.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("DWAQ velocity scale must contain one or three positive finite values")
        scale = scale.reshape(-1)
        if policy.velocity_dim != 3:
            raise ValueError("DWAQ diagnostics require three linear velocity components")
        history = policy.get_obs_from_group(observations, "policy")
        flat, current = policy._process_history(history)
        features = policy.encoder_backbone(flat)
        velocity = policy.encode_mean_vel(features)
        latent = policy.encode_mean_latent(features)
        critic = policy.get_obs_from_group(observations, "critic")
        label = critic[:, policy.obs_dim:policy.obs_dim + 3]
        values = {
            "dwaq_true_velocity_b": actual_velocity,
            "dwaq_label_velocity_b": label / scale,
            "dwaq_estimated_velocity_b": velocity / scale,
            "dwaq_latent": latent,
        }
        for mode, actor_velocity in (("estimated_velocity", velocity),
                                     ("true_velocity", actual_velocity * scale)):
            actor_input = torch.cat((actor_velocity, latent, current), dim=-1)
            action = policy.actor(policy.actor_obs_normalizer(actor_input))
            # Reject nonfinite values rather than masking them with nan_to_num.
            values[f"dwaq_{mode}_action"] = action
        for name, value in values.items():
            if value.ndim != 2 or value.shape[0] != actual_velocity.shape[0] or not torch.isfinite(value).all():
                raise ValueError(f"invalid DWAQ diagnostic tensor: {name}")
        if not torch.allclose(label / scale, actual_velocity, rtol=1e-5, atol=1e-6):
            raise ValueError("DWAQ velocity label differs from pre-action physical velocity")
        return {name: value.detach().clone() for name, value in values.items()}


def roa_diagnostic_signals(mode, use_velocity_estimation=True):
    if mode not in ROA_CONTROL_MODES:
        raise ValueError("unknown ROA controller")
    if type(use_velocity_estimation) is not bool:
        raise ValueError("ROA velocity estimation flag must be boolean")
    if not use_velocity_estimation:
        if mode in ROA_ABLATION_MODES:
            raise ValueError("ROA velocity-input ablations require explicit velocity estimation")
        return tuple(name for name in ROA_DIAGNOSTIC_SIGNALS
                     if name not in ("roa_teacher_velocity_b", "roa_student_velocity_b"))
    return ROA_DIAGNOSTIC_SIGNALS + (ROA_ABLATION_SIGNALS if mode in ROA_ABLATION_MODES else ())


def capture_roa_diagnostics(policy, observations, actual_velocity, velocity_scale, *, include_ablations=False):
    """Snapshot both deterministic branches without advancing observations/history.

    The critic label and student prediction use observation-scaled units. Undo
    that scale explicitly; never compare them to post-step physical velocity.
    """
    import torch

    with torch.inference_mode():
        scale = torch.as_tensor(velocity_scale, device=actual_velocity.device,
                                dtype=actual_velocity.dtype)
        if scale.numel() not in (1, 3) or not torch.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("ROA velocity scale must contain one or three positive finite values")
        scale = scale.reshape(-1)
        velocity_enabled = getattr(policy, "use_velocity_estimation", True)
        if include_ablations and not velocity_enabled:
            raise ValueError("ROA velocity-input ablations require explicit velocity estimation")
        if velocity_enabled:
            student_latent, student_velocity = policy.infer_hist_latent(observations, return_vel=True)
        else:
            student_latent = policy.infer_hist_latent(observations)
        values = {
            "roa_true_velocity_b": actual_velocity,
            "roa_teacher_latent": policy.infer_priv_latent(observations),
            "roa_student_latent": student_latent,
            "roa_teacher_action": policy.act_inference(observations, hist_encoding=False),
            "roa_student_action": policy.act_inference(observations, hist_encoding=True),
        }
        if velocity_enabled:
            values["roa_teacher_velocity_b"] = policy.get_true_vel(observations) / scale
            values["roa_student_velocity_b"] = student_velocity / scale
        if include_ablations:
            current, _ = policy._process_policy_obs(observations)
            current = policy.actor_obs_normalizer(current)
            # Actor inputs remain in their training units. Only the diagnostic
            # velocity fields above are converted to physical m/s.
            values["roa_student_true_velocity_action"] = policy.actor(torch.cat(
                [current, policy.get_true_vel(observations), student_latent], dim=-1
            ))
            values["roa_student_teacher_latent_action"] = policy.actor(torch.cat(
                [current, student_velocity, values["roa_teacher_latent"]], dim=-1
            ))
        for name, value in values.items():
            if value.ndim != 2 or value.shape[0] != actual_velocity.shape[0] or not torch.isfinite(value).all():
                raise ValueError(f"invalid ROA diagnostic tensor: {name}")
        return {name: value.detach().clone() for name, value in values.items()}


def required_signals_for_runner(runner: str) -> frozenset[str]:
    if runner in COMPLETE_RUNNERS:
        return AMP_ROA_REQUIRED_SIGNALS
    return BASE_REQUIRED_SIGNALS


def runner_requires_complete_telemetry(runner: str) -> bool:
    return runner in COMPLETE_RUNNERS


def _bounded_error(exc: BaseException) -> str:
    message = " ".join(str(exc).split())
    rendered = f"{type(exc).__name__}: {message}" if message else type(exc).__name__
    return rendered[:500]


def _finite_matrix(
    values: Iterable[Iterable[float]],
    *,
    label: str,
    columns: int,
) -> list[list[float]]:
    rows: list[list[float]] = []
    for raw_row in values:
        row = [float(value) for value in raw_row]
        if len(row) != columns:
            raise ValueError(f"{label} row width does not match joint_names")
        if not all(math.isfinite(value) for value in row):
            raise ValueError(f"{label} contains non-finite values")
        rows.append(row)
    if not rows:
        raise ValueError(f"{label} must contain at least one environment row")
    return rows


class JointLimitTracker:
    """Aggregate per-joint runtime limit utilization across environments and steps."""

    def __init__(
        self,
        joint_names: Iterable[str],
        joint_effort_limits: Iterable[Iterable[float]],
        joint_velocity_limits: Iterable[Iterable[float]],
    ) -> None:
        self.joint_names = [str(name) for name in joint_names]
        if not self.joint_names or any(not name for name in self.joint_names):
            raise ValueError("joint_names must contain non-empty strings")
        if len(set(self.joint_names)) != len(self.joint_names):
            raise ValueError("joint_names must be unique")
        columns = len(self.joint_names)
        self.effort_limits = _finite_matrix(
            joint_effort_limits,
            label="joint_effort_limits",
            columns=columns,
        )
        self.velocity_limits = _finite_matrix(
            joint_velocity_limits,
            label="joint_velocity_limits",
            columns=columns,
        )
        if len(self.effort_limits) != len(self.velocity_limits):
            raise ValueError("joint limit environment counts do not match")
        if any(value <= 0.0 for row in self.effort_limits for value in row):
            raise ValueError("joint_effort_limits must be positive")
        if any(value <= 0.0 for row in self.velocity_limits for value in row):
            raise ValueError("joint_velocity_limits must be positive")

        self._environment_count = len(self.effort_limits)
        self._sample_count = 0
        self._joint_sample_counts = [0] * columns
        self._max_abs_effort = [0.0] * columns
        self._max_abs_velocity = [0.0] * columns
        self._max_effort_utilization = [0.0] * columns
        self._max_velocity_utilization = [0.0] * columns
        self._effort_peak_steps: list[int | None] = [None] * columns
        self._velocity_peak_steps: list[int | None] = [None] * columns
        self._effort_violation_counts = [0] * columns
        self._velocity_violation_counts = [0] * columns

    def observe(
        self,
        applied_torque: Iterable[Iterable[float]],
        joint_velocity: Iterable[Iterable[float]],
        *,
        step: int,
    ) -> None:
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("step must be a non-negative integer")
        columns = len(self.joint_names)
        efforts = _finite_matrix(
            applied_torque,
            label="applied_torque",
            columns=columns,
        )
        velocities = _finite_matrix(
            joint_velocity,
            label="joint_velocity",
            columns=columns,
        )
        if len(efforts) != self._environment_count:
            raise ValueError("applied_torque environment count does not match limits")
        if len(velocities) != self._environment_count:
            raise ValueError("joint_velocity environment count does not match limits")

        for env_index, (effort_row, velocity_row) in enumerate(
            zip(efforts, velocities, strict=True)
        ):
            for joint_index, (effort, velocity) in enumerate(
                zip(effort_row, velocity_row, strict=True)
            ):
                abs_effort = abs(effort)
                abs_velocity = abs(velocity)
                effort_limit = self.effort_limits[env_index][joint_index]
                velocity_limit = self.velocity_limits[env_index][joint_index]
                effort_utilization = abs_effort / effort_limit
                velocity_utilization = abs_velocity / velocity_limit
                if effort_utilization > self._max_effort_utilization[joint_index]:
                    self._max_effort_utilization[joint_index] = effort_utilization
                    self._effort_peak_steps[joint_index] = step
                if velocity_utilization > self._max_velocity_utilization[joint_index]:
                    self._max_velocity_utilization[joint_index] = velocity_utilization
                    self._velocity_peak_steps[joint_index] = step
                self._max_abs_effort[joint_index] = max(
                    self._max_abs_effort[joint_index], abs_effort
                )
                self._max_abs_velocity[joint_index] = max(
                    self._max_abs_velocity[joint_index], abs_velocity
                )
                if abs_effort > effort_limit:
                    self._effort_violation_counts[joint_index] += 1
                if abs_velocity > velocity_limit:
                    self._velocity_violation_counts[joint_index] += 1
                self._joint_sample_counts[joint_index] += 1
                self._sample_count += 1

    def report(self) -> dict[str, Any]:
        max_effort = max(self._max_effort_utilization)
        max_velocity = max(self._max_velocity_utilization)
        effort_peak_joint = self._max_effort_utilization.index(max_effort)
        velocity_peak_joint = self._max_velocity_utilization.index(max_velocity)
        effort_violations = sum(self._effort_violation_counts)
        velocity_violations = sum(self._velocity_violation_counts)
        joint_metrics: list[dict[str, Any]] = []
        for index, name in enumerate(self.joint_names):
            samples = self._joint_sample_counts[index]
            joint_metrics.append(
                {
                    "joint_name": name,
                    "effort_limit_min": min(row[index] for row in self.effort_limits),
                    "effort_limit_max": max(row[index] for row in self.effort_limits),
                    "velocity_limit_min": min(
                        row[index] for row in self.velocity_limits
                    ),
                    "velocity_limit_max": max(
                        row[index] for row in self.velocity_limits
                    ),
                    "max_abs_applied_torque": self._max_abs_effort[index],
                    "max_abs_joint_velocity": self._max_abs_velocity[index],
                    "max_effort_utilization": self._max_effort_utilization[index],
                    "max_velocity_utilization": self._max_velocity_utilization[index],
                    "effort_peak_step": self._effort_peak_steps[index],
                    "velocity_peak_step": self._velocity_peak_steps[index],
                    "effort_violation_count": self._effort_violation_counts[index],
                    "velocity_violation_count": self._velocity_violation_counts[index],
                    "effort_violation_rate": self._effort_violation_counts[index]
                    / max(samples, 1),
                    "velocity_violation_rate": self._velocity_violation_counts[index]
                    / max(samples, 1),
                    "sample_count": samples,
                }
            )
        return {
            "metrics": {
                "max_joint_effort_utilization": max_effort,
                "max_joint_velocity_utilization": max_velocity,
                "joint_effort_limit_violation_rate": effort_violations
                / max(self._sample_count, 1),
                "joint_velocity_limit_violation_rate": velocity_violations
                / max(self._sample_count, 1),
            },
            "peak_steps": {
                "max_joint_effort_utilization": self._effort_peak_steps[
                    effort_peak_joint
                ],
                "max_joint_velocity_utilization": self._velocity_peak_steps[
                    velocity_peak_joint
                ],
            },
            "peak_joints": {
                "max_joint_effort_utilization": self.joint_names[effort_peak_joint],
                "max_joint_velocity_utilization": self.joint_names[velocity_peak_joint],
            },
            "joint_metrics": joint_metrics,
            "sample_count": self._sample_count,
        }


def _nearest_rank_percentile(values: list[tuple[int, float]], percentile: float) -> float:
    if not values:
        raise ValueError("percentile requires at least one value")
    rank = max(1, math.ceil(percentile * len(values)))
    return sorted(value for _, value in values)[rank - 1]


class _BodyJitterAccumulator:
    _NAMES = (
        "roll_pitch_angular_velocity",
        "vertical_velocity",
        "roll_pitch_angular_acceleration",
        "vertical_acceleration",
    )

    def __init__(self) -> None:
        self.values: dict[str, list[tuple[int, float]]] = {
            name: [] for name in self._NAMES
        }

    def add_velocity(self, *, step: int, roll_pitch: float, vertical: float) -> None:
        self.values["roll_pitch_angular_velocity"].append((step, roll_pitch))
        self.values["vertical_velocity"].append((step, vertical))

    def add_acceleration(
        self,
        *,
        step: int,
        roll_pitch: float,
        vertical: float,
    ) -> None:
        self.values["roll_pitch_angular_acceleration"].append((step, roll_pitch))
        self.values["vertical_acceleration"].append((step, vertical))

    def report(self) -> dict[str, Any]:
        report: dict[str, Any] = {}
        for name, samples in self.values.items():
            if not samples:
                report[name] = {
                    "sample_count": 0,
                    "rms": None,
                    "p95": None,
                    "max": None,
                    "peak_step": None,
                }
                continue
            square_sum = sum(value * value for _, value in samples)
            peak_step, peak_value = max(samples, key=lambda item: item[1])
            report[name] = {
                "sample_count": len(samples),
                "rms": math.sqrt(square_sum / len(samples)),
                "p95": _nearest_rank_percentile(samples, 0.95),
                "max": peak_value,
                "peak_step": peak_step,
            }
        return report


class BodyJitterTracker:
    """Measure body shake while excluding resets and command transitions."""

    def __init__(
        self,
        *,
        step_dt_seconds: float,
        command_segments: Iterable[Mapping[str, Any]],
    ) -> None:
        self.step_dt_seconds = float(step_dt_seconds)
        if not math.isfinite(self.step_dt_seconds) or self.step_dt_seconds <= 0.0:
            raise ValueError("step_dt_seconds must be finite and positive")
        self.command_segments: list[dict[str, Any]] = []
        previous_end = -1
        for index, raw_segment in enumerate(command_segments):
            start_step = raw_segment.get("start_step")
            end_step = raw_segment.get("end_step")
            command = raw_segment.get("command")
            if (
                isinstance(start_step, bool)
                or not isinstance(start_step, int)
                or isinstance(end_step, bool)
                or not isinstance(end_step, int)
                or start_step != previous_end + 1
                or end_step < start_step
            ):
                raise ValueError("command segments must be contiguous and ordered")
            if command is not None:
                command = [float(value) for value in command]
                if len(command) != 3 or not all(math.isfinite(value) for value in command):
                    raise ValueError("segment command must contain three finite values")
            self.command_segments.append(
                {
                    "segment_index": index,
                    "start_step": start_step,
                    "end_step": end_step,
                    "command": command,
                }
            )
            previous_end = end_step
        if not self.command_segments:
            raise ValueError("command_segments must not be empty")

        self._whole_run = _BodyJitterAccumulator()
        self._segment_accumulators = [
            _BodyJitterAccumulator() for _ in self.command_segments
        ]
        self._previous_linear_velocity: list[list[float]] | None = None
        self._previous_angular_velocity: list[list[float]] | None = None
        self._previous_step: int | None = None
        self._previous_segment_index: int | None = None
        self._environment_count: int | None = None
        self._excluded_reset_transitions = 0
        self._excluded_segment_transitions = 0
        self._excluded_nonconsecutive_transitions = 0

    def _segment_index(self, step: int) -> int:
        for segment in self.command_segments:
            if segment["start_step"] <= step <= segment["end_step"]:
                return int(segment["segment_index"])
        raise ValueError("step is outside the command segment contract")

    def observe(
        self,
        root_linear_velocity_b: Iterable[Iterable[float]],
        root_angular_velocity_b: Iterable[Iterable[float]],
        done: Iterable[bool],
        *,
        step: int,
    ) -> None:
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("step must be a non-negative integer")
        linear = _finite_matrix(
            root_linear_velocity_b,
            label="root_linear_velocity_b",
            columns=3,
        )
        angular = _finite_matrix(
            root_angular_velocity_b,
            label="root_angular_velocity_b",
            columns=3,
        )
        done_values = list(done)
        if any(not isinstance(value, bool) for value in done_values):
            raise ValueError("done values must be boolean")
        if len(linear) != len(angular) or len(linear) != len(done_values):
            raise ValueError("body jitter environment counts do not match")
        if self._environment_count is None:
            self._environment_count = len(linear)
        elif len(linear) != self._environment_count:
            raise ValueError("body jitter environment count changed")

        segment_index = self._segment_index(step)
        segment_accumulator = self._segment_accumulators[segment_index]
        for env_index, (linear_row, angular_row) in enumerate(
            zip(linear, angular, strict=True)
        ):
            angular_velocity = math.hypot(angular_row[0], angular_row[1])
            vertical_velocity = abs(linear_row[2])
            self._whole_run.add_velocity(
                step=step,
                roll_pitch=angular_velocity,
                vertical=vertical_velocity,
            )
            segment_accumulator.add_velocity(
                step=step,
                roll_pitch=angular_velocity,
                vertical=vertical_velocity,
            )

            if self._previous_step is None:
                continue
            if done_values[env_index]:
                self._excluded_reset_transitions += 1
                continue
            if step != self._previous_step + 1:
                self._excluded_nonconsecutive_transitions += 1
                continue
            if segment_index != self._previous_segment_index:
                self._excluded_segment_transitions += 1
                continue
            assert self._previous_linear_velocity is not None
            assert self._previous_angular_velocity is not None
            previous_linear = self._previous_linear_velocity[env_index]
            previous_angular = self._previous_angular_velocity[env_index]
            roll_pitch_acceleration = math.hypot(
                (angular_row[0] - previous_angular[0]) / self.step_dt_seconds,
                (angular_row[1] - previous_angular[1]) / self.step_dt_seconds,
            )
            vertical_acceleration = abs(
                (linear_row[2] - previous_linear[2]) / self.step_dt_seconds
            )
            self._whole_run.add_acceleration(
                step=step,
                roll_pitch=roll_pitch_acceleration,
                vertical=vertical_acceleration,
            )
            segment_accumulator.add_acceleration(
                step=step,
                roll_pitch=roll_pitch_acceleration,
                vertical=vertical_acceleration,
            )

        self._previous_linear_velocity = linear
        self._previous_angular_velocity = angular
        self._previous_step = step
        self._previous_segment_index = segment_index

    def report(self) -> dict[str, Any]:
        whole_run = self._whole_run.report()
        metrics: dict[str, float | None] = {}
        peak_steps: dict[str, int | None] = {}
        for name, values in whole_run.items():
            metrics[f"body_{name}_rms"] = values["rms"]
            metrics[f"body_{name}_p95"] = values["p95"]
            peak_steps[f"body_{name}_max"] = values["peak_step"]
        command_segments = []
        for segment, accumulator in zip(
            self.command_segments,
            self._segment_accumulators,
            strict=True,
        ):
            command_segments.append({**segment, "statistics": accumulator.report()})
        return {
            "definition": {
                "roll_pitch": "Euclidean magnitude of body-frame x/y components.",
                "vertical": "Absolute body-frame z component.",
                "acceleration": "First velocity difference divided by control step_dt.",
                "transition_policy": (
                    "Acceleration pairs crossing a reset, command boundary, or "
                    "nonconsecutive step are excluded."
                ),
            },
            "units": {
                "roll_pitch_angular_velocity": "rad/s",
                "vertical_velocity": "m/s",
                "roll_pitch_angular_acceleration": "rad/s^2",
                "vertical_acceleration": "m/s^2",
            },
            "step_dt_seconds": self.step_dt_seconds,
            "metrics": metrics,
            "peak_steps": peak_steps,
            "whole_run": whole_run,
            "command_segments": command_segments,
            "excluded_transitions": {
                "reset": self._excluded_reset_transitions,
                "command_segment": self._excluded_segment_transitions,
                "nonconsecutive_step": self._excluded_nonconsecutive_transitions,
            },
        }


class SignalLedger:
    """Record success and failure counts independently for named signals."""

    def __init__(
        self,
        expected_counts: Mapping[str, int],
        *,
        required_signals: Iterable[str] = (),
    ) -> None:
        if not expected_counts:
            raise ValueError("expected_counts must not be empty")
        self._expected: dict[str, int] = {}
        for name, count in expected_counts.items():
            if not isinstance(name, str) or not name:
                raise ValueError("signal names must be non-empty strings")
            if isinstance(count, bool) or not isinstance(count, int) or count < 1:
                raise ValueError(f"expected count for {name} must be positive")
            self._expected[name] = count
        self._required = frozenset(required_signals)
        unknown = sorted(self._required - self._expected.keys())
        if unknown:
            raise ValueError("required signals are not tracked: " + ", ".join(unknown))
        self._successes = {name: 0 for name in self._expected}
        self._failures = {name: 0 for name in self._expected}
        self._errors: dict[str, str | None] = {name: None for name in self._expected}

    def capture(self, name: str, getter: Callable[[], Any]) -> Any | None:
        """Capture one signal and retain a bounded diagnostic on expected errors."""
        self._require_name(name)
        try:
            value = getter()
            if value is None:
                raise ValueError("capture returned no value")
        except CAPTURE_ERRORS as exc:
            self.record_error(name, exc)
            return None
        self.record_success(name)
        return value

    def record_success(self, name: str) -> None:
        self._require_name(name)
        self._successes[name] += 1

    def record_error(self, name: str, error: BaseException | str) -> None:
        self._require_name(name)
        self._failures[name] += 1
        if self._errors[name] is None:
            if isinstance(error, BaseException):
                self._errors[name] = _bounded_error(error)
            else:
                self._errors[name] = str(error)[:500]

    def _require_name(self, name: str) -> None:
        if name not in self._expected:
            raise KeyError(f"untracked signal: {name}")

    def report(self) -> dict[str, Any]:
        signals: dict[str, dict[str, Any]] = {}
        missing_required: list[str] = []
        for name in self._expected:
            sample_count = self._successes[name]
            expected_count = self._expected[name]
            required = name in self._required
            complete = sample_count == expected_count and self._failures[name] == 0
            if required and not complete:
                missing_required.append(name)
            signals[name] = {
                "required": required,
                "available": sample_count > 0,
                "complete": complete,
                "sample_count": sample_count,
                "expected_sample_count": expected_count,
                "error_count": self._failures[name],
                "error": self._errors[name],
            }
        required_counts = [
            self._successes[name] for name in self._required
        ]
        if missing_required:
            status = "partial" if any(required_counts) else "unavailable"
        else:
            status = "complete"
        return {
            "status": status,
            "missing_required_signals": sorted(missing_required),
            "signals": signals,
        }


def telemetry_report(
    *,
    requested: bool,
    runner: str,
    ledger: SignalLedger | None,
    additional_required_signals: Iterable[str] = (),
) -> dict[str, Any]:
    additional_required_signals = tuple(additional_required_signals)
    required = sorted(required_signals_for_runner(runner) | frozenset(additional_required_signals))
    if not requested:
        return {
            "telemetry_status": "not_requested",
            "telemetry_required_for_complete_assessment": runner_requires_complete_telemetry(
                runner
            ) or bool(additional_required_signals),
            "required_signals": required,
            "missing_required_signals": required,
            "signal_status": {},
        }
    if ledger is None:
        raise ValueError("requested telemetry requires a signal ledger")
    report = ledger.report()
    return {
        "telemetry_status": report["status"],
        "telemetry_required_for_complete_assessment": runner_requires_complete_telemetry(
            runner
        ) or bool(additional_required_signals),
        "required_signals": required,
        "missing_required_signals": report["missing_required_signals"],
        "signal_status": report["signals"],
    }


def metric_availability_report(
    signal_status: Mapping[str, Mapping[str, Any]],
    metric_sources: Mapping[str, Iterable[str]],
) -> dict[str, dict[str, Any]]:
    """Describe whether every source needed for each derived metric is complete."""
    report: dict[str, dict[str, Any]] = {}
    for metric, raw_sources in metric_sources.items():
        source_names = tuple(raw_sources)
        if not source_names:
            raise ValueError(f"metric {metric} has no source signals")
        try:
            sources = [signal_status[name] for name in source_names]
        except KeyError as exc:
            raise ValueError(f"metric {metric} references an unknown signal") from exc
        complete = all(source.get("complete") is True for source in sources)
        errors = {
            name: signal_status[name].get("error")
            for name in source_names
            if signal_status[name].get("error") is not None
        }
        report[metric] = {
            "available": complete,
            "complete": complete,
            "partial": not complete
            and any(source.get("available") is True for source in sources),
            "source_signals": list(source_names),
            "errors": errors,
        }
    return report


def record_complete_metric(
    metrics: dict[str, float],
    availability: Mapping[str, Mapping[str, Any]],
    name: str,
    value: Callable[[], float],
) -> None:
    """Record a derived metric only when all of its sources are complete."""
    if availability.get(name, {}).get("complete") is True:
        metrics[name] = float(value())
