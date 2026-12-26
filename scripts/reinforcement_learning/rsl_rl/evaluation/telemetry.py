# SPDX-License-Identifier: BSD-3-Clause
"""Sample physical transitions before auto-reset, with no recorder dataset exports."""

import math

import torch
from isaaclab.managers.manager_term_cfg import RecorderTermCfg
from isaaclab.managers.recorder_manager import DatasetExportMode, RecorderManagerBaseCfg, RecorderTerm
from isaaclab.utils.math import matrix_from_quat
from pxr import UsdGeom

from robot_lab.assets.LW import LW_JOINT_NAMES, lw_rated_joint_speeds
from robot_lab.tasks.manager_based.locomotion.velocity.mdp.foot_rewards import _FootGround, _Sole, terrain_height_below

if __package__ == "evaluation":
    import policy_evaluation_telemetry as signals
else:
    from .. import policy_evaluation_telemetry as signals


class Transition(RecorderTerm):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        robot = env.scene["robot"]
        self.names = cfg.links
        ids = [robot.body_names.index(name) for name in self.names]
        self.contacts = _FootGround(env, robot, ids)
        cache = UsdGeom.XformCache()
        self.soles = [_Sole(env.sim.stage.GetPrimAtPath(path), cache, env.device) for path in self.contacts.link_paths]
        self.substeps = []
        self.video = None

    def ground(self):
        env = self._env
        contact = self.contacts
        contact.update(env)
        poses = contact.robot.data.body_link_pose_w.torch[:, contact.body_ids]
        down = matrix_from_quat(poses[..., 3:])[..., 2, :]
        points = torch.stack([sole.lowest(poses[:, i], down[:, i]) for i, sole in enumerate(self.soles)], dim=1)
        return torch.stack((contact.load, points[..., 2] - terrain_height_below(env, points), contact.speed), -1)

    def record_post_step(self):
        env = self._env
        robot = env.scene["robot"]
        data = robot.data
        self.step = env.common_step_counter
        self.state = {name: value.torch.clone() for name, value in {
            "root_position_w": data.root_link_pos_w, "root_quaternion_w": data.root_link_quat_w,
            "root_linear_velocity_b": data.root_lin_vel_b, "root_angular_velocity_b": data.root_ang_vel_b,
            "projected_gravity_b": data.projected_gravity_b, "joint_position": data.joint_pos,
            "joint_velocity": data.joint_vel, "applied_torque": robot.actuators.applied_effort,
        }.items()}
        self.state["applied_action"] = env.action_manager.action.clone()
        self.state["episode_step"] = env.episode_length_buf.clone()
        self.state["foot_ground"] = self.ground()
        self.terms = {name: env.termination_manager.get_term(name).clone()
                      for name in env.termination_manager.active_terms}
        self.terminated = env.reset_terminated.clone()
        self.truncated = env.reset_time_outs.clone()
        if self.video is not None:
            self.video.capture(self.step, self.state["root_position_w"][0].tolist())
        return None, None


class PhysicsTransition(Transition):
    """Extra 5 ms records only for the explicitly requested plane probe."""

    def record_post_physics_decimation_step(self):
        self.contacts.step = -1
        self.substeps.append(foot_record(self.names, self.ground()[0].tolist()))
        return None, None


def foot_record(names, rows):
    return {name: dict(normal_force_n=load, sole_clearance_m=gap,
                       contact_slip_speed_m_s=speed if load > 0 else None)
            for name, (load, gap, speed) in zip(names, rows, strict=True)}


def install_recorder(cfg, task, options):
    wheel = "-wheel-" in task
    probe = options.get(signals.ROA_FOOT_OPTION, False)
    if probe and (wheel or cfg.scene.terrain.terrain_type != "plane"):
        raise ValueError("the ROA plane probe requires LW leg")
    cfg.recorders = RecorderManagerBaseCfg(dataset_export_mode=DatasetExportMode.EXPORT_NONE,
                                           export_in_record_pre_reset=False)
    term = RecorderTermCfg(class_type=PhysicsTransition if probe else Transition)
    term.links = [side + ("_wheel_link" if wheel else "_foot_link") for side in ("left", "right")]
    cfg.recorders.transition = term


def joint_limits(robot, n):
    from isaaclab.actuators.newton import read_group_parameter

    if tuple(robot.joint_names) != LW_JOINT_NAMES:
        raise ValueError("unrecognized LW joint order")
    limits = {}
    for name, group in robot.cfg.actuators.items():
        values = read_group_parameter(robot.actuators, name, "clamping", "max_effort")
        limits.update(zip(group.joint_names_expr, values.unbind(1), strict=True))
    effort = torch.stack([limits[j] for j in LW_JOINT_NAMES], dim=1)
    rated = lw_rated_joint_speeds(robot.cfg)
    return effort.tolist(), [list(rated) for _ in range(n)]


def finite(data):
    if any(not torch.isfinite(t).all() for t in data.values()):
        raise ValueError("nonfinite LW observation, action or physical signal")


class Telemetry:
    def __init__(self, raw, scenario, index):
        self.index = index
        self.duration = scenario["duration_steps"]
        self.n = raw.num_envs
        self.dt = raw.step_dt
        self.rec = raw.recorder_manager.get_term("transition")
        self.samples = []
        robot = raw.scene["robot"]
        effort, speeds = joint_limits(robot, self.n)
        self.constants = dict(joint_names=list(robot.joint_names), joint_effort_limits=effort[index],
                              joint_velocity_limits=speeds[index])
        self.limits = signals.JointLimitTracker(robot.joint_names, effort, speeds)
        segments = scenario["command_schedule"] or [dict(start_step=0, end_step=self.duration-1, command=None)]
        self.jitter = signals.BodyJitterTracker(step_dt_seconds=self.dt, command_segments=segments)
        self.previous = None
        self.previous_done = torch.zeros(self.n, dtype=torch.bool, device=raw.device)
        self.totals = torch.zeros(5, device=raw.device, dtype=torch.float64)
        self.peaks = {}
        self.terms = {}
        self.first = {}
        self.timeouts = self.endings = self.pairs = 0

    def add(self, step, command, action, diagnostics, reward, done, extras, reset_position):
        rec, idx = self.rec, self.index
        if rec.step != step + 1 or not torch.equal(done, rec.terminated | rec.truncated):
            raise ValueError("transition recorder missed a step or a reset")
        timeout = rec.truncated & ~rec.terminated
        if "time_outs" in extras and not torch.equal(timeout, extras["time_outs"]):
            raise ValueError("timeout mask mismatch")
        state = rec.state
        finite(dict(state, action=action, reward=reward, command=command, **diagnostics))
        data = {k: t.tolist() for k, t in state.items()}
        terms = [k for k, mask in rec.terms.items() if mask[idx]]
        for name, mask in rec.terms.items():
            count = int(mask.sum())
            self.terms[name] = self.terms.get(name, 0) + count
            if count:
                self.first.setdefault(name, step)
        self.timeouts += int(timeout.sum())
        self.endings += int(done.sum())
        self.limits.observe(data["applied_torque"], data["joint_velocity"], step=step)
        # These are pre-reset velocities. The pair *after* a done crosses a reset.
        self.jitter.observe(data["root_linear_velocity_b"], data["root_angular_velocity_b"],
                            self.previous_done.tolist(), step=step)
        linear, angular = state["root_linear_velocity_b"], state["root_angular_velocity_b"]
        tilt = state["projected_gravity_b"][:, :2].norm(dim=1)
        self.totals[0] += reward.sum()
        self.totals[1] += (command[:, :2] - linear[:, :2]).square().sum()
        self.totals[2] += (command[:, 2] - angular[:, 2]).square().sum()
        self.totals[3] += tilt.square().sum()
        delta = None
        if self.previous is not None:
            diff = action - self.previous
            valid = diff[~self.previous_done]
            self.totals[4] += valid.square().sum()
            self.pairs += valid.numel()
            if not self.previous_done[idx]:
                delta = diff[idx].tolist()
        self.previous, self.previous_done = action.clone(), done.clone()
        for key, tensor in (("max_tilt", tilt), ("max_abs_action", action),
                            ("max_abs_applied_torque", state["applied_torque"]),
                            ("max_abs_joint_velocity", state["joint_velocity"])):
            value = float(tensor.abs().max())
            if key not in self.peaks or value > self.peaks[key][0]:
                self.peaks[key] = (value, step)
        sample = {name: rows[idx] for name, rows in data.items()}
        sample["foot_ground"] = foot_record(rec.names, sample["foot_ground"])
        sample.update(step=step, command=command[idx].tolist(), action=action[idx].tolist(), action_delta=delta,
                      reward=float(reward[idx]), done=bool(done[idx]), timeout=bool(timeout[idx]), termination_terms=terms)
        if done[idx]:
            sample["reset_root_position_w"] = reset_position[idx].tolist()
        sample.update({name: t[idx].tolist() for name, t in diagnostics.items()})
        self.samples.append(sample)

    def report(self, runner, diagnostics, elapsed):
        if len(self.samples) != self.duration:
            raise ValueError("incomplete transition sequence")
        required = set(signals.TELEMETRY_SIGNALS) | {"applied_action", "foot_ground", "episode_step"}
        if "roa_diagnostics" in diagnostics:
            info = diagnostics["roa_diagnostics"]
            required.update(signals.roa_diagnostic_signals(info["controller"], info["use_velocity_estimation"]))
        if "dwaq_diagnostics" in diagnostics:
            required.update(signals.DWAQ_DIAGNOSTIC_SIGNALS)
        if "deployment" in diagnostics:
            required.update(signals.DEPLOYMENT_SIGNALS)
        if "roa_sensor_source_step" in self.samples[0]:
            required.update(signals.ROA_SENSOR_DELAY_SIGNALS)
        ledger = signals.SignalLedger({k: 1 if k in self.constants else self.duration for k in sorted(required)},
                                      required_signals=required)
        for key in required:
            for row in [self.constants] if key in self.constants else self.samples:
                ledger.capture(key, lambda: row.get(key))
        status = signals.telemetry_report(requested=True, runner=runner, ledger=ledger,
                                          additional_required_signals=required)
        telemetry = dict(environment_index=self.index, stride=1, step_dt_seconds=self.dt,
                         sampling_phase="post_physics_pre_reset", quaternion_order="xyzw",
                         limit_sources=["actuator_max_effort", "rated_joint_speed"], contact_links=self.rec.names,
                         samples=self.samples, **self.constants, **status, **diagnostics)
        if self.rec.substeps:
            records = [dict(control_step=i//4, substep=i%4, **v) for i, v in enumerate(self.rec.substeps)]
            telemetry["foot_ground"] = dict(feet=self.rec.names, physics_dt_s=self.dt/4, records=records)
        n = self.n * self.duration
        reward, xy, yaw, tilt, change = self.totals.tolist()
        jitter, limits = self.jitter.report(), self.limits.report()
        metrics = dict(mean_reward=reward/n, termination_rate=(self.endings-self.timeouts)/n,
                       timeout_rate=self.timeouts/n, tracking_xy_rmse=math.sqrt(xy/(2*n)),
                       tracking_yaw_rmse=math.sqrt(yaw/n), tilt_rms=math.sqrt(tilt/n),
                       action_rate_rms=math.sqrt(change/self.pairs) if self.pairs else None,
                       real_time_factor=self.duration*self.dt/elapsed, **limits["metrics"], **jitter["metrics"])
        metrics.update({k: v[0] for k, v in self.peaks.items()})
        metrics.update({f"termination_term_{key}_rate": value/n for key, value in self.terms.items()})
        if "illegal_contact" in self.terms:
            metrics["illegal_contact_rate"] = self.terms["illegal_contact"]/n
        sources = {
            "tracking_xy_rmse": ("command", "root_linear_velocity_b"),
            "tracking_yaw_rmse": ("command", "root_angular_velocity_b"),
            "max_abs_joint_velocity": ("joint_velocity",), "max_abs_applied_torque": ("applied_torque",),
            "tilt_rms": ("projected_gravity_b",), "max_tilt": ("projected_gravity_b",),
            "action_rate_rms": ("action", "done"),
        }
        if "deployment" in diagnostics:
            metrics["max_abs_action_error"] = max(row["max_abs_action_error_all_envs"] for row in self.samples)
            sources["max_abs_action_error"] = ("action", *signals.DEPLOYMENT_SIGNALS)
        for key in limits["metrics"]:
            sources[key] = (("joint_names", "joint_effort_limits", "applied_torque") if "effort" in key
                            else ("joint_names", "joint_velocity_limits", "joint_velocity"))
        for key in jitter["metrics"]:
            sources[key] = ("root_angular_velocity_b" if "angular" in key else "root_linear_velocity_b",)
        availability = signals.metric_availability_report(status["signal_status"], sources)
        for key in list(metrics):
            if metrics[key] is None:
                availability[key].update(available=False, complete=False, partial=True, reason="no valid pairs")
                del metrics[key]
        result = dict(telemetry=status, telemetry_status=status["telemetry_status"],
                      telemetry_required_for_complete_assessment=True,
                      missing_required_signals=status["missing_required_signals"], metrics=metrics,
                      metric_availability=availability, joint_limit_evidence=limits, body_jitter_evidence=jitter,
                      endings=self.endings, timeouts=self.timeouts, termination_counts=self.terms,
                      motion_evidence=dict(step_dt_seconds=self.dt, termination_first_steps=self.first,
                                           peak_steps={**{k: v[1] for k, v in self.peaks.items()},
                                                       **limits["peak_steps"], **jitter["peak_steps"]}), **diagnostics)
        return result, telemetry
