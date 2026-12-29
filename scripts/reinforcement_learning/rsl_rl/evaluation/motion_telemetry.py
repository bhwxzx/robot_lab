# SPDX-License-Identifier: Apache-2.0
"""Read LW transitions before automatic resets and after each scene sensor update."""

import weakref

import torch

from isaaclab.actuators.newton import read_group_parameter
from isaaclab.managers.manager_term_cfg import RecorderTermCfg
from isaaclab.managers.recorder_manager import DatasetExportMode, RecorderManagerBaseCfg, RecorderTerm
from isaaclab.sensors import SensorBase, SensorBaseCfg
from isaaclab.utils.math import quat_apply, quat_error_magnitude, quat_inv, quat_mul, yaw_quat

from robot_lab.assets.LW import LW_BODY_NAMES, LW_JOINT_NAMES, lw_body_path
from robot_lab.tasks.manager_based.beyondmimic.mdp.symmetry import POLICY_TERMS
from .telemetry import joint_limits, signals

CONTACTS = list(LW_BODY_NAMES[-4:])


def vector(value):
    return value.flatten().tolist()


def delay_steps(robot):
    values = {}
    for group, cfg in robot.cfg.actuators.items():
        steps = read_group_parameter(robot.actuators, group, "delay", "delay_steps")
        values.update(zip(cfg.joint_names_expr, steps[0].tolist(), strict=True))
    return [int(values[name]) for name in LW_JOINT_NAMES]


class SubstepSensor(SensorBase):
    """The decimation recorder hook precedes scene.update in 3.1.

    This last scene sensor consumes the pending hook after articulation and
    contact updates. It never advances simulation or updates another sensor.
    """

    recorder = None

    @property
    def data(self):
        return self.recorder().substeps if self.recorder else []

    def _initialize_impl(self):
        super()._initialize_impl()

    def update(self, dt, force_recompute=False):
        super().update(dt, force_recompute=True)

    def _update_buffers_impl(self, env_mask):
        recorder = self.recorder() if self.recorder else None
        if recorder is not None and recorder.pending:
            recorder.capture_substep()


def install(cfg, window):
    cfg.recorders = RecorderManagerBaseCfg(dataset_export_mode=DatasetExportMode.EXPORT_NONE,
                                            export_in_record_pre_reset=False)
    cfg.recorders.tracking = RecorderTermCfg(class_type=TrackingRecorder)
    if window is not None:
        cfg.scene.motion_substeps = SensorBaseCfg(
            class_type=SubstepSensor, prim_path=lw_body_path("base_link"), update_period=cfg.sim.dt
        )


class TrackingRecorder(RecorderTerm):
    pending = False
    active = False
    capture_window = False
    video = None

    def bind(self, window):
        raw = self._env
        self.motion = raw.command_manager.get_term("motion")
        self.robot = raw.scene["robot"]
        self.sensor = raw.scene["contact_forces"]
        self.contact_ids, names = self.sensor.find_bodies(CONTACTS, preserve_order=True)
        if list(names) != CONTACTS or tuple(self.motion.cfg.body_names) != LW_BODY_NAMES[:9]:
            raise ValueError("unexpected LW tracking or contact order")
        self.wheels = [self.robot.body_names.index(name) for name in CONTACTS[-2:]]
        self.window = window
        self.substeps = []
        if window is not None:
            sensors = list(raw.scene.sensors)
            if sensors.index("motion_substeps") <= sensors.index("contact_forces"):
                raise ValueError("substep observer must follow the native contact sensor")
            raw.scene["motion_substeps"].recorder = weakref.ref(self)
        self.limits = joint_limits(self.robot, 1)[0][0]

    def wheel_velocity(self):
        return vector(self.robot.data.body_link_lin_vel_w.torch[0, self.wheels])

    def begin(self, step, episode, start_frame):
        if self.active or self.pending:
            raise RuntimeError("incomplete previous tracking transition")
        frame = int(self.motion.time_steps[0])
        self.context = dict(frame_index=frame, episode_start_frame=start_frame, episode_id=episode)
        self.step = step
        self.substeps = []
        self.row = None
        self.active = True
        self.capture_window = self.window is not None and self.window[0] <= frame <= self.window[1]
        if self.capture_window:
            self.previous_velocity = self.wheel_velocity()

    def record_post_physics_decimation_step(self):
        if self.active and self.capture_window:
            if self.pending:
                raise RuntimeError("missing substep sensor update")
            self.pending = True
        return None, None

    def physical(self):
        return dict(joint_velocity=vector(self.robot.data.joint_vel.torch),
                    computed_torque=vector(self.robot.actuators.computed_effort.torch),
                    applied_torque=vector(self.robot.actuators.applied_effort.torch),
                    contact_forces_w=vector(self.sensor.data.net_normal_forces_w.torch[0, self.contact_ids]))

    def capture_substep(self):
        self.pending = False
        index = len(self.substeps)
        absolute = self.step * self._env.cfg.decimation + index
        velocity = self.wheel_velocity()
        self.substeps.append(dict(
            **self.context, **self.physical(), control_step=self.step, substep=index, physics_step=absolute,
            sim_time_seconds=(absolute + 1) * self._env.physics_dt,
            joint_acceleration=vector(self.robot.data.joint_acc.torch),
            wheel_center_position_w=vector(self.robot.data.body_link_pos_w.torch[0, self.wheels]),
            wheel_center_velocity_before_w=self.previous_velocity, wheel_center_velocity_w=velocity,
        ))
        self.previous_velocity = velocity

    def record_post_step(self):
        if not self.active:
            return None, None
        raw, cmd, data = self._env, self.motion, self.robot.data
        if self.pending or (self.capture_window and len(self.substeps) != raw.cfg.decimation):
            raise RuntimeError(f"expected four synchronized physics samples, got {len(self.substeps)}")
        if self.context["frame_index"] != int(cmd.time_steps[0]):
            raise RuntimeError("reference advanced before terminal observation")
        # Recompute the alignment at the measured end pose without mutating command caches.
        rotation = yaw_quat(quat_mul(cmd.robot_anchor_quat_w, quat_inv(cmd.anchor_quat_w)))
        rotation = rotation[:, None].expand_as(cmd.body_quat_w)
        origin = cmd.robot_anchor_pos_w.clone()
        origin[:, 2] = cmd.anchor_pos_w[:, 2]
        target = origin[:, None] + quat_apply(rotation, cmd.body_pos_w - cmd.anchor_pos_w[:, None])
        values = dict(
            command=cmd.command, action=raw.action_manager.action,
            root_position_w=data.root_link_pos_w.torch, root_quaternion_w=data.root_link_quat_w.torch,
            root_linear_velocity_b=data.root_lin_vel_b.torch, root_angular_velocity_b=data.root_ang_vel_b.torch,
            projected_gravity_b=data.projected_gravity_b.torch, joint_position=data.joint_pos.torch,
            default_joint_position=data.default_joint_pos.torch, default_joint_velocity=data.default_joint_vel.torch,
            joint_position_target=data.joint_pos_target.torch, joint_velocity_target=data.joint_vel_target.torch,
            reference_joint_position=cmd.joint_pos, reference_joint_velocity=cmd.joint_vel,
            joint_position_error=cmd.joint_pos - cmd.robot_joint_pos, joint_velocity_error=cmd.joint_vel - cmd.robot_joint_vel,
            body_position_w=cmd.robot_body_pos_w, body_quaternion_w=cmd.robot_body_quat_w,
            reference_body_position_w=cmd.body_pos_w, reference_body_quaternion_w=cmd.body_quat_w,
            anchor_position_error=cmd.anchor_pos_w - cmd.robot_anchor_pos_w,
            anchor_orientation_error=quat_error_magnitude(cmd.anchor_quat_w, cmd.robot_anchor_quat_w),
            body_position_error=torch.linalg.vector_norm(target - cmd.robot_body_pos_w, dim=-1),
            body_orientation_error=quat_error_magnitude(quat_mul(rotation, cmd.body_quat_w), cmd.robot_body_quat_w),
        )
        terms = raw.termination_manager
        self.row = dict(**self.context, **self.physical(), **{name: vector(t) for name, t in values.items()},
                        step=self.step, sim_time_seconds=(self.step + 1) * raw.step_dt,
                        delay_steps=delay_steps(self.robot), reward=float(raw.reward_buf[0]),
                        done=bool(raw.reset_buf[0]), timeout=bool(terms.time_outs[0]),
                        termination_terms={name: bool(terms.get_term(name)[0]) for name in terms.active_terms})
        if self.video is not None:
            self.video.capture(self.step + 1, self.row["root_position_w"])
            self.row["video_frame"] = self.step
        self.active = False
        return None, None


def history_contract(raw, obs):
    order = [name for name, _ in POLICY_TERMS]
    manager = raw.observation_manager
    policy = raw.cfg.observations.policy
    if (list(manager.active_terms["policy"]) != order or policy.history_order != "term"
            or policy.history_newest_first is not False or policy.history_length != 10
            or not policy.flatten_history_dim or obs["policy"].shape != (1, 590) or obs["critic"].shape != (1, 146)):
        raise ValueError("invalid LW policy or critic observation layout")
    return dict(input_shapes={k: list(v.shape) for k, v in obs.items()}, term_order=manager.active_terms,
                history_lengths={"policy": dict.fromkeys(order, 10)}, flatten_order="per-term history, oldest to newest",
                reset_checks=[])


def check_history(obs, cmd, history, after_step, reset):
    parts = obs["policy"].split([10 * width for _, width in POLICY_TERMS], dim=1)
    frames = [p.reshape(10, -1) for p in parts]
    if not torch.equal(frames[0][-1], cmd.command[0].clamp(-100, 100)) or frames[3][:, -2:].any():
        raise ValueError("stale motion reference or non-zero wheel position")
    if reset:
        if any(not torch.equal(p, p[-1:].expand_as(p)) for p in frames) or frames[-1].any():
            raise ValueError("stale action or observation history after reset")
        history["reset_checks"].append(dict(after_control_step=after_step, reference_frame=int(cmd.time_steps[0])))


def summarize(rows, physics, diagnostic, limits, elapsed):
    required = signals.motion_signals("native_action" in rows[0], "video_frame" in rows[0])
    ledger = signals.SignalLedger(dict.fromkeys(required, len(rows)), required_signals=required)
    for row in rows:
        for name in required:
            if row.get(name) is None:
                raise ValueError(f"missing motion signal {name}")
            ledger.record_success(name)
    evidence = signals.telemetry_report(requested=True, runner="OnPolicyRunner", ledger=ledger,
                                        additional_required_signals=required)
    metrics = signals.summarize_motion_samples(rows, LW_JOINT_NAMES, limits)
    if "native_action" in required:
        metrics["max_abs_action_error"] = max(row["max_abs_action_error_all_envs"] for row in rows)
    metrics["real_time_factor"] = len(rows) * 0.02 / max(elapsed, 1e-12)
    availability = signals.metric_availability_report(evidence["signal_status"], dict.fromkeys(metrics, evidence["required_signals"]))
    result = dict(telemetry=evidence, metrics=metrics, motion_diagnostics=diagnostic, metric_availability=availability,
                  **{k: evidence[k] for k in ("telemetry_status", "missing_required_signals",
                                              "telemetry_required_for_complete_assessment")})
    telemetry = dict(environment_index=0, stride=1, step_dt_seconds=0.02, joint_names=list(LW_JOINT_NAMES),
                     joint_effort_limits=limits, quaternion_order="xyzw", motion_diagnostics=diagnostic,
                     samples=rows, **evidence)
    if "physics_window" in diagnostic:
        telemetry["physics_samples"] = physics
        result["physics_window_metrics"] = signals.summarize_motion_physics(physics, limits, 0.005)
    return result, telemetry
