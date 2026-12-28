# SPDX-License-Identifier: Apache-2.0
"""Exercise native evidence checks with a small CPU transition across a reset."""

import copy
from pathlib import Path
import tempfile
import unittest

import torch

from scripts.tests.test_lw_motion_evaluation_cfg import make_models, replay_actor, resolve, scenario
from scripts.tests.test_lw_motion_evaluation_runtime import reference
from scripts.tests.test_lw_beyondmimic_data import MOTIONS
from robot_lab.assets.LW import LW_BODY_NAMES
from robot_lab.tasks.manager_based.beyondmimic.mdp.motion_data import LWMotion
from robot_lab.tasks.manager_based.beyondmimic.mdp.symmetry import POLICY_TERMS
from evaluation.motion_telemetry import CONTACTS, summarize
from evaluation.policy import motion_distribution
from policy_evaluation_evidence import EvaluationEvidenceError, validate_motion_telemetry


class MotionTelemetryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        path = Path(folder.name) / "model_0.pt"
        _, _, agent = resolve("leg", "ovphysx")
        torch.save(make_models(agent), path)
        checkpoint = reference(path)
        cls.case = cls.short_scenario()
        cls.result, cls.telemetry = cls.cpu_rollout(checkpoint)

    @staticmethod
    def short_scenario():
        case = scenario()
        case["duration_steps"] = 3
        del case["scenario_overrides"]["evaluation.motion_physics_window"]
        return case

    @staticmethod
    def cpu_rollout(checkpoint, artifact=None, video=False):
        """Produce the same three transitions for direct checks and isolated publication."""
        actor = replay_actor(Path(checkpoint["path"]).read_bytes(), checkpoint["sha256"], std_type="scalar")
        distribution = motion_distribution(actor)
        motion = LWMotion(MOTIONS["leg"], LW_BODY_NAMES[:9])
        keys = [k for k, _ in POLICY_TERMS]
        history = dict(input_shapes=dict(policy=[1, 590], critic=[1, 146]), term_order=dict(policy=keys),
                       history_lengths=dict(policy=dict.fromkeys(keys, 10)), flatten_order="per-term history, oldest to newest",
                       reset_checks=[dict(after_control_step=i, reference_frame=0) for i in (-1, 1)])
        meta = dict(native_format=1, frame_count=170, fps=50.0, mode="nominal_start", body_names=list(LW_BODY_NAMES[:9]),
                    contact_body_names=CONTACTS, environment_origin=[0.]*3, sampling_phase="post_physics_pre_reset",
                    observation_history=history, action_clip=None, joint_position_scale=.25, wheel_velocity_scale=1.,
                    motion_file=reference(MOTIONS["leg"]),
                    conversion_manifest=reference(MOTIONS["leg"].with_name("conversion_manifest.json")),
                    action_sampling=dict(mode="mean", distribution="Normal", std_source="checkpoint",
                                         checkpoint_sha256=checkpoint["sha256"], **distribution))
        rows = []
        for step, frame in enumerate([0, 1, 0]):
            q, v = motion.joint_pos[frame].tolist(), motion.joint_vel[frame].tolist()
            pos, rot = motion.body_pos_w[frame].flatten().tolist(), motion.body_quat_w[frame].flatten().tolist()
            current = torch.cat((motion.joint_pos[frame], motion.joint_vel[frame])).clamp(-100, 100)
            if frame == 0:
                obs = torch.cat((current.repeat(10), torch.zeros(390)))
            else:
                obs = obs.clone()
                obs[180:200] = current
                obs[-10:] = torch.tensor(rows[-1]["action"])
            mean = actor({"policy": obs.unsqueeze(0)})[0].tolist()
            selected = mean if artifact is None else artifact(obs.unsqueeze(0))[0].tolist()
            rows.append(dict(step=step, episode_id=int(step == 2), frame_index=frame, episode_start_frame=0,
                             command=q + v, actor_input=obs.tolist(), action=selected, policy_action=selected, mean_action=mean,
                             action_std=distribution["action_std"], delay_steps=[0]*10, joint_position=q, joint_velocity=v,
                             default_joint_position=[0.]*10, default_joint_velocity=[0.]*10,
                             joint_position_target=[x*.25 for x in selected[:8]]+[0.]*2, joint_velocity_target=[0.]*8+selected[8:],
                             reference_joint_position=q, reference_joint_velocity=v, projected_gravity_b=[0., 0., -1.],
                             joint_position_error=[0.]*10, joint_velocity_error=[0.]*10, contact_forces_w=[0.]*12,
                             anchor_position_error=[0.]*3, anchor_orientation_error=[0.], applied_torque=[0.]*10,
                             computed_torque=[0.]*10, root_position_w=pos[:3], root_quaternion_w=rot[:4],
                             root_linear_velocity_b=[0.]*3, root_angular_velocity_b=[0.]*3, body_position_w=pos,
                             body_quaternion_w=rot, reference_body_position_w=pos, reference_body_quaternion_w=rot,
                             body_position_error=[0.]*9, body_orientation_error=[0.]*9, reward=0.0,
                             sim_time_seconds=(step+1)*.02, done=step == 1, timeout=False,
                             termination_terms=dict(motion_finished=False, time_out=False, anchor_pos=step == 1,
                                                    anchor_ori=False, ee_body_pos=False)))
            if artifact is not None:
                errors = torch.tensor(selected) - torch.tensor(mean)
                rows[-1].update(native_action=mean, action_error=errors.tolist(),
                                max_abs_action_error_all_envs=float(errors.abs().max()))
            if video:
                rows[-1]["video_frame"] = step
        result, telemetry = summarize(rows, [], meta, [120.]*6+[27.,27.,40.,40.], 1.)
        resource = dict(idle_gpu_required=True, training_overlap=False, telemetry_stride=1, video_requested=video, device="cpu",
                        num_envs=1, telemetry_env_index=0)
        result.update(artifact="native", runner="OnPolicyRunner", algorithm="PPO", physics="ovphysx",
                      inputs=dict(checkpoint=checkpoint, resource_mode=resource),
                      control_steps=3, physics_steps=12, physics_dt_s=.005)
        if artifact is not None:
            result["artifact"] = artifact.kind
            result["deployment"] = telemetry["deployment"] = dict(
                device="cpu", reference_device="cpu", kind=artifact.kind, artifact_sha256=artifact.sha256,
                limit=1e-5, sample_count=3)
        return result, telemetry

    def test_reset_and_censored_tail(self):
        validate_motion_telemetry(self.result, self.telemetry, self.case)
        self.assertEqual(self.result["metrics"]["failed_episodes"], 1)
        self.assertEqual(self.result["metrics"]["censored_episodes"], 1)

    def test_tamper_and_invalid_values(self):
        for key, index, value in (("mean_action", 0, 42.), ("joint_velocity_target", 9, 99.),
                                  ("delay_steps", 0, 2), ("action_std", 1, -1.), ("actor_input", 589, 9.),
                                  ("contact_forces_w", 0, float("nan")), ("reference_joint_position", 2, 5.)):
            telemetry = copy.deepcopy(self.telemetry)
            telemetry["samples"][-1][key][index] = value
            with self.subTest(signal=key), self.assertRaises(EvaluationEvidenceError):
                validate_motion_telemetry(self.result, telemetry, self.case)

    def test_native_frame_order_and_history_checks_are_mandatory(self):
        for field in ("episode_id", "frame_index", "actor_input", "delay_steps", "action_std"):
            data = copy.deepcopy(self.telemetry)
            del data["samples"][0][field]
            with self.subTest(field=field), self.assertRaises(EvaluationEvidenceError):
                validate_motion_telemetry(self.result, data, self.case)

    def test_randomized_delay_changes_only_at_reset(self):
        result, data, case = copy.deepcopy((self.result, self.telemetry, self.case))
        case["scenario_overrides"]["evaluation.motion_mode"] = "randomized_start"
        result["motion_diagnostics"]["mode"] = data["motion_diagnostics"]["mode"] = "randomized_start"
        data["samples"][2]["delay_steps"][0] = 2
        validate_motion_telemetry(result, data, case)
        data["samples"][1]["delay_steps"][0] = 1
        with self.assertRaisesRegex(EvaluationEvidenceError, "delays changed without reset"):
            validate_motion_telemetry(result, data, case)
