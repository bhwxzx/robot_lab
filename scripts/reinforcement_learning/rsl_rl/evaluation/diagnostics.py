# SPDX-License-Identifier: BSD-3-Clause
"""Deterministic pre-action interventions using RSL-RL 6.x actor features."""
from types import SimpleNamespace

import torch

from robot_lab.rl.velocity_diagnostics import critic_diagnostic_layout


def _scale(actual, scale):
    scale = actual.new_tensor(scale).flatten() if not torch.is_tensor(scale) else scale.to(actual).flatten()
    if scale.numel() not in (1, 3) or not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("expected a positive finite velocity scale")
    return scale


def _snapshot(values, actual):
    for key, tensor in values.items():
        if tensor.ndim != 2 or len(tensor) != len(actual) or not torch.isfinite(tensor).all():
            raise ValueError(f"invalid diagnostic signal: {key}")
    return {key: tensor.detach().clone() for key, tensor in values.items()}


def _output(actor, features):
    return actor.distribution.deterministic_output(actor.mlp(features))


@torch.inference_mode()
def capture_dwaq_diagnostics(actor, obs, actual, scale, *, offset=None):
    scale = _scale(actual, scale)
    start = actor.frame_dim if offset is None else offset
    label = obs["critic"][:, start:start + 3] / scale
    if not torch.allclose(label, actual, rtol=1e-5, atol=1e-6):
        raise ValueError("DWAQ velocity label differs from pre-action physical velocity")
    features = actor.get_latent(obs)
    return _snapshot({
        "dwaq_true_velocity_b": actual, "dwaq_label_velocity_b": label,
        "dwaq_estimated_velocity_b": features[:, :3] / scale,
        "dwaq_latent": features[:, 3:actor.code_dim],
        "dwaq_estimated_velocity_action": _output(actor, features),
        "dwaq_true_velocity_action": _output(actor, torch.cat((actual * scale, features[:, 3:]), -1)),
    }, actual)


@torch.inference_mode()
def capture_roa_diagnostics(actor, obs, actual, scale, *, include_ablations=False):
    scale = _scale(actual, scale)
    label = actor.true_velocity(obs)
    if not torch.allclose(label / scale, actual, rtol=1e-5, atol=1e-6):
        raise ValueError("ROA velocity label differs from pre-action physical velocity")
    if include_ablations and not actor.use_velocity_estimation:
        raise ValueError("ROA ablations require explicit velocity estimation")
    current = obs["policy"][:, -actor.frame_dim:]
    latent, predicted = actor.history_encoder(obs["policy"])
    teacher, privileged = actor.teacher_output(obs, label[:, :actor.velocity_dim])
    signals = {
        "roa_true_velocity_b": actual, "roa_teacher_latent": privileged, "roa_student_latent": latent,
        "roa_teacher_action": actor.distribution.deterministic_output(teacher),
        "roa_student_action": _output(actor, torch.cat((current, predicted, latent), -1)),
    }
    if actor.use_velocity_estimation:
        signals.update(roa_teacher_velocity_b=label / scale, roa_student_velocity_b=predicted / scale)
    if include_ablations:
        signals["roa_student_true_velocity_action"] = _output(actor, torch.cat((current, label, latent), -1))
        signals["roa_student_teacher_latent_action"] = _output(actor, torch.cat((current, predicted, privileged), -1))
    return _snapshot(signals, actual)


class Diagnostics:
    def __init__(self, env, runner, options):
        self.mode = options.get("evaluation.roa_mode") or options.get("evaluation.dwaq_mode")
        self.metadata = {}
        if not self.mode:
            return
        self.kind = "roa" if "evaluation.roa_mode" in options else "dwaq"
        self.offset = (runner.alg.actor.vel_offset if self.kind == "roa" else runner.alg.velocity_offset)
        layout = critic_diagnostic_layout(env, SimpleNamespace(vel_offset=self.offset))
        self.scale = layout["base_lin_vel"].scale.tolist()
        self.heading = "base_lin_vel_heading" in env.unwrapped.observation_manager.active_terms["critic"]
        details = dict(controller=self.mode, sampling_phase="pre_action", velocity_units="m/s",
                       velocity_observation_scale=self.scale, velocity_offset=self.offset,
                       velocity_frame="base_link_origin_heading" if self.heading else "root_body")
        if self.kind == "roa":
            details["use_velocity_estimation"] = runner.alg.actor.use_velocity_estimation
        self.metadata[self.kind + "_diagnostics"] = details

    def action(self, raw, policy, obs):
        if not self.mode:
            return policy(obs), {}
        if self.heading:
            from robot_lab.tasks.manager_based.locomotion.velocity.mdp.observations import base_link_velocity_heading

            actual = base_link_velocity_heading(raw, linear_only=True)
        else:
            actual = raw.scene["robot"].data.root_lin_vel_b.torch
        if self.kind == "roa":
            data = capture_roa_diagnostics(policy, obs, actual, self.scale, include_ablations=self.mode.startswith("student_"))
        else:
            data = capture_dwaq_diagnostics(policy, obs, actual, self.scale, offset=self.offset)
        return data[f"{self.kind}_{self.mode}_action"], data
