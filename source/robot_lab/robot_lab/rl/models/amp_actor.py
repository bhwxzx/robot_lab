# SPDX-License-Identifier: BSD-3-Clause
"""Time-major LW Leg AMP policy and its optional velocity estimator."""

from __future__ import annotations

import copy

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP
from torch import nn


class AmpActor(MLPModel):
    """Only policy history is available to the policy, including during export."""

    def __init__(
        self, obs, obs_groups, obs_set, output_dim, *, history_length, frame_dim, use_velocity_estimation,
        velocity_estimator_hidden_dims, activation, obs_normalization=False, **kwargs,
    ):
        if obs_normalization or type(use_velocity_estimation) is not bool:
            raise ValueError("LW AMP requires raw policy history and a boolean velocity switch")
        self.history_length = history_length
        self.frame_dim = frame_dim
        self.use_velocity_estimation = use_velocity_estimation
        super().__init__(obs, obs_groups, obs_set, output_dim, activation=activation, **kwargs)
        self.estimator = MLP(self.obs_dim, 3, velocity_estimator_hidden_dims, activation) if use_velocity_estimation else None

    def _get_obs_dim(self, obs, obs_groups, obs_set):
        groups = obs_groups[obs_set]
        width = self.history_length * self.frame_dim
        if groups != ["policy"] or obs["policy"].shape[1:] != (width,):
            raise ValueError(f"Expected flat oldest-first AMP policy [N, {width}]")
        return groups, width

    def _get_latent_dim(self):
        return self.obs_dim + (3 if self.use_velocity_estimation else 0)

    def get_latent(self, obs, masks=None, hidden_state=None):
        history = obs["policy"]
        if self.estimator is None:
            return history
        return torch.cat((history, self.estimator(history).detach()), dim=-1)

    def estimate_velocity(self, obs):
        if self.estimator is None:
            raise RuntimeError("Velocity estimation is disabled")
        return self.estimator(obs["policy"])

    def as_jit(self):
        return _InferenceActor(self)

    def as_onnx(self):
        return _OnnxActor(self)


class _InferenceActor(nn.Module):
    """Deploy a flat, oldest-first history with the estimator embedded when selected."""

    def __init__(self, actor: AmpActor):
        super().__init__()
        self.input_size = actor.obs_dim
        self.estimator = copy.deepcopy(actor.estimator)
        self.mlp = copy.deepcopy(actor.mlp)
        self.output = actor.distribution.as_deterministic_output_module()

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        if self.estimator is not None:
            history = torch.cat((history, self.estimator(history)), dim=-1)
        return self.output(self.mlp(history))

    @torch.jit.export
    def reset(self) -> None:
        pass


class _OnnxActor(_InferenceActor):
    is_recurrent = False
    input_names = ["obs"]
    output_names = ["actions"]

    def get_dummy_inputs(self):
        return (torch.zeros(1, self.input_size),)
