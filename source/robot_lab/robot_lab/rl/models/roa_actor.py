# SPDX-License-Identifier: BSD-3-Clause
"""LW ROA teacher, history encoder and student-only deployment policy."""

import copy

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP
from rsl_rl.utils import resolve_nn_activation
from tensordict import TensorDict
from torch import nn


class StateHistoryEncoder(nn.Module):
    """Project each chronological frame, then convolve along the time axis."""

    def __init__(self, frame_dim, steps, channels, kernels, strides, latent_dim, velocity_dim, activation):
        super().__init__()
        if len(channels) != len(kernels) + 1 or len(kernels) != len(strides):
            raise ValueError("ROA needs one kernel and stride per history convolution")
        self.history_length = steps
        self.frame_dim = frame_dim
        self.projection = nn.Sequential(nn.Linear(frame_dim, channels[0]), activation)
        layers = []
        for c_in, c_out, kernel, stride in zip(channels[:-1], channels[1:], kernels, strides, strict=True):
            if not 0 < kernel <= steps or stride < 1:
                raise ValueError("Invalid ROA history kernel or stride")
            steps = (steps - kernel) // stride + 1
            layers.extend((nn.Conv1d(c_in, c_out, kernel, stride), copy.deepcopy(activation)))
        self.temporal = nn.Sequential(*layers, nn.Flatten())
        width = channels[-1] * steps
        self.latent = nn.Sequential(nn.Linear(width, latent_dim), copy.deepcopy(activation))
        self.velocity = nn.Linear(width, velocity_dim) if velocity_dim else None

    def forward(self, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # The temporal convolution alone needs a separate time axis.
        frames = history.reshape(history.size(0), self.history_length, self.frame_dim)
        features = self.temporal(self.projection(frames).transpose(1, 2))
        velocity = self.velocity(features) if self.velocity is not None else features[:, :0]
        return self.latent(features), velocity


class RoaActor(MLPModel):
    """The default forward path is always the deployable student, even when extras are present."""

    def __init__(
        self, obs, obs_groups, obs_set, output_dim, *, frame_dim, history_length, priv_encoder_dims,
        history_encoder_channels, history_kernels, history_strides, use_velocity_estimation, velocity_dim,
        vel_offset, hidden_dims, activation, distribution_cfg, obs_normalization=False,
    ):
        if obs_normalization or not priv_encoder_dims:
            raise ValueError("LW ROA requires unnormalized observations and a privileged encoder")
        if type(use_velocity_estimation) is not bool or velocity_dim != 3 or vel_offset != frame_dim:
            raise ValueError("Expected an explicit velocity switch and a body velocity after the critic frame")
        self.history_length = history_length
        self.frame_dim = frame_dim
        self.vel_offset = vel_offset
        self.use_velocity_estimation = use_velocity_estimation
        self.velocity_dim = velocity_dim if use_velocity_estimation else 0
        self.latent_dim = priv_encoder_dims[-1]
        super().__init__(
            obs, obs_groups, obs_set, output_dim, hidden_dims=hidden_dims, activation=activation,
            distribution_cfg=distribution_cfg,
        )
        self.priv_encoder = MLP(
            obs["privileged"].shape[-1], self.latent_dim, priv_encoder_dims[:-1], activation,
            last_activation=activation,
        )
        self.history_encoder = StateHistoryEncoder(
            frame_dim, history_length, history_encoder_channels, history_kernels, history_strides,
            self.latent_dim, self.velocity_dim, resolve_nn_activation(activation),
        )

    def _get_obs_dim(self, obs, obs_groups, obs_set):
        if obs_groups[obs_set] != ["policy"] or obs_groups.get("privileged") != ["privileged"]:
            raise ValueError("ROA requires separate policy and privileged groups")
        width = self.history_length * self.frame_dim
        if obs["policy"].shape[1:] != (width,):
            raise ValueError(f"Expected flat oldest-first ROA history [N, {width}]")
        if obs["privileged"].ndim != 2:
            raise ValueError("Expected current privileged parameters")
        if "privileged" in obs_groups["critic"]:
            # AMP supplies one separate privileged vector and an oldest-first motion history.
            total = obs["critic"].size(1)
            frame, remainder = divmod(total, self.history_length)
            if remainder or frame < self.frame_dim + 3:
                raise ValueError("Invalid AMP critic history")
            self.vel_offset = total - frame + self.frame_dim
        elif obs["critic"].shape[1:] != (self.vel_offset + 3 + obs["privileged"].size(1),):
            raise ValueError("Expected critic to contain current frame, linear velocity and privileged features")
        return ["policy"], self.frame_dim + self.velocity_dim + self.latent_dim

    def true_velocity(self, obs: TensorDict) -> torch.Tensor:
        return obs["critic"][:, self.vel_offset : self.vel_offset + 3]

    def get_latent(self, obs: TensorDict, masks=None, hidden_state=None) -> torch.Tensor:
        history = obs["policy"]
        latent, velocity = self.history_encoder(history)
        return torch.cat((history[:, -self.frame_dim :], velocity, latent), dim=-1)

    def teacher_output(self, obs: TensorDict, velocity: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Recompute the teacher latent, conditioning on the exact rollout velocity."""
        if velocity.shape != (len(obs), self.velocity_dim):
            raise ValueError("Invalid stored ROA velocity width")
        latent = self.priv_encoder(obs["privileged"])
        features = torch.cat((obs["policy"][:, -self.frame_dim :], velocity.detach(), latent), dim=-1)
        return self.mlp(features), latent

    def as_jit(self):
        return _StudentPolicy(self)

    def as_onnx(self, verbose=False):
        return _OnnxStudent(self)


class _StudentPolicy(nn.Module):
    def __init__(self, actor: RoaActor):
        super().__init__()
        self.history_length = actor.history_length
        self.frame_dim = actor.frame_dim
        self.history_encoder = copy.deepcopy(actor.history_encoder)
        self.mlp = copy.deepcopy(actor.mlp)
        self.output = actor.distribution.as_deterministic_output_module()

    def forward(self, flat: torch.Tensor) -> torch.Tensor:
        latent, velocity = self.history_encoder(flat)
        features = torch.cat((flat[:, -self.frame_dim :], velocity, latent), dim=-1)
        return self.output(self.mlp(features))

    @torch.jit.export
    def reset(self) -> None:
        pass


class _OnnxStudent(_StudentPolicy):
    is_recurrent = False
    input_names = ["obs"]
    output_names = ["actions"]

    def get_dummy_inputs(self):
        return (torch.zeros(1, self.history_length * self.frame_dim),)
