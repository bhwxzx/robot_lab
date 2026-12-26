# SPDX-License-Identifier: BSD-3-Clause
"""History encoder and policy for LW DWAQ."""

import copy

import torch
from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP
from tensordict import TensorDict
from torch import nn

from robot_lab.rl.storage.dwaq_storage import CODE


class ContextVAE(nn.Module):
    """Encode time-major history and reconstruct its last frame."""

    def __init__(self, history_length, frame_dim, hidden_dims, velocity_dim, latent_dim, activation, logvar_range):
        super().__init__()
        if logvar_range[0] >= logvar_range[1]:
            raise ValueError("Expected an increasing logvar_range")
        self.logvar_range = logvar_range
        width = hidden_dims[-1]
        self.backbone = MLP(history_length * frame_dim, width, hidden_dims[:-1], activation)
        self.velocity_mean = nn.Linear(width, velocity_dim)
        self.velocity_logvar = nn.Linear(width, velocity_dim)
        self.latent_mean = nn.Linear(width, latent_dim)
        self.latent_logvar = nn.Linear(width, latent_dim)
        self.decoder = MLP(velocity_dim + latent_dim, frame_dim, hidden_dims[::-1], activation)

    def mean_code(self, history: torch.Tensor) -> torch.Tensor:
        features = self.backbone(history)
        return torch.cat((self.velocity_mean(features), self.latent_mean(features)), dim=-1)

    def sample(self, history: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.backbone(history)
        mu = self.latent_mean(features)
        logvar = self.latent_logvar(features).clamp(*self.logvar_range)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        v = self.velocity_mean(features)
        v_logvar = self.velocity_logvar(features).clamp(*self.logvar_range)
        velocity = v + torch.randn_like(v) * (0.5 * v_logvar).exp()
        return torch.cat((velocity, z), dim=-1), mu, logvar


class DwaqActor(MLPModel):
    """A Gaussian policy conditioned on a sampled velocity and terrain code."""

    def __init__(
        self, obs, obs_groups, obs_set, output_dim, *, frame_dim, history_length, vae_hidden_dims,
        latent_dim, velocity_dim, hidden_dims, activation, distribution_cfg, logvar_range, obs_normalization=False,
    ):
        if obs_normalization:
            raise ValueError("LW DWAQ requires unnormalized context and current frame")
        if velocity_dim != 3 or not vae_hidden_dims or latent_dim <= 0:
            raise ValueError("DWAQ requires a three-axis velocity and a nonempty latent encoder")
        self.history_length = history_length
        self.frame_dim = frame_dim
        self.velocity_dim = velocity_dim
        self.code_dim = velocity_dim + latent_dim
        super().__init__(
            obs, obs_groups, obs_set, output_dim, hidden_dims=hidden_dims, activation=activation,
            distribution_cfg=distribution_cfg,
        )
        self.vae = ContextVAE(
            history_length, frame_dim, vae_hidden_dims, velocity_dim, latent_dim, activation, logvar_range
        )

    def _get_obs_dim(self, obs, obs_groups, obs_set):
        groups = obs_groups[obs_set]
        width = self.history_length * self.frame_dim
        if groups != ["policy"] or obs["policy"].shape[1:] != (width,):
            raise ValueError(f"Expected flat oldest-first DWAQ history [N, {width}]")
        return groups, self.frame_dim + self.code_dim

    def get_latent(self, obs: TensorDict, masks=None, hidden_state=None) -> torch.Tensor:
        history = obs["policy"]
        if CODE in obs:
            code = obs[CODE].detach()
        else:
            code = self.vae.mean_code(history)
        return torch.cat((code, history[:, -self.frame_dim :]), dim=-1)

    def forward(self, obs: TensorDict, masks=None, hidden_state=None, stochastic_output=False):
        if stochastic_output and CODE not in obs:
            raise ValueError("DWAQ policy sampling requires the rollout code from DwaqPPO.act")
        if not stochastic_output and CODE in obs:
            obs = obs.select("policy")
        return super().forward(obs, masks=masks, hidden_state=hidden_state, stochastic_output=stochastic_output)

    def as_jit(self):
        return _InferenceActor(self)

    def as_onnx(self, verbose=False):
        return _OnnxActor(self)


class _InferenceActor(nn.Module):
    """Deploy a time-major history flattened to [batch, history_length * frame_dim]."""

    def __init__(self, actor: DwaqActor):
        super().__init__()
        self.frame_dim = actor.frame_dim
        self.input_size = actor.history_length * actor.frame_dim
        self.backbone = copy.deepcopy(actor.vae.backbone)
        self.velocity_mean = copy.deepcopy(actor.vae.velocity_mean)
        self.latent_mean = copy.deepcopy(actor.vae.latent_mean)
        self.mlp = copy.deepcopy(actor.mlp)
        self.output = actor.distribution.as_deterministic_output_module()

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        features = self.backbone(history)
        x = torch.cat((self.velocity_mean(features), self.latent_mean(features), history[:, -self.frame_dim :]), dim=-1)
        return self.output(self.mlp(x))

    @torch.jit.export
    def reset(self) -> None:
        pass


class _OnnxActor(_InferenceActor):
    is_recurrent = False
    input_names = ["obs"]
    output_names = ["actions"]

    def get_dummy_inputs(self):
        return (torch.zeros(1, self.input_size),)
