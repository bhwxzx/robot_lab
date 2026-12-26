# SPDX-License-Identifier: BSD-3-Clause
"""LW AMP critic with a history of movement and a single optional terrain scan."""

from __future__ import annotations

import torch
from rsl_rl.models import MLPModel


class AmpCritic(MLPModel):
    """Append the current scan once, after the environment has packed the motion history."""

    def __init__(
        self, obs, obs_groups, obs_set, output_dim, *, history_length, frame_dim, terrain_dim,
        privileged_dim=None, obs_normalization=False, **kwargs,
    ):
        if obs_normalization:
            raise ValueError("LW AMP uses unnormalized critic inputs")
        self.history_length = history_length
        self.frame_dim = frame_dim
        self.terrain_dim = terrain_dim
        self.privileged_dim = privileged_dim
        super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)

    def _get_obs_dim(self, obs, obs_groups, obs_set):
        groups = obs_groups[obs_set]
        expected = ["critic"]
        if self.privileged_dim is not None:
            if obs["privileged"].shape[1:] != (self.privileged_dim,):
                raise ValueError("Unexpected AMP privileged observation width")
            expected.append("privileged")
        if self.terrain_dim:
            expected.append("terrain")
        width = self.history_length * self.frame_dim
        if groups != expected or obs["critic"].shape[1:] != (width,):
            raise ValueError(f"Expected flat oldest-first AMP critic [N, {width}] and groups {expected}")
        if self.terrain_dim and obs["terrain"].shape[1:] != (self.terrain_dim,):
            raise ValueError("Rough AMP requires exactly one terrain scan")
        return groups, width + (self.privileged_dim or 0) + self.terrain_dim

    def get_latent(self, obs, masks=None, hidden_state=None):
        if len(self.obs_groups) == 1:
            return obs["critic"]
        return torch.cat([obs[group] for group in self.obs_groups], dim=-1)
