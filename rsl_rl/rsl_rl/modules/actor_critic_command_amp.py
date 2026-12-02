# SPDX-License-Identifier: BSD-3-Clause
"""CommandAMP actor with a supervised estimate of base-link linear velocity."""

import torch
from torch import nn

from rsl_rl.networks import MLP
from .actor_critic import ActorCritic


class _HistoryWithVelocity(nn.Module):
    def __init__(self, history_width: int, activation: str):
        super().__init__()
        # Isaac Lab's ONNX exporter obtains the external input width from actor[0].
        self.in_features = history_width
        self.estimator = MLP(history_width, 3, [128, 64], activation)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        velocity = self.estimator(history).detach()
        return torch.cat((history, velocity), dim=-1)


class CommandAmpVelocityActorCritic(ActorCritic):
    @staticmethod
    def _build_actor(input_dim, num_actions, hidden_dims, activation):
        return nn.Sequential(
            _HistoryWithVelocity(input_dim, activation),
            MLP(input_dim + 3, num_actions, hidden_dims, activation),
        )

    def estimate_velocity(self, obs) -> torch.Tensor:
        """Predict (vx, vy, vz) in the heading frame from the actor's observations."""
        history = self.actor_obs_normalizer(self.get_actor_obs(obs))
        return self.actor[0].estimator(history)


def command_amp_actor_name(configured_name: str, use_velocity_estimation: bool) -> str:
    """Select the actor for the final runner setting, including a preset overridden by Hydra."""
    if type(use_velocity_estimation) is not bool:
        raise ValueError("CommandAMP use_velocity_estimation must be a boolean.")
    if use_velocity_estimation:
        return CommandAmpVelocityActorCritic.__name__
    if configured_name == CommandAmpVelocityActorCritic.__name__:
        return ActorCritic.__name__
    return configured_name
