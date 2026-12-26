# SPDX-License-Identifier: BSD-3-Clause
"""ROA transition data travel with RSL-RL's TensorDict through every minibatch."""

import torch
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

VELOCITY = "_roa_actor_velocity"
ESTIMATED = "_roa_estimated_velocity_mask"


def extend_storage(storage: RolloutStorage, velocity_dim: int) -> None:
    obs = storage.observations
    if VELOCITY in obs or ESTIMATED in obs:
        raise ValueError("Reserved ROA keys in environment observations")
    if velocity_dim:
        obs.set(VELOCITY, obs["critic"].new_zeros(*obs.batch_size, velocity_dim))
        obs.set(ESTIMATED, torch.zeros(*obs.batch_size, 1, device=storage.device, dtype=torch.bool))


def snapshot(obs: TensorDict, velocity: torch.Tensor, mask: torch.Tensor | None) -> TensorDict:
    """The simulator is free to overwrite observation buffers during step and partial reset."""
    if VELOCITY in obs or ESTIMATED in obs:
        raise ValueError("Reserved ROA keys in environment observations")
    result = obs.clone()
    if mask is not None:
        result.set(VELOCITY, velocity.detach().clone())
        result.set(ESTIMATED, mask.clone())
    return result
