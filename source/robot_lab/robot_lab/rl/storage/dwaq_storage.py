# SPDX-License-Identifier: BSD-3-Clause
"""Keep DWAQ samples in the same TensorDict as the observations shuffled by RSL-RL."""

import torch
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict

CODE = "dwaq_code"
LIVE = "dwaq_live"


def extend_storage(storage: RolloutStorage, code_dim: int) -> None:
    """Add per-transition fields before the first collection, retaining native GAE and batching."""
    obs = storage.observations
    if CODE in obs or LIVE in obs:
        raise ValueError("DWAQ rollout fields collide with environment observation names")
    obs.set(CODE, torch.zeros(*obs.batch_size, code_dim, device=storage.device))
    obs.set(LIVE, torch.zeros(*obs.batch_size, 1, dtype=torch.bool, device=storage.device))


def rollout_observations(obs: TensorDict, code: torch.Tensor) -> TensorDict:
    """Snapshot the pre-step observation even if the environment reuses its buffers."""
    if CODE in obs or LIVE in obs:
        raise ValueError("Unexpected DWAQ rollout fields in environment observations")
    return obs.clone().set(CODE, code.detach())


def record_live_mask(obs: TensorDict, dones: torch.Tensor) -> None:
    """Mask the transition ending the episode, including a timeout, for VAE supervision."""
    obs.set(LIVE, ~dones.reshape(-1, 1).bool())
