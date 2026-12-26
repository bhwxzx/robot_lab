# SPDX-License-Identifier: BSD-3-Clause
"""Least-squares AMP discriminator with shared per-frame running statistics."""

from __future__ import annotations

import torch
from torch import nn


class FrameNormalizer(nn.Module):
    """Combine population moments for all the frames in a pair of raw window batches."""

    def __init__(self, width: int, epsilon: float, clip: float):
        super().__init__()
        self.epsilon, self.clip = epsilon, clip
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("variance", torch.ones(width))
        self.register_buffer("count", torch.tensor(epsilon, dtype=torch.float64))

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        frames = windows.reshape(-1, self.mean.numel())
        normalized = (frames - self.mean) * torch.rsqrt(self.variance + self.epsilon)
        return normalized.clamp(-self.clip, self.clip).reshape_as(windows)

    @torch.no_grad()
    def update(self, policy: torch.Tensor, expert: torch.Tensor) -> None:
        frames = torch.cat((policy, expert)).reshape(-1, self.mean.numel())
        variance, mean = torch.var_mean(frames, dim=0, correction=0)
        delta = mean - self.mean
        fraction = (len(frames) / (self.count + len(frames))).to(mean.dtype)
        self.mean.add_(fraction * delta)
        self.variance.lerp_(variance, fraction).add_(delta.square() * fraction * (1.0 - fraction))
        self.count.add_(len(frames))


class AmpDiscriminator(nn.Module):
    """Classify normalized histories, with +1 for demonstrations and -1 for the policy."""

    def __init__(self, cfg: dict, frame_dim: int, step_dt: float, command_scale=None):
        super().__init__()
        self.step_dt = step_dt
        self.reward_coef = cfg["amp_reward_coef"]
        self.task_weight = cfg["amp_task_reward_lerp"]
        self.grad_penalty = cfg["disc_grad_penalty"]
        self.penalty_batch = cfg.get("amp_grad_pen_batch_size")
        if self.penalty_batch is not None and type(self.penalty_batch) is not int:
            raise ValueError("amp_grad_pen_batch_size must be an integer or None")
        if not 0.0 <= self.task_weight <= 1.0:
            raise ValueError("amp_task_reward_lerp must be in [0, 1]")
        self.normalizer = FrameNormalizer(frame_dim, cfg["disc_normalizer_epsilon"], cfg["disc_normalizer_clip"])
        scale = None if command_scale is None else torch.tensor(command_scale, dtype=torch.float32)
        self.register_buffer("command_scale", scale)
        width = frame_dim * cfg["amp_history_length"] + (0 if scale is None else len(scale))
        dims = [width, *cfg["amp_discr_hidden_dims"]]
        layers = []
        for src, dst in zip(dims, dims[1:]):
            layers.extend([nn.Linear(src, dst), nn.ReLU()])
        self.trunk = nn.Sequential(*layers)
        self.head = nn.Linear(dims[-1], 1)

    def condition(self, normalized: torch.Tensor, command: torch.Tensor | None) -> torch.Tensor:
        if self.command_scale is None:
            if command is not None:
                raise ValueError("Unexpected velocity condition for ordinary AMP")
            return normalized
        if command is None or command.shape != (len(normalized), 2):
            raise ValueError("CommandAMP needs one pre-action vx/wz pair per window")
        return torch.cat((normalized, command.detach() / self.command_scale), dim=-1)

    def forward(self, normalized: torch.Tensor, command=None) -> torch.Tensor:
        return self.head(self.trunk(self.condition(normalized, command))).squeeze(-1)

    @torch.no_grad()
    def mix(
        self, task: torch.Tensor, ready: torch.Tensor, windows: torch.Tensor, command=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Keep the original warmup rule for each variant."""
        score = self(self.normalizer(windows), command)
        style = self.step_dt * self.reward_coef * (1.0 - 0.25 * (score - 1.0).square()).clamp_min(0.0)
        reward = task.clone() if self.command_scale is None else self.task_weight * task
        reward[ready] = torch.lerp(style, task[ready], self.task_weight)
        return reward, style

    @staticmethod
    def least_squares(policy: torch.Tensor, expert: torch.Tensor) -> torch.Tensor:
        return 0.5 * ((expert - 1).square().mean() + (policy + 1).square().mean())

    def losses(self, policy: torch.Tensor, expert: torch.Tensor, command=None) -> tuple[torch.Tensor, torch.Tensor]:
        """Penalize the expert score gradient with respect to the normalized input."""
        expert_input = self.normalizer(expert).detach().requires_grad_(True)
        expert_score = self(expert_input, command)
        policy_score = self(self.normalizer(policy), command)
        # Keep least-squares supervision on the full batch even when ROA limits the gradient penalty.
        if self.penalty_batch and 0 < self.penalty_batch < len(expert_input):
            expert_input = expert_input[:self.penalty_batch]
            expert_score_for_grad = self(expert_input)
        else:
            expert_score_for_grad = expert_score
        gradient = torch.autograd.grad(expert_score_for_grad.sum(), expert_input, create_graph=True)[0]
        penalty = self.grad_penalty * gradient.square().sum(dim=1).mean()
        return self.least_squares(policy_score, expert_score), penalty
