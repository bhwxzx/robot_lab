# SPDX-License-Identifier: BSD-3-Clause
"""LW AMP on the RSL-RL 6.x PPO rollout and checkpoint interfaces."""

from __future__ import annotations

import torch
from rsl_rl.algorithms import PPO
from tensordict import TensorDict

from robot_lab.rl.algorithms.amp_common import AmpMixin


class AmpPPO(AmpMixin, PPO):
    """Standard AMP, with optional joint velocity-estimator supervision."""

    def velocity_loss(self, obs: TensorDict) -> torch.Tensor:
        """Query only pre-action history, including on transitions ending in a reset."""
        current_frame = obs["critic"][:, -self.critic.frame_dim :]
        target = current_frame[:, self.velocity_slice].detach()
        return (self.actor.estimate_velocity(obs) - target).square().mean()

    def policy_losses(self, batch):
        """Same minibatch and symmetry transform for supervised velocity and the PPO objective."""
        n = len(batch.observations)
        if self.normalize_advantage_per_mini_batch and n > 1:
            batch.advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std() + 1.0e-8)
        if self.symmetry:
            self.symmetry.augment_batch(batch, n)
        self.actor(batch.observations, stochastic_output=True)
        log_prob = self.actor.get_output_log_prob(batch.actions)
        entropy = self.actor.output_entropy[:n].mean()
        with torch.no_grad():
            params = tuple(value[:n] for value in self.actor.output_distribution_params)
            kl = self.actor.get_kl_divergence(batch.old_distribution_params, params).mean()
        ratio = (log_prob - batch.old_actions_log_prob.squeeze(-1)).exp()
        clipped_ratio = ratio.clamp(1.0 - self.clip_param, 1.0 + self.clip_param)
        adv = batch.advantages.squeeze(-1)
        surrogate = -torch.minimum(adv * ratio, adv * clipped_ratio).mean()
        value = self.critic(batch.observations)
        error = (value - batch.returns).square()
        if self.use_clipped_value_loss:
            clipped = batch.values + (value - batch.values).clamp(-self.clip_param, self.clip_param)
            error = torch.maximum(error, (clipped - batch.returns).square())
        losses = dict(value=error.mean(), surrogate=surrogate, entropy=entropy, velocity=self.velocity_loss(batch.observations))
        total = surrogate + self.value_loss_coef * losses["value"] - self.entropy_coef * entropy
        total = total + self.amp_cfg["velocity_estimation_loss_coef"] * losses["velocity"]
        if self.symmetry:
            losses["symmetry"] = self.symmetry.compute_loss(self.actor, batch, n)
            if self.symmetry.use_mirror_loss:
                total = total + self.symmetry.mirror_loss_coeff * losses["symmetry"]
        return total, losses, kl

    def _update_with_velocity(self):
        """Joint PPO/estimator backward pass. The native PPO update has no auxiliary-loss callback."""
        if self.rnd or self.use_mixed_precision:
            raise ValueError("LW velocity supervision requires full precision PPO without RND")
        cfg = self.amp_cfg
        sums = {}
        for batch in self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs):
            total, terms, kl = self.policy_losses(batch)
            if self.schedule == "adaptive" and self.desired_kl is not None:
                low, high = cfg["velocity_lr_limits"]
                if kl > self.desired_kl * cfg["velocity_kl_factor"]:
                    self.learning_rate = max(low, self.learning_rate / cfg["velocity_lr_factor"])
                elif 0 < kl < self.desired_kl / cfg["velocity_kl_factor"]:
                    self.learning_rate = min(high, self.learning_rate * cfg["velocity_lr_factor"])
                for group in self.optimizer.param_groups:
                    group["lr"] = self.learning_rate
            self.optimizer.zero_grad(set_to_none=True)
            total.backward()
            for model in (self.actor, self.critic):
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.max_grad_norm)
            self.optimizer.step()
            for key, term in terms.items():
                sums[key] = sums.get(key, 0) + term.detach()
        self.storage.clear()
        count = self.num_mini_batches * self.num_learning_epochs
        stats = {
            "Optimizer/learning_rate": self.learning_rate,
            "Model/mean_policy_std": self.actor.output_std.mean().item(),
        }
        return {key: (value / count).item() for key, value in sums.items()}, stats

    def _update_policy(self):
        if self.actor.use_velocity_estimation:
            return self._update_with_velocity()
        return super()._update_policy()
