# SPDX-License-Identifier: BSD-3-Clause
"""DWAQ on the RSL-RL 6.x PPO collection, GAE and checkpoint interfaces."""

from __future__ import annotations

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict
from torch.nn import functional as F

from robot_lab.rl.models.dwaq_actor import DwaqActor
from robot_lab.rl.storage.dwaq_storage import CODE, LIVE, extend_storage, record_live_mask, rollout_observations


class DwaqPPO(PPO):
    """Keep the exact behavior-policy context fixed for every PPO epoch."""

    def __init__(
        self, actor: DwaqActor, critic, storage: RolloutStorage, *, vae_beta: float,
        vae_learning_rate: float, learning_rate_range: tuple[float, float], learning_rate_factor: float,
        kl_threshold_factor: float, **kwargs,
    ):
        super().__init__(actor, critic, storage, **kwargs)
        if self.rnd or self.symmetry or self.use_mixed_precision:
            raise ValueError("LW DWAQ only implements full-precision PPO without RND or symmetry augmentation")
        self.velocity_offset = actor.frame_dim
        if getattr(critic, "privileged_dim", None):
            self.velocity_offset += (critic.history_length - 1) * critic.frame_dim
        elif critic.obs_groups != ["critic"] or critic.obs_dim < actor.frame_dim + actor.velocity_dim:
            raise ValueError("DWAQ expects critic features beginning with the policy frame and base_lin_vel")
        extend_storage(storage, actor.code_dim)
        self.vae_beta = vae_beta
        self.lr_min, self.lr_max = learning_rate_range
        self.lr_factor = learning_rate_factor
        self.kl_factor = kl_threshold_factor
        if not 0 < self.lr_min <= self.lr_max or min(self.lr_factor, self.kl_factor) <= 1:
            raise ValueError("Invalid adaptive learning rate range or factors")
        self.vae_parameters = list(actor.vae.parameters())
        vae_ids = {id(p) for p in self.vae_parameters}
        # Exclude the entire encoder and decoder from the PPO optimizer before any state is initialized.
        self.rl_parameters = []
        for group in self.optimizer.param_groups:
            group["params"] = [p for p in group["params"] if id(p) not in vae_ids]
            self.rl_parameters.extend(group["params"])
        self.vae_optimizer = torch.optim.Adam(self.vae_parameters, lr=vae_learning_rate)

    @torch.no_grad()
    def act(self, obs: TensorDict) -> torch.Tensor:
        code, _, _ = self.actor.vae.sample(obs["policy"])
        return super().act(rollout_observations(obs, code))

    def process_env_step(self, obs, rewards, dones, extras):
        record_live_mask(self.transition.observations, dones)
        return super().process_env_step(obs, rewards, dones, extras)

    def vae_losses(self, obs: TensorDict) -> dict[str, torch.Tensor]:
        """Supervise the current frame, retaining the legacy mean over the entire masked batch."""
        history = obs["policy"]
        start = self.velocity_offset
        velocity = obs["critic"][:, start : start + self.actor.velocity_dim].detach()
        live = obs[LIVE].to(history.dtype)
        # This differentiable sample belongs only to the VAE objective.
        code, mean, logvar = self.actor.vae.sample(history)
        reconstruction = self.actor.vae.decoder(code)
        velocity_loss = F.mse_loss(code[:, : self.actor.velocity_dim] * live, velocity * live)
        reconstruction_loss = F.mse_loss(reconstruction * live, history[:, -self.actor.frame_dim :].detach() * live)
        kl = -0.5 * ((1 + logvar - mean.square() - logvar.exp()).sum(-1) * live.squeeze(-1)).mean()
        return {
            "autoencoder": velocity_loss + reconstruction_loss + self.vae_beta * kl,
            "velocity_loss": velocity_loss,
            "reconstruction": reconstruction_loss,
            "latent_kl": kl,
        }

    def policy_losses(self, batch: RolloutStorage.Batch) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """Recompute p(action | current frame, recorded code) without invoking the encoder."""
        obs = batch.observations
        if CODE not in obs:
            raise ValueError("Missing sampled DWAQ code in PPO batch")
        self.actor(obs, stochastic_output=True)
        log_prob = self.actor.get_output_log_prob(batch.actions)
        with torch.no_grad():
            kl = self.actor.get_kl_divergence(batch.old_distribution_params, self.actor.output_distribution_params)
        ratio = (log_prob - batch.old_actions_log_prob.squeeze(-1)).exp()
        advantages = batch.advantages.squeeze(-1)
        if self.normalize_advantage_per_mini_batch and advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1.0e-8)
        clipped = ratio.clamp(1.0 - self.clip_param, 1.0 + self.clip_param)
        surrogate = -torch.minimum(advantages * ratio, advantages * clipped).mean()
        value = self.critic(obs)
        value_error = (value - batch.returns).square()
        if self.use_clipped_value_loss:
            clipped_value = batch.values + (value - batch.values).clamp(-self.clip_param, self.clip_param)
            value_error = torch.maximum(value_error, (clipped_value - batch.returns).square())
        return {"value": value_error.mean(), "surrogate": surrogate, "entropy": self.actor.output_entropy.mean()}, kl

    @torch.no_grad()
    def _adapt_learning_rate(self, kl: torch.Tensor) -> None:
        if self.schedule != "adaptive" or self.desired_kl is None:
            return
        mean = kl.mean()
        if self.is_multi_gpu:
            torch.distributed.all_reduce(mean)
            mean /= self.gpu_world_size
        if mean > self.desired_kl * self.kl_factor:
            self.learning_rate = max(self.lr_min, self.learning_rate / self.lr_factor)
        elif 0 < mean < self.desired_kl / self.kl_factor:
            self.learning_rate = min(self.lr_max, self.learning_rate * self.lr_factor)
        for group in self.optimizer.param_groups:
            group["lr"] = self.learning_rate

    def update(self) -> tuple[dict[str, float], dict[str, float]]:
        """Alternate PPO and VAE updates on the same native shuffled minibatches."""
        totals = {}
        for batch in self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs):
            losses, kl = self.policy_losses(batch)
            aux = self.vae_losses(batch.observations)
            self._adapt_learning_rate(kl)
            loss = losses["surrogate"] + self.value_loss_coef * losses["value"] - self.entropy_coef * losses["entropy"]
            self.optimizer.zero_grad()
            self.vae_optimizer.zero_grad()
            loss.backward()
            aux["autoencoder"].backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            torch.nn.utils.clip_grad_norm_(self.rl_parameters, self.max_grad_norm)
            torch.nn.utils.clip_grad_norm_(self.vae_parameters, self.max_grad_norm)
            self.optimizer.step()
            self.vae_optimizer.step()
            for key, value in (losses | aux).items():
                totals[key] = totals.get(key, 0.0) + value.detach()
        self.critic.update_normalization(self.storage.observations.flatten(0, 1))
        self.storage.clear()
        count = self.num_learning_epochs * self.num_mini_batches
        return {k: v.item() / count for k, v in totals.items()}, {
            "Optimizer/learning_rate": self.learning_rate,
            "Optimizer/vae_learning_rate": self.vae_optimizer.param_groups[0]["lr"],
            "Model/mean_policy_std": self.actor.output_std.mean().item(),
        }

    def save(self) -> dict:
        state = super().save()
        state["vae_optimizer_state_dict"] = self.vae_optimizer.state_dict()
        return state

    def load(self, loaded_dict: dict, load_cfg: dict | None = None, strict: bool = True) -> bool:
        if "model_state_dict" in loaded_dict and "actor_state_dict" not in loaded_dict:
            raise ValueError("Legacy DWAQ checkpoint requires a separate conversion to the RSL-RL 6.x format")
        restore_optimizer = load_cfg is None or load_cfg.get("optimizer", False)
        if restore_optimizer and "vae_optimizer_state_dict" not in loaded_dict:
            raise ValueError("Cannot resume DWAQ without the VAE optimizer state")
        restore_iteration = super().load(loaded_dict, load_cfg, strict)
        if restore_optimizer:
            self.vae_optimizer.load_state_dict(loaded_dict["vae_optimizer_state_dict"])
        return restore_iteration
