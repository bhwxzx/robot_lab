# SPDX-License-Identifier: BSD-3-Clause
"""Alternating privileged PPO and history distillation on the RSL-RL 6.x interface."""

from math import isfinite
from numbers import Real

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.storage import RolloutStorage
from tensordict import TensorDict
from torch.nn import functional as F

from robot_lab.rl.models.roa_actor import RoaActor
from robot_lab.rl.storage.roa_storage import ESTIMATED, VELOCITY, extend_storage, snapshot
from robot_lab.rl.velocity_diagnostics import collect_velocity_diagnostics


def validate_schedule(values, *, probability=False):
    if probability and values is None:
        return None
    if not isinstance(values, (list, tuple)) or len(values) != 4:
        raise ValueError("Expected [initial, final, start, duration]")
    if any(isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) for v in values):
        raise ValueError("Schedule entries must be finite numbers")
    initial, final, start, duration = values
    if min(initial, final, start) < 0 or duration <= 0 or int(start) != start or int(duration) != duration:
        raise ValueError("Expected non-negative values, an integer start and a positive integer duration")
    if probability and max(initial, final) > 1:
        raise ValueError("Velocity probabilities must lie in [0, 1]")
    return list(values)


def scheduled_value(schedule, counter):
    if schedule is None:
        return 0.0
    initial, final, start, duration = schedule
    fraction = min(max((counter - start) / duration, 0.0), 1.0)
    return initial + fraction * (final - initial)


class RoaPPO(PPO):
    """A counter selects one controller and one optimizer for an entire rollout."""

    def __init__(
        self, actor: RoaActor, critic, storage: RolloutStorage, *, priv_reg_coef_schedule,
        priv_reg_coef_schedule_resume, estimated_velocity_schedule, estimated_velocity_schedule_resume,
        dagger_update_freq, history_learning_rate, vel_loss_coef, learning_rate_range, learning_rate_factor,
        kl_threshold_factor, **kwargs,
    ):
        super().__init__(actor, critic, storage, **kwargs)
        dedicated = critic.obs_groups == ["critic"] or getattr(critic, "privileged_dim", None)
        if self.rnd or self.use_mixed_precision or not dedicated or critic.obs_normalization:
            raise ValueError("LW ROA requires a dedicated unnormalized critic, full precision and no RND")
        if type(dagger_update_freq) is not int or dagger_update_freq <= 0:
            raise ValueError("dagger_update_freq must be a positive integer")
        if history_learning_rate <= 0 or vel_loss_coef < 0:
            raise ValueError("Invalid history learning rate or velocity loss weight")
        if self.symmetry and not (
            self.symmetry.use_data_augmentation
            and getattr(self.symmetry.data_augmentation_func, "supports_roa_velocity_curriculum", False)
        ):
            raise ValueError("ROA symmetry must transform the recorded velocity and mask")
        self.counter = 0
        self.dagger_update_freq = dagger_update_freq
        self.vel_loss_coef = vel_loss_coef
        self.priv_reg_coef_schedule = validate_schedule(priv_reg_coef_schedule)
        self.priv_resume = None if priv_reg_coef_schedule_resume is None else validate_schedule(
            priv_reg_coef_schedule_resume
        )
        course = validate_schedule(estimated_velocity_schedule, probability=True)
        self.estimated_velocity_schedule = course if actor.use_velocity_estimation else None
        self.velocity_resume = validate_schedule(estimated_velocity_schedule_resume, probability=True)
        self.diagnostics = None
        self.lr_min, self.lr_max = learning_rate_range
        self.lr_factor = learning_rate_factor
        self.kl_factor = kl_threshold_factor
        if not 0 < self.lr_min <= self.lr_max or min(self.lr_factor, self.kl_factor) <= 1:
            raise ValueError("Invalid adaptive learning rate range or factors")
        extend_storage(storage, actor.velocity_dim)
        self.history_parameters = list(actor.history_encoder.parameters())
        excluded = {id(p) for p in self.history_parameters}
        self.rl_parameters = []
        for group in self.optimizer.param_groups:
            group["params"] = [p for p in group["params"] if id(p) not in excluded]
            self.rl_parameters.extend(group["params"])
        self.history_optimizer = torch.optim.Adam(self.history_parameters, lr=history_learning_rate)

    @property
    def student_rollout(self) -> bool:
        return self.counter % self.dagger_update_freq == 0

    @property
    def estimated_probability(self) -> float:
        if not self.actor.use_velocity_estimation:
            return 0.0
        return 1.0 if self.student_rollout else scheduled_value(self.estimated_velocity_schedule, self.counter)

    @property
    def priv_reg_coef(self) -> float:
        return scheduled_value(self.priv_reg_coef_schedule, self.counter)

    def _teacher_velocity(self, obs):
        if not self.actor.use_velocity_estimation:
            return obs["policy"][:, :0], None
        actual = self.actor.true_velocity(obs)
        p = self.estimated_probability
        if p == 0:
            return actual, torch.zeros_like(actual[:, :1], dtype=torch.bool)
        _, estimate = self.actor.history_encoder(obs["policy"])
        if p == 1:
            return estimate, torch.ones_like(estimate[:, :1], dtype=torch.bool)
        mask = torch.rand_like(actual[:, :1]) < p
        return torch.where(mask, estimate, actual), mask

    @torch.no_grad()
    def act(self, obs: TensorDict) -> torch.Tensor:
        if self.student_rollout:
            latent, velocity = self.actor.history_encoder(obs["policy"])
            mask = torch.ones_like(velocity[:, :1], dtype=torch.bool) if self.actor.use_velocity_estimation else None
            mean = self.actor.mlp(torch.cat((obs["policy"][:, -self.actor.frame_dim :], velocity, latent), dim=-1))
        else:
            velocity, mask = self._teacher_velocity(obs)
            mean, _ = self.actor.teacher_output(obs, velocity)
        self.actor.distribution.update(mean)
        self.transition.observations = snapshot(obs, velocity, mask)
        self.transition.actions = self.actor.distribution.sample()
        self.transition.values = self.critic(obs)
        self.transition.actions_log_prob = self.actor.get_output_log_prob(self.transition.actions)
        self.transition.distribution_params = tuple(p.detach() for p in self.actor.output_distribution_params)
        return self.transition.actions

    def teacher_losses(self, batch: RolloutStorage.Batch):
        """Use the teacher on both halves of a mirrored batch. Only original samples enter KL and entropy."""
        count = len(batch.observations)
        if self.normalize_advantage_per_mini_batch and count > 1:
            advantages = batch.advantages
            batch.advantages = (advantages - advantages.mean()) / (advantages.std() + 1.0e-8)
        if self.symmetry:
            self.symmetry.augment_batch(batch, count)
        obs = batch.observations
        velocity = obs[VELOCITY] if self.actor.use_velocity_estimation else obs["policy"][:, :0]
        mean, privileged = self.actor.teacher_output(obs, velocity)
        self.actor.distribution.update(mean)
        log_prob = self.actor.get_output_log_prob(batch.actions)
        with torch.no_grad():
            history, _ = self.actor.history_encoder(obs["policy"])
            params = tuple(p[:count] for p in self.actor.output_distribution_params)
            kl = self.actor.get_kl_divergence(batch.old_distribution_params, params)
        ratio = (log_prob - batch.old_actions_log_prob.squeeze(-1)).exp()
        clipped = ratio.clamp(1.0 - self.clip_param, 1.0 + self.clip_param)
        advantages = batch.advantages.squeeze(-1)
        value = self.critic(obs)
        error = (value - batch.returns).square()
        if self.use_clipped_value_loss:
            clipped_value = batch.values + (value - batch.values).clamp(-self.clip_param, self.clip_param)
            error = torch.maximum(error, (clipped_value - batch.returns).square())
        losses = {
            "value": error.mean(),
            "surrogate": -torch.minimum(advantages * ratio, advantages * clipped).mean(),
            "entropy": self.actor.output_entropy[:count].mean(),
            "priv_reg": (privileged - history).norm(dim=-1).mean(),
        }
        if self.symmetry:
            _, target = self.symmetry.data_augmentation_func(
                env=self.symmetry.env, obs=None, actions=mean[:count].detach(),
            )
            losses["symmetry"] = F.mse_loss(mean[count:], target[count:])
        return losses, kl

    def student_losses(self, obs: TensorDict):
        with torch.no_grad():
            privileged = self.actor.priv_encoder(obs["privileged"])
        latent, velocity = self.actor.history_encoder(obs["policy"])
        losses = {"hist_latent": (latent - privileged).norm(dim=-1).mean()}
        if self.actor.use_velocity_estimation:
            losses["vel_loss"] = F.mse_loss(velocity, self.actor.true_velocity(obs).detach())
        return losses

    @torch.no_grad()
    def rollout_stats(self):
        """Velocity diagnostics count unaugmented pre-action samples exactly once."""
        stats = {
            "ROA/student": float(self.student_rollout),
            "ROA/priv_reg_coef": self.priv_reg_coef,
            "Optimizer/history_learning_rate": self.history_optimizer.param_groups[0]["lr"],
        }
        if self.actor.use_velocity_estimation:
            mask = self.storage.observations[ESTIMATED][: self.storage.step]
            counts = torch.stack((mask.sum(), mask.new_tensor(mask.numel(), dtype=torch.long)))
            if self.is_multi_gpu:
                torch.distributed.all_reduce(counts)
            estimated, count = counts.tolist()
            stats["VelocityCurriculum/probability"] = self.estimated_probability
            stats["VelocityCurriculum/sample_count"] = count
            stats["VelocityCurriculum/estimated_sample_count"] = estimated
            if count:
                stats["VelocityCurriculum/estimated_fraction"] = estimated / count
            if self.diagnostics:
                report = collect_velocity_diagnostics(
                    self.actor, self.storage, *self.diagnostics, distributed=self.is_multi_gpu,
                )
                controller = "student" if self.student_rollout else "teacher"
                stats.update({f"VelocityDiagnostics/{controller}/{k}": v for k, v in report.items()})
        return stats

    @torch.no_grad()
    def _adapt_learning_rate(self, kl):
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
        stats = self.rollout_stats()
        totals = {}
        student = self.student_rollout
        parameters = self.history_parameters if student else self.rl_parameters
        optimizer = self.history_optimizer if student else self.optimizer
        for batch in self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs):
            if student:
                losses = self.student_losses(batch.observations)
                objective = losses["hist_latent"]
                if self.actor.use_velocity_estimation:
                    objective = objective + self.vel_loss_coef * losses["vel_loss"]
            else:
                losses, kl = self.teacher_losses(batch)
                self._adapt_learning_rate(kl)
                objective = (
                    losses["surrogate"] + self.value_loss_coef * losses["value"]
                    - self.entropy_coef * losses["entropy"] + self.priv_reg_coef * losses["priv_reg"]
                )
                if self.symmetry and self.symmetry.use_mirror_loss:
                    objective = objective + self.symmetry.mirror_loss_coeff * losses["symmetry"]
            self.optimizer.zero_grad(set_to_none=True)
            self.history_optimizer.zero_grad(set_to_none=True)
            objective.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            torch.nn.utils.clip_grad_norm_(parameters, self.max_grad_norm)
            optimizer.step()
            for key, value in losses.items():
                totals[key] = totals.get(key, 0.0) + value.detach()
        self.storage.clear()
        self.counter += 1
        stats["Optimizer/learning_rate"] = self.learning_rate
        stats["Model/mean_policy_std"] = self.actor.output_std.mean().item()
        count = self.num_learning_epochs * self.num_mini_batches
        return {k: v.item() / count for k, v in totals.items()}, stats

    def save(self) -> dict:
        return {
            **super().save(),
            "hist_encoder_optimizer_state_dict": self.history_optimizer.state_dict(),
            "algorithm_counter": self.counter,
            "next_iteration": self.counter,
            "priv_reg_coef_schedule": self.priv_reg_coef_schedule,
            "estimated_velocity_schedule": self.estimated_velocity_schedule,
            "use_velocity_estimation": self.actor.use_velocity_estimation,
            "dagger_update_freq": self.dagger_update_freq,
        }

    def load(self, loaded_dict: dict, load_cfg: dict | None = None, strict: bool = True) -> bool:
        if "model_state_dict" in loaded_dict and "actor_state_dict" not in loaded_dict:
            raise ValueError("Legacy ROA checkpoint requires separate conversion to RSL-RL 6.x")
        enabled = self.actor.use_velocity_estimation
        if loaded_dict.get("use_velocity_estimation", enabled) != enabled:
            raise ValueError("ROA velocity architecture mismatch")
        cfg = self.get_default_load_cfg() if load_cfg is None else load_cfg
        if cfg.get("optimizer") and "hist_encoder_optimizer_state_dict" not in loaded_dict:
            raise ValueError("Missing ROA history optimizer state")
        if cfg.get("iteration"):
            counter = loaded_dict.get("algorithm_counter")
            if type(counter) is not int or counter < 0 or loaded_dict.get("next_iteration") != counter:
                raise ValueError("Inconsistent ROA next iteration")
            if loaded_dict.get("dagger_update_freq") != self.dagger_update_freq:
                raise ValueError("ROA DAgger frequency changed on resume")
            priv = validate_schedule(self.priv_resume or loaded_dict["priv_reg_coef_schedule"])
            course = validate_schedule(
                self.velocity_resume or loaded_dict["estimated_velocity_schedule"], probability=True,
            )
        restore_iteration = super().load(loaded_dict, cfg, strict)
        if cfg.get("optimizer"):
            self.history_optimizer.load_state_dict(loaded_dict["hist_encoder_optimizer_state_dict"])
        if restore_iteration:
            self.counter = counter
            self.priv_reg_coef_schedule = priv
            self.estimated_velocity_schedule = course if self.actor.use_velocity_estimation else None
        return restore_iteration
