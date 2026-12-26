# SPDX-License-Identifier: BSD-3-Clause
"""Shared LW AMP lifecycle. The next class in the MRO owns the policy and storage."""

from __future__ import annotations

import torch
from rsl_rl.algorithms import PPO
from tensordict import TensorDict

from robot_lab.rl.amp_data import FRAME_DIM, AmpExpert
from robot_lab.rl.models.amp_discriminator import AmpDiscriminator
from robot_lab.rl.storage.amp_replay import AmpReplay


class AmpMixin:
    """Replace the task reward before PPO's single timeout correction and GAE pass."""

    frame_dim = FRAME_DIM
    expert_type = AmpExpert

    @classmethod
    def construct_algorithm(cls, obs: TensorDict, env, cfg: dict, device: str) -> AmpMixin:
        if obs["amp"].shape != (env.num_envs, cls.frame_dim):
            raise ValueError(f"LW AMP expects one {cls.frame_dim}-column motion observation per environment")
        actor_cfg = dict(cfg["actor"])
        # DWAQ always uses its own supervised VAE code. Only AMP and ROA have a switch.
        enabled = cfg.get("use_velocity_estimation", True)
        if "use_velocity_estimation" in cfg:
            actor_cfg["use_velocity_estimation"] = enabled
        alg = PPO.construct_algorithm(obs, env, {**cfg, "actor": actor_cfg}, device)
        alg.amp_cfg = {k: v for k, v in cfg.items() if k.startswith(("amp_", "disc_", "velocity_"))}
        alg.step_dt = env.unwrapped.step_dt
        reset = getattr(env.unwrapped, "amp_rsi", None)
        alg.rsi_cfg = reset.cfg if reset is not None else None
        alg.rsi_identity = reset.data.identity if reset is not None else None
        alg.discriminator = alg.expert = alg.replay = alg.disc_optimizer = None
        alg.velocity_slice = slice(alg.actor.frame_dim, alg.actor.frame_dim + 3)
        manager = getattr(env.unwrapped, "observation_manager", None)
        if manager is not None:
            policy = ["base_ang_vel", "projected_gravity", "velocity_commands", "joint_pos", "joint_vel", "actions"]
            critic = [*policy, "base_lin_vel_heading", "feet_pos_in_body"]
            if manager.active_terms["policy"] != policy or manager.active_terms["critic"] != critic:
                raise ValueError("Unexpected LW AMP observation order")
            for name, model in (("policy", alg.actor), ("critic", alg.critic)):
                group = manager.cfg[name] if isinstance(manager.cfg, dict) else getattr(manager.cfg, name)
                if not (
                    group.history_length == model.history_length and group.flatten_history_dim
                    and group.history_order == "time" and group.history_newest_first is False
                    and group.concatenate_terms and group.concatenate_dim == -1
                ):
                    raise ValueError(f"AMP {name} requires flat oldest-first history_order='time'")
            # The manager reports the full history width of each term, even when frames are interleaved.
            dims = manager.group_obs_term_dim["critic"]
            i = critic.index("base_lin_vel_heading")
            steps = alg.critic.history_length
            if dims[i] != (steps * 3,) or sum(d[-1] for d in dims[:i]) != steps * alg.velocity_slice.start:
                raise ValueError("Unexpected base_lin_vel_heading label placement")
        # The checkpoint describes the logical frames, independent of where the flattening occurs.
        alg.contract = {
            "algorithm": cls.__name__, "layout": "time_oldest_first",
            "actor": (alg.actor.history_length, alg.actor.frame_dim),
            "critic": (alg.critic.history_length, alg.critic.frame_dim),
            "terrain": alg.critic.terrain_dim, "velocity_estimation": enabled, "step_dt": alg.step_dt,
            "motion": (cfg["amp_history_length"], cls.frame_dim),
        }
        if alg.critic.privileged_dim:
            alg.contract["privileged"] = alg.critic.privileged_dim
        return alg

    @torch.inference_mode(False)
    def _init_amp(self) -> None:
        """Allocate only for rollout collection or full resume. Actor inference needs no motion data."""
        if self.discriminator is not None:
            return
        if self.is_multi_gpu:
            raise ValueError("LW AMP requires a single device until discriminator and normalizer sync are implemented")
        from robot_lab.rl.amp_rsi_data import rsi_settings

        cfg = self.amp_cfg
        if self.rsi_cfg != rsi_settings(cfg):
            raise ValueError("AMP RSI settings differ from the environment. Bind agent.amp_rsi_probability before reset.")
        self.expert = self.expert_type(cfg, self.step_dt, self.device)
        if self.rsi_identity is not None:
            if self.expert.identity["sha256"] != self.rsi_identity["source"]:
                raise ValueError("AMP and RSI reference different motion releases")
            # Bind full resumes to the reset data, preserving zero-RSI and actor-only compatibility.
            self.expert.identity["rsi"] = self.rsi_identity
        scale = self.expert.grid.scale if self.expert.conditioned else None
        self.replay = AmpReplay(
            self.storage.num_envs, cfg["amp_history_length"], self.frame_dim, cfg["amp_replay_buffer_size"], self.device,
            conditioned=self.expert.conditioned,
        )
        disc = AmpDiscriminator(cfg, self.frame_dim, self.step_dt, scale).to(self.device)
        trunk_decay, head_decay = cfg["disc_weight_decay"]
        self.disc_optimizer = torch.optim.Adam(
            [
                {"params": disc.trunk.parameters(), "weight_decay": trunk_decay},
                {"params": disc.head.parameters(), "weight_decay": head_decay},
            ],
            lr=cfg["disc_learning_rate"],
        )
        self.discriminator = disc
        self._style_paused = False

    def train_mode(self) -> None:
        super().train_mode()
        self._init_amp()
        self.discriminator.train()

    def eval_mode(self) -> None:
        super().eval_mode()
        if self.discriminator is not None:
            self.discriminator.eval()

    def act(self, obs: TensorDict) -> torch.Tensor:
        if self.discriminator is None:
            self._init_amp()
        return super().act(obs)

    def _motion_step(self, obs, dones, extras):
        ready, windows = self.replay.advance(obs["amp"], dones, extras.get("final_obs"))
        return ready, windows, None

    @torch.no_grad()
    def process_env_step(self, obs, rewards, dones, extras):
        if not self._use_style():
            # A student rollout interrupts the contiguous teacher motion stream.
            if not self._style_paused:
                self.replay.clear_history()
                self._style_paused = True
            return super().process_env_step(obs, rewards, dones, extras)
        self._style_paused = False
        ready, windows, command = self._motion_step(obs, dones, extras)
        mixed, style = self.discriminator.mix(rewards, ready, windows, command)
        info = super().process_env_step(obs, mixed, dones, extras)
        info["AMP/task_reward"] = rewards
        info["AMP/style_reward"] = torch.zeros_like(rewards).masked_scatter_(ready, style)
        info["AMP/valid_windows"] = ready.float()
        return info

    def _use_style(self) -> bool:
        return True

    def _update_policy(self):
        return super().update()

    def update(self) -> tuple[dict[str, float], dict[str, float]]:
        # Capture the branch first. ROA advances its iteration counter in the policy update.
        active = self._use_style()
        losses, stats = self._update_policy()
        if not active or not self.replay.size:
            return losses, stats
        batch_size = self.storage.num_envs * self.storage.num_transitions_per_env // self.num_mini_batches
        updates = self.num_learning_epochs * self.num_mini_batches
        totals = torch.zeros(2, device=self.device)
        for _ in range(updates):
            policy, command = self.replay.sample_batch(batch_size)
            expert = self.expert.sample(batch_size) if command is None else self.expert.sample_for_commands(command)
            loss, penalty = self.discriminator.losses(policy, expert, command)
            self.disc_optimizer.zero_grad(set_to_none=True)
            (loss + penalty).backward()
            torch.nn.utils.clip_grad_norm_(self.discriminator.parameters(), self.max_grad_norm)
            self.disc_optimizer.step()
            self.discriminator.normalizer.update(policy, expert)
            totals += torch.stack((loss.detach(), penalty.detach()))
        losses["amp"], losses["amp_grad_penalty"] = (totals / updates).tolist()
        return losses, stats

    def save(self) -> dict:
        saved = {**super().save(), "amp_contract": self.contract}
        if self.discriminator is not None:
            saved.update(
                amp_data=self.expert.identity,
                amp_discriminator_state_dict=self.discriminator.state_dict(),  # includes the frame normalizer
                amp_optimizer_state_dict=self.disc_optimizer.state_dict(),
            )
        return saved

    def get_default_load_cfg(self) -> dict:
        return {**super().get_default_load_cfg(), "amp": True}

    def load(self, loaded_dict: dict, load_cfg: dict | None = None, strict: bool = True) -> bool:
        if load_cfg is None:
            load_cfg = self.get_default_load_cfg()
        if any(load_cfg.get(key) for key in ("actor", "critic", "amp")) and loaded_dict.get("amp_contract") != self.contract:
            raise ValueError("AMP checkpoint layout, algorithm, velocity switch or environment does not match")
        if load_cfg.get("amp"):
            self._init_amp()
            if loaded_dict.get("amp_data") != self.expert.identity:
                raise ValueError("AMP checkpoint motion release or sampling settings differ from the current task")
            if "amp_discriminator_state_dict" not in loaded_dict or (
                load_cfg.get("optimizer") and "amp_optimizer_state_dict" not in loaded_dict
            ):
                raise ValueError("Incomplete AMP checkpoint")
        resume = super().load(loaded_dict, load_cfg, strict)
        if load_cfg.get("amp"):
            self.discriminator.load_state_dict(loaded_dict["amp_discriminator_state_dict"], strict=strict)
            if load_cfg.get("optimizer"):
                self.disc_optimizer.load_state_dict(loaded_dict["amp_optimizer_state_dict"])
        if self.replay is not None:
            # Never combine new simulation states with histories from another policy or episode.
            self.replay.clear()
        return resume
