# SPDX-License-Identifier: BSD-3-Clause
"""Condition AMP on the command that was visible when each action was chosen."""

from __future__ import annotations

import torch

from robot_lab.rl.algorithms.amp_ppo import AmpPPO
from robot_lab.rl.command_amp_data import CommandAmpExpert


class CommandAmpPPO(AmpPPO):
    frame_dim = 28
    expert_type = CommandAmpExpert

    @torch.inference_mode(False)
    def _init_amp(self):
        if self.discriminator is not None:
            return
        if self.amp_cfg["amp_rsi_probability"] != 0:
            raise NotImplementedError("Native CommandAMP RSI is pending. Set agent.amp_rsi_probability=0 explicitly.")
        super()._init_amp()
        self.step_command = torch.zeros(self.storage.num_envs, 2, device=self.device)
        self.episode_steps = torch.zeros(self.storage.num_envs, dtype=torch.long, device=self.device)
        self.command_steps = torch.zeros_like(self.episode_steps)

    @torch.no_grad()
    def act(self, obs):
        if self.discriminator is None:
            self._init_amp()
        raw = obs["amp_command"]
        if raw.shape != (self.storage.num_envs, 3) or not (raw[:, 1] == 0).all():
            raise ValueError("Expected pre-action [vx, 0, wz] commands")
        command = raw[:, (0, 2)]
        self.expert.grid.validate(command)
        changed = (self.step_command != command).any(dim=1)
        self.command_steps.masked_fill_(changed, 0).add_(1)
        self.episode_steps.add_(1)
        self.step_command.copy_(command)
        return super().act(obs)

    def _motion_step(self, obs, dones, extras):
        minimum = self.amp_cfg["amp_history_length"] + 1
        ready, windows = self.replay.advance(
            obs["amp"], dones, extras.get("final_obs"), command=self.step_command,
            reward_mask=self.episode_steps >= minimum, replay_mask=self.command_steps >= minimum,
        )
        # Resampling keeps physical history. Only episode ends reset both counters.
        self.episode_steps.masked_fill_(dones.bool(), 0)
        self.command_steps.masked_fill_(dones.bool(), 0)
        return ready, windows, self.step_command[ready]

    def load(self, loaded_dict, load_cfg=None, strict=True):
        resume = super().load(loaded_dict, load_cfg, strict)
        if self.discriminator is not None:
            self.step_command.zero_()
            self.episode_steps.zero_()
            self.command_steps.zero_()
        return resume
