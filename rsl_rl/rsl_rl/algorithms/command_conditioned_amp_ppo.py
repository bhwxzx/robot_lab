# SPDX-License-Identifier: BSD-3-Clause
"""AMP with one velocity-conditioned discriminator and locally sampled experts."""

import torch

from .amp_ppo import AMPPPO


class CommandConditionedAMPPPO(AMPPPO):
    amp_command_dim = 2
    velocity_target_slice: slice | None = None

    def configure_velocity_supervision(self, obs, history_layout):
        """Resolve the raw velocity label by name before the critic history is flattened."""
        groups = self.policy.obs_groups
        if groups["policy"] != ["policy"] or groups["critic"] != ["critic"]:
            raise ValueError("Velocity estimation requires separate policy and critic observation groups.")
        policy, critic = obs["policy"], obs["critic"]
        if policy.ndim != 3 or critic.ndim != 3 or policy.shape[:2] != critic.shape[:2]:
            raise ValueError("Velocity estimation requires aligned time-first policy and critic histories.")
        offset = 0
        for _, name, shape in history_layout["critic"].get("terms", ()):
            if name == "base_lin_vel_heading":
                if shape != (critic.shape[1], 3):
                    raise ValueError("base_lin_vel_heading must contain three components per frame.")
                self.velocity_target_slice = slice(offset, offset + 3)
                return
            offset += shape[-1]
        raise ValueError("Velocity estimation requires the named critic observation base_lin_vel_heading.")

    def _add_auxiliary_policy_loss(self, loss, obs_batch):
        if self.velocity_target_slice is None:
            return loss
        # Both histories are from before env.step(), including on a terminal transition.
        target = obs_batch["critic"][:, -1, self.velocity_target_slice].detach()
        squared_error = (self.policy.estimate_velocity(obs_batch) - target).square()
        self._velocity_error_totals[:3] += squared_error.detach().sum(dim=0)
        self._velocity_error_totals[3] += target.shape[0]
        return loss + squared_error.mean()

    def init_storage(self, training_type, num_envs, num_transitions_per_env, obs, actions_shape):
        history = self.amp_data.history_length
        if obs["amp"].shape != (num_envs, history, self.amp_data.frame_dim):
            raise ValueError("Expected oldest-first AMP observations shaped [env, history, frame].")
        if "amp_command" not in obs or obs["amp_command"].shape != (num_envs, 3):
            raise ValueError("Expected an unscaled [env, 3] base velocity in the amp_command observation group.")
        super().init_storage(training_type, num_envs, num_transitions_per_env, obs, actions_shape)
        self._step_command = torch.zeros(num_envs, self.amp_command_dim, device=self.device)
        self._command_steps = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self._episode_steps = torch.zeros_like(self._command_steps)
        self._valid_transitions = 0

    def act(self, obs, amp_obs=None):
        raw = obs["amp_command"]
        command = raw[:, (0, 2)]
        if not ((raw[:, 1] == 0) & self.amp_data.covers(command)).all():
            raise ValueError("The environment command must lie in the finite expert vx/wz grid with vy=0.")
        changed = (command != self._step_command).any(dim=1)
        self._command_steps.masked_fill_(changed, 0).add_(1)
        self._episode_steps.add_(1)
        # Isaac Lab may resample a command or reset the environment during step().
        self._step_command.copy_(command)
        return super().act(obs, amp_obs)

    def _record_amp_step(self, rewards, amp_obs, valid, dones):
        # A switch keeps the physical history intact. Only replay requires one command across both windows.
        window_steps = self.amp_data.history_length + 1
        reward_valid = valid & (self._episode_steps >= window_steps)
        replay_valid = reward_valid & (self._command_steps >= window_steps)
        reset = dones.reshape(-1).bool()
        self._episode_steps.masked_fill_(reset, 0)
        self._command_steps.masked_fill_(reset, 0)

        state = self.amp_transition.observations
        total = rewards * self.discriminator.task_reward_lerp
        reward_ids = reward_valid.nonzero(as_tuple=True)[0]
        if reward_ids.numel():
            mixed, _ = self.discriminator.predict_amp_reward(
                state[reward_ids], amp_obs[reward_ids], rewards[reward_ids],
                normalizer=self.amp_normalizer, command=self._step_command[reward_ids],
            )
            total[reward_ids] = mixed

        replay_ids = replay_valid.nonzero(as_tuple=True)[0]
        if replay_ids.numel():
            self.amp_storage.insert(state[replay_ids], amp_obs[replay_ids], self._step_command[replay_ids])
            self._valid_transitions += replay_ids.numel()
        return total

    def _amp_batches(self, count, size):
        for state, next_state, command in self.amp_storage.feed_forward_generator(count, size):
            expert = self.amp_data.sample_for_commands(command)
            # Both labels are the query, including when the chosen expert is at a neighboring grid point.
            yield (state, next_state), expert, command

    def update(self):
        transitions = self.storage.step * self.storage.num_envs
        if self.velocity_target_slice is not None:
            # Three sums of squared errors and the number of (possibly mirrored) samples.
            self._velocity_error_totals = torch.zeros(4, device=self.device)
        stats = super().update()
        if self.velocity_target_slice is not None:
            totals = self._velocity_error_totals
            if self.is_multi_gpu:
                torch.distributed.all_reduce(totals)
            mse_per_axis = totals[:3] / totals[3]
            stats["velocity/mse"] = mse_per_axis.mean().item()
            for axis, rmse in zip(("vx", "vy", "vz"), mse_per_axis.sqrt().tolist()):
                stats[f"velocity/rmse_{axis}"] = rmse
        stats["amp/valid_window_fraction"] = self._valid_transitions / transitions
        stats["amp/replay_samples"] = self.amp_storage.num_samples
        self._valid_transitions = 0
        return stats
