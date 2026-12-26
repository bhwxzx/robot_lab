# SPDX-License-Identifier: BSD-3-Clause
"""Apply commands before the environment advances the observation history."""

import torch
from isaaclab.envs.mdp.commands import UniformVelocityCommand


class ScheduledVelocity(UniformVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.schedule = torch.tensor(cfg.schedule, device=self.device, dtype=self.vel_command_b.dtype)

    def _resample_command(self, env_ids):
        # Reset happens before compute(). The observation after the last action
        # still needs a valid command even though it will never drive a step.
        step = min(self._env.common_step_counter, len(self.schedule) - 1)
        row = self.schedule[step]
        self.vel_command_b[env_ids] = row
        self.is_standing_env[env_ids] = (row == 0).all()

    def _update_command(self):
        self._resample_command(slice(None))


def install_schedule(cfg, schedule):
    if schedule:
        command = cfg.commands.base_velocity
        command.class_type = ScheduledVelocity
        command.heading_command = False
        command.ranges.heading = None
        command.resampling_time_range = (1.e9, 1.e9)
        command.schedule = [segment["command"] for segment in schedule
                            for _ in range(segment["start_step"], segment["end_step"] + 1)]


def current_command(raw, observations):
    """Locate the command using the live policy layout, including single-frame teachers."""
    manager = raw.observation_manager
    group = raw.cfg.observations.policy
    steps = group.history_length or 1
    if steps > 1 and (group.history_order not in ("time", "term") or group.history_newest_first or not group.flatten_history_dim):
        raise ValueError("expected flat oldest-first policy history")
    names = manager.active_terms["policy"]
    index = names.index("velocity_commands")
    dims = manager.group_obs_term_dim["policy"]
    width = sum(shape[0] for shape in dims[:index])
    if dims[index] != (steps * 3,):
        raise ValueError("invalid velocity command observation width")
    if group.history_order == "term":
        # Distillation and ordinary PPO flatten each term independently.
        start = width + 3 * (steps - 1)
        return observations["policy"][:, start:start + 3]
    offset = width // steps
    frame = observations["policy"].reshape(raw.num_envs, steps, -1)[:, -1]
    return frame[:, offset:offset + 3]
