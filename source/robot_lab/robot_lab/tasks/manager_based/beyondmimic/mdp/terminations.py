from __future__ import annotations

import math

import torch
from typing import TYPE_CHECKING

import isaaclab.utils.math as math_utils

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

from isaaclab.managers import SceneEntityCfg

from robot_lab.tasks.manager_based.beyondmimic.mdp.commands import MotionCommand
from robot_lab.tasks.manager_based.beyondmimic.mdp.rewards import _get_body_indexes


def thigh_shank_ground_contact(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, threshold: float = 1.0
) -> torch.Tensor:
    """Terminate when an LW thigh/shank ground force exceeds the threshold.

    Requires the LW robot-and-plane scene: USD collision groups exclude all
    robot self-contact for these links, so their net normal force is ground
    force. The sensor history must cover every physics frame of a control step.
    Other scenes or collision-filter changes require revisiting this assumption.
    """
    if not math.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("Ground contact termination requires a finite, positive force threshold.")
    forces = env.scene[sensor_cfg.name].data.net_normal_forces_w_history.torch
    if forces.ndim != 4 or forces.shape[1] < env.cfg.decimation:
        raise RuntimeError("Ground contact termination requires a full control-step contact history.")
    contact = torch.linalg.vector_norm(forces[:, :, sensor_cfg.body_ids], dim=-1) > threshold
    return contact.flatten(start_dim=1).any(dim=1)


def bad_anchor_pos(env: ManagerBasedRLEnv, command_name: str, threshold: float) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return torch.norm(command.anchor_pos_w - command.robot_anchor_pos_w, dim=1) > threshold


def bad_anchor_pos_z_only(env: ManagerBasedRLEnv, command_name: str, threshold: float) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    return torch.abs(command.anchor_pos_w[:, -1] - command.robot_anchor_pos_w[:, -1]) > threshold


def bad_anchor_ori(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, command_name: str, threshold: float
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    gravity = command.anchor_quat_w.new_tensor(env.cfg.sim.gravity)
    gravity = torch.nn.functional.normalize(gravity, dim=0).expand_as(command.anchor_pos_w)
    motion_projected_gravity_b = math_utils.quat_apply_inverse(command.anchor_quat_w, gravity)

    robot_projected_gravity_b = math_utils.quat_apply_inverse(command.robot_anchor_quat_w, gravity)

    return (motion_projected_gravity_b[:, 2] - robot_projected_gravity_b[:, 2]).abs() > threshold


def bad_motion_body_pos(
    env: ManagerBasedRLEnv, command_name: str, threshold: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    body_indexes = _get_body_indexes(command, body_names)
    error = torch.norm(command.body_pos_relative_w[:, body_indexes] - command.robot_body_pos_w[:, body_indexes], dim=-1)
    return torch.any(error > threshold, dim=-1)


def bad_motion_body_pos_z_only(
    env: ManagerBasedRLEnv, command_name: str, threshold: float, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    body_indexes = _get_body_indexes(command, body_names)
    error = torch.abs(command.body_pos_relative_w[:, body_indexes, -1] - command.robot_body_pos_w[:, body_indexes, -1])
    return torch.any(error > threshold, dim=-1)

def motion_end(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    command = env.command_manager.get_term(command_name)
    # 给定一点余量，减去 1 确保在越界前拦截
    return command.time_steps >= (command.motion.time_step_total - 1)
