# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import torch
from typing import TYPE_CHECKING, Literal

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs.mdp.events import reset_root_state_uniform as _ResetRootStateUniform
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg

from robot_lab.assets.LW import lw_rated_joint_speeds, reset_lw_actuator_delays

from .utils import is_env_assigned_to_terrain

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def _randomize_prop_by_op(
    data: torch.Tensor,
    distribution_parameters: tuple[float | torch.Tensor, float | torch.Tensor],
    dim_0_ids: torch.Tensor | None,
    dim_1_ids: torch.Tensor | slice,
    operation: Literal["add", "scale", "abs"],
    distribution: Literal["uniform", "log_uniform", "gaussian"],
) -> torch.Tensor:
    """Perform data randomization based on the given operation and distribution.

    Args:
        data: The data tensor to be randomized. Shape is (dim_0, dim_1).
        distribution_parameters: The parameters for the distribution to sample values from.
        dim_0_ids: The indices of the first dimension to randomize.
        dim_1_ids: The indices of the second dimension to randomize.
        operation: The operation to perform on the data. Options: 'add', 'scale', 'abs'.
        distribution: The distribution to sample the random values from. Options: 'uniform', 'log_uniform'.

    Returns:
        The data tensor after randomization. Shape is (dim_0, dim_1).

    Raises:
        NotImplementedError: If the operation or distribution is not supported.
    """
    # resolve shape
    # -- dim 0
    if dim_0_ids is None:
        n_dim_0 = data.shape[0]
        dim_0_ids = slice(None)
    else:
        n_dim_0 = len(dim_0_ids)
        if not isinstance(dim_1_ids, slice):
            dim_0_ids = dim_0_ids[:, None]
    # -- dim 1
    if isinstance(dim_1_ids, slice):
        n_dim_1 = data.shape[1]
    else:
        n_dim_1 = len(dim_1_ids)

    # resolve the distribution
    if distribution == "uniform":
        dist_fn = math_utils.sample_uniform
    elif distribution == "log_uniform":
        dist_fn = math_utils.sample_log_uniform
    elif distribution == "gaussian":
        dist_fn = math_utils.sample_gaussian
    else:
        raise NotImplementedError(
            f"Unknown distribution: '{distribution}' for joint properties randomization."
            " Please use 'uniform', 'log_uniform', 'gaussian'."
        )
    # perform the operation
    if operation == "add":
        data[dim_0_ids, dim_1_ids] += dist_fn(*distribution_parameters, (n_dim_0, n_dim_1), device=data.device)
    elif operation == "scale":
        data[dim_0_ids, dim_1_ids] *= dist_fn(*distribution_parameters, (n_dim_0, n_dim_1), device=data.device)
    elif operation == "abs":
        data[dim_0_ids, dim_1_ids] = dist_fn(*distribution_parameters, (n_dim_0, n_dim_1), device=data.device)
    else:
        raise NotImplementedError(
            f"Unknown operation: '{operation}' for property randomization. Please use 'add', 'scale', or 'abs'."
        )
    return data


def randomize_lw_actuator_delays(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice | None,
    strategy: Literal["random", "fixed", "off"],
    fixed_steps: dict[str, int],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Run after native actuator state reset, independently of gain randomization."""
    reset_lw_actuator_delays(env.scene[asset_cfg.name], env_ids, strategy=strategy, fixed_steps=fixed_steps)


class reset_lw_joints_by_offset(ManagerTermBase):
    """Apply the usual position and velocity offsets with LW rated speed bounds."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        self.speeds = torch.tensor(lw_rated_joint_speeds(self.robot.cfg), device=env.device)

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | slice,
        position_range: tuple[float, float],
        velocity_range: tuple[float, float],
    ) -> None:
        data = self.robot.data
        pos = data.default_joint_pos.torch[env_ids]
        vel = data.default_joint_vel.torch[env_ids]
        limits = data.soft_joint_pos_limits.torch[env_ids]
        pos = pos + math_utils.sample_uniform(*position_range, pos.shape, env.device)
        vel = vel + math_utils.sample_uniform(*velocity_range, vel.shape, env.device)
        self.robot.write_joint_position_to_sim_index(
            position=pos.clamp(limits[..., 0], limits[..., 1]), env_ids=env_ids
        )
        self.robot.write_joint_velocity_to_sim_index(velocity=vel.clamp(-self.speeds, self.speeds), env_ids=env_ids)


class reset_root_state_uniform(_ResetRootStateUniform):
    """Use the native root reset except on pits, where the nominal pose is required."""

    def __call__(
        self,
        env: ManagerBasedEnv,
        env_ids: torch.Tensor | slice,
        pose_range: dict[str, tuple[float, float]],
        velocity_range: dict[str, tuple[float, float]],
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> None:
        generator = env.scene.terrain.cfg.terrain_generator
        if generator is not None and "pits" in generator.sub_terrains:
            if isinstance(env_ids, slice):
                env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
            mask = is_env_assigned_to_terrain(env, "pits")[env_ids]
            pits, env_ids = env_ids[mask], env_ids[~mask]
            if len(pits):
                asset = env.scene[asset_cfg.name]
                pose = asset.data.default_root_pose.torch[pits].clone()
                pose[:, :3] += env.scene.env_origins[pits]
                asset.write_root_pose_to_sim_index(root_pose=pose, env_ids=pits)
                asset.write_root_velocity_to_sim_index(
                    root_velocity=pose.new_zeros((len(pits), 6)), env_ids=pits
                )
            if not len(env_ids):
                return
        super().__call__(env, env_ids, pose_range, velocity_range, asset_cfg)


def apply_external_force_torque_stochastic(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    force_range: dict[str, tuple[float, float]],
    torque_range: dict[str, tuple[float, float]],
    probability: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """Randomize the external forces and torques applied to the bodies.

    This function creates a set of random forces and torques sampled from the given ranges. The number of forces
    and torques is equal to the number of bodies times the number of environments. The forces and torques are
    applied to the bodies by calling ``asset.set_external_force_and_torque``. The forces and torques are only
    applied when ``asset.write_data_to_sim()`` is called in the environment.
    """
    # extract the used quantities (to enable type-hinting)
    asset: RigidObject | Articulation = env.scene[asset_cfg.name]
    # clear the existing forces and torques
    asset._external_force_b *= 0
    asset._external_torque_b *= 0

    # resolve environment ids
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)

    random_values = torch.rand(env_ids.shape, device=env_ids.device)
    mask = random_values < probability
    masked_env_ids = env_ids[mask]

    if len(masked_env_ids) == 0:
        return

    # resolve number of bodies
    num_bodies = len(asset_cfg.body_ids) if isinstance(asset_cfg.body_ids, list) else asset.num_bodies

    # sample random forces and torques
    size = (len(masked_env_ids), num_bodies, 3)
    force_range_list = [force_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z"]]
    force_range = torch.tensor(force_range_list, device=asset.device)
    forces = math_utils.sample_uniform(force_range[:, 0], force_range[:, 1], size, asset.device)
    torque_range_list = [torque_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z"]]
    torque_range = torch.tensor(torque_range_list, device=asset.device)
    torques = math_utils.sample_uniform(torque_range[:, 0], torque_range[:, 1], size, asset.device)
    # set the forces and torques into the buffers
    # note: these are only applied when you call: `asset.write_data_to_sim()`
    asset.set_external_force_and_torque(forces, torques, env_ids=masked_env_ids, body_ids=asset_cfg.body_ids)


def randomize_joint_default_pos(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | slice | None,
    asset_cfg: SceneEntityCfg,
    pos_distribution_params: tuple[float, float] | None = None,
    operation: Literal["add", "scale", "abs"] = "abs",
    distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
):
    """
    Randomize the joint default positions which may be different from URDF due to calibration errors.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]

    defaults = asset.data.default_joint_pos.torch
    if not hasattr(asset.data, "default_joint_pos_nominal"):
        asset.data.default_joint_pos_nominal = defaults[0].clone()
    if pos_distribution_params is None:
        return
    if env_ids is None:
        env_ids = slice(None)
    if isinstance(env_ids, slice):
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)[env_ids]
    # JointPositionAction.reset refreshes offsets from these defaults after events.
    _randomize_prop_by_op(
        defaults, pos_distribution_params, env_ids, asset_cfg.joint_ids, operation=operation, distribution=distribution
    )
