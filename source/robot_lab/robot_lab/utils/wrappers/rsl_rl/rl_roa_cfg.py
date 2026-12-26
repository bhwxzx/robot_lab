# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""ROA interfaces for RSL-RL 6.x. Each task owns its numerical configuration."""

from dataclasses import MISSING

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class RslRlActorRoaCfg(RslRlMLPModelCfg):
    class_name: str = "robot_lab.rl.models.roa_actor:RoaActor"
    frame_dim: int = MISSING
    history_length: int = MISSING
    priv_encoder_dims: list[int] = MISSING
    history_encoder_channels: list[int] = MISSING
    history_kernels: list[int] = MISSING
    history_strides: list[int] = MISSING
    use_velocity_estimation: bool = MISSING
    velocity_dim: int = MISSING
    vel_offset: int = MISSING


@configclass
class RslRlAlgorithmRoaCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "robot_lab.rl.algorithms.roa_ppo:RoaPPO"
    priv_reg_coef_schedule: list[float] = MISSING
    priv_reg_coef_schedule_resume: list[float] | None = MISSING
    estimated_velocity_schedule: list[float] | None = MISSING
    estimated_velocity_schedule_resume: list[float] | None = MISSING
    dagger_update_freq: int = MISSING
    history_learning_rate: float = MISSING
    vel_loss_coef: float = MISSING
    learning_rate_range: tuple[float, float] = MISSING
    learning_rate_factor: float = MISSING
    kl_threshold_factor: float = MISSING


@configclass
class RslRlOnPolicyRunnerRoaCfg(RslRlOnPolicyRunnerCfg):
    class_name: str = "robot_lab.rl.runners.roa_runner:RoaRunner"
    actor: RslRlActorRoaCfg = MISSING
    algorithm: RslRlAlgorithmRoaCfg = MISSING
    velocity_diagnostics: dict | None = MISSING
