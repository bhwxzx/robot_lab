# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from dataclasses import MISSING

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class RslRlAmpActorCfg(RslRlMLPModelCfg):
    class_name: str = "robot_lab.rl.models.amp_actor:AmpActor"
    history_length: int = MISSING
    frame_dim: int = MISSING
    velocity_estimator_hidden_dims: list[int] = MISSING


@configclass
class RslRlAmpCriticCfg(RslRlMLPModelCfg):
    class_name: str = "robot_lab.rl.models.amp_critic:AmpCritic"
    history_length: int = MISSING
    frame_dim: int = MISSING
    terrain_dim: int = MISSING
    privileged_dim: int | None = None


@configclass
class RslRlAlgorithmAmpCfg(RslRlPpoAlgorithmCfg):
    """PPO with an independent motion discriminator."""

    class_name: str = "robot_lab.rl.algorithms.amp_ppo:AmpPPO"


@configclass
class RslRlAmpBaseRunnerCfg(RslRlOnPolicyRunnerCfg):
    """Common AMP data and discriminator settings, independent of the policy encoder."""

    critic: RslRlAmpCriticCfg = MISSING
    amp_dataset_version: str = MISSING
    amp_motion_files: list[str] = MISSING
    amp_stand_threshold: float = MISSING
    amp_rsi_probability: float = MISSING
    amp_rsi_dataset_version: str = MISSING
    amp_rsi_path: str = MISSING
    amp_rsi_phase_balanced_sampling: bool = MISSING
    amp_rsi_cruise_only: bool = MISSING
    amp_rsi_ground_clearance: float = MISSING
    amp_rsi_max_support_gap: float = MISSING
    amp_rsi_max_resample_attempts: int = MISSING
    amp_rsi_terrain_step_threshold: float = MISSING
    amp_history_length: int = MISSING
    amp_phase_balanced_sampling: bool = MISSING
    amp_num_preload_transitions: int = MISSING
    amp_replay_buffer_size: int = MISSING
    amp_discr_hidden_dims: list[int] = MISSING
    amp_reward_coef: float = MISSING
    amp_task_reward_lerp: float = MISSING
    disc_learning_rate: float = MISSING
    disc_weight_decay: tuple[float, float] = MISSING
    disc_grad_penalty: float = MISSING
    disc_normalizer_epsilon: float = MISSING
    disc_normalizer_clip: float = MISSING


@configclass
class RslRlOnPolicyRunnerAmpCfg(RslRlAmpBaseRunnerCfg):
    """Motion data, discriminator and reward options supplied by each AMP task."""

    actor: RslRlAmpActorCfg = MISSING
    algorithm: RslRlAlgorithmAmpCfg = MISSING
    use_velocity_estimation: bool = MISSING
    velocity_estimation_loss_coef: float = MISSING
    velocity_lr_limits: tuple[float, float] = MISSING
    velocity_lr_factor: float = MISSING
    velocity_kl_factor: float = MISSING
