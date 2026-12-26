# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Types shared by DWAQ tasks. Each task supplies its own model and optimization settings."""

from dataclasses import MISSING

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class RslRlActorDwaqCfg(RslRlMLPModelCfg):
    class_name: str = "robot_lab.rl.models.dwaq_actor:DwaqActor"
    frame_dim: int = MISSING
    history_length: int = MISSING
    vae_hidden_dims: list[int] = MISSING
    logvar_range: tuple[float, float] = MISSING
    latent_dim: int = MISSING
    velocity_dim: int = MISSING


@configclass
class RslRlAlgorithmDwaqCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "robot_lab.rl.algorithms.dwaq_ppo:DwaqPPO"
    vae_beta: float = MISSING
    vae_learning_rate: float = MISSING
    learning_rate_range: tuple[float, float] = MISSING
    learning_rate_factor: float = MISSING
    kl_threshold_factor: float = MISSING


@configclass
class RslRlOnPolicyRunnerDwaqCfg(RslRlOnPolicyRunnerCfg):
    actor: RslRlActorDwaqCfg = MISSING
    algorithm: RslRlAlgorithmDwaqCfg = MISSING

