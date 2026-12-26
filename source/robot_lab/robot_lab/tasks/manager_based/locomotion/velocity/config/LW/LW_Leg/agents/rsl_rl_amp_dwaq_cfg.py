# SPDX-License-Identifier: BSD-3-Clause
"""LW Leg AMP with DWAQ on native RSL-RL."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg

from robot_lab.utils.wrappers.rsl_rl.rl_amp_cfg import RslRlAmpCriticCfg
from robot_lab.utils.wrappers.rsl_rl.rl_amp_dwaq_cfg import (
    RslRlAlgorithmAmpDwaqCfg,
    RslRlOnPolicyRunnerAmpDwaqCfg,
)
from robot_lab.utils.wrappers.rsl_rl.rl_dwaq_cfg import RslRlActorDwaqCfg

from .rsl_rl_amp_cfg import LWAmpDefaults


@configclass
class LWRoughAmpDwaqRunnerCfg(LWAmpDefaults, RslRlOnPolicyRunnerAmpDwaqCfg):
    num_steps_per_env = 24
    max_iterations = 100000
    save_interval = 1000
    experiment_name = "LW_leg_rough_amp_dwaq"
    compute_final_obs = True
    obs_groups = {
        "actor": ["policy"], "critic": ["critic", "privileged", "terrain"], "privileged": ["privileged"],
    }

    actor = RslRlActorDwaqCfg(
        frame_dim=39,
        history_length=10,
        vae_hidden_dims=[128, 64],
        logvar_range=(-10.0, 10.0),
        latent_dim=16,
        velocity_dim=3,
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(
            init_std=1.0, std_type="scalar", std_range=(1.0e-6, 1.0e3)
        ),
    )
    critic = RslRlAmpCriticCfg(
        history_length=10, frame_dim=48, privileged_dim=15, terrain_dim=187,
        hidden_dims=[512, 256, 128], activation="elu", obs_normalization=False,
    )
    algorithm = RslRlAlgorithmAmpDwaqCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        learning_rate_range=(1.0e-5, 1.0e-2),
        learning_rate_factor=1.5,
        kl_threshold_factor=2.0,
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        vae_beta=1.0,
        vae_learning_rate=1.0e-3,
    )


@configclass
class LWFlatAmpDwaqRunnerCfg(LWRoughAmpDwaqRunnerCfg):
    max_iterations = 50000
    experiment_name = "LW_leg_flat_amp_dwaq"
    obs_groups = {"actor": ["policy"], "critic": ["critic", "privileged"], "privileged": ["privileged"]}
    critic = LWRoughAmpDwaqRunnerCfg().critic.replace(terrain_dim=0)
