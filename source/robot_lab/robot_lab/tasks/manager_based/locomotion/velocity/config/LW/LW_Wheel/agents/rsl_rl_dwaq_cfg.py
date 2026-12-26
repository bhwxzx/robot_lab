# SPDX-License-Identifier: BSD-3-Clause
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg

from robot_lab.utils.wrappers.rsl_rl.rl_dwaq_cfg import (
    RslRlActorDwaqCfg,
    RslRlAlgorithmDwaqCfg,
    RslRlOnPolicyRunnerDwaqCfg,
)


@configclass
class LWRoughDwaqRunnerCfg(RslRlOnPolicyRunnerDwaqCfg):
    num_steps_per_env = 24
    max_iterations = 50000
    save_interval = 1000
    experiment_name = "LW_wheel_rough_dwaq"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}

    actor = RslRlActorDwaqCfg(
        frame_dim=39,
        history_length=5,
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
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=False)
    algorithm = RslRlAlgorithmDwaqCfg(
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
class LWFlatDwaqRunnerCfg(LWRoughDwaqRunnerCfg):
    experiment_name = "LW_wheel_flat_dwaq"
