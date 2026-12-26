# SPDX-License-Identifier: BSD-3-Clause
"""LW Leg AMP with ROA on native RSL-RL."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg

from robot_lab.utils.wrappers.rsl_rl.rl_amp_cfg import RslRlAmpCriticCfg
from robot_lab.utils.wrappers.rsl_rl.rl_amp_roa_cfg import (
    RslRlAlgorithmAmpRoaCfg,
    RslRlOnPolicyRunnerAmpRoaCfg,
)
from robot_lab.utils.wrappers.rsl_rl.rl_roa_cfg import RslRlActorRoaCfg

from .rsl_rl_amp_cfg import AmpVelocityExperiment, LWAmpDefaults


@configclass
class LWRoughAmpRoaRunnerCfg(AmpVelocityExperiment, LWAmpDefaults, RslRlOnPolicyRunnerAmpRoaCfg):
    num_steps_per_env = 24
    max_iterations = 100000
    save_interval = 1000
    experiment_name = "LW_leg_rough_amp_roa"
    compute_final_obs = True
    use_velocity_estimation = True
    amp_discr_hidden_dims = [1024, 512]
    amp_grad_pen_batch_size = 4096
    obs_groups = {
        "actor": ["policy"], "critic": ["critic", "privileged", "terrain"], "privileged": ["privileged"],
    }

    actor = RslRlActorRoaCfg(
        frame_dim=39,
        history_length=10,
        history_encoder_channels=[30, 20, 10],
        history_kernels=[4, 2],
        history_strides=[2, 1],
        priv_encoder_dims=[64, 20],
        use_velocity_estimation=True,
        velocity_dim=3,
        vel_offset=39,
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0, std_type="scalar"),
    )
    critic = RslRlAmpCriticCfg(
        history_length=10, frame_dim=48, privileged_dim=30, terrain_dim=187,
        hidden_dims=[512, 256, 128], activation="elu", obs_normalization=False,
    )
    algorithm = RslRlAlgorithmAmpRoaCfg(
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
        priv_reg_coef_schedule=[0.0, 0.1, 2000, 3000],
        priv_reg_coef_schedule_resume=None,
        dagger_update_freq=20,
        history_learning_rate=1.0e-3,
        vel_loss_coef=1.0,
        # 依次为初始概率、最终概率、起始迭代和渐变时长。None 让教师只用真实速度。
        estimated_velocity_schedule=[0.0, 1.0, 2000, 3000],
        estimated_velocity_schedule_resume=None,
    )
    velocity_diagnostics = {
        "zero_command_epsilon": 1.0e-6,
        "low_command_xy": 0.1,
        "low_command_yaw": 0.1,
        "near_stationary_xy": 0.02,
        "near_stationary_yaw": 0.05,
        "chunk_size": 4096,
    }


@configclass
class LWFlatAmpRoaRunnerCfg(LWRoughAmpRoaRunnerCfg):
    max_iterations = 50000
    experiment_name = "LW_leg_flat_amp_roa"
    obs_groups = {"actor": ["policy"], "critic": ["critic", "privileged"], "privileged": ["privileged"]}
    critic = LWRoughAmpRoaRunnerCfg().critic.replace(terrain_dim=0)
