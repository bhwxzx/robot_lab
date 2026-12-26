# SPDX-License-Identifier: BSD-3-Clause
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlSymmetryCfg

from robot_lab.utils.wrappers.rsl_rl.rl_roa_cfg import (
    RslRlActorRoaCfg,
    RslRlAlgorithmRoaCfg,
    RslRlOnPolicyRunnerRoaCfg,
)


@configclass
class LWRoughRoaRunnerCfg(RslRlOnPolicyRunnerRoaCfg):
    num_steps_per_env = 24
    max_iterations = 100000
    save_interval = 1000
    experiment_name = "LW_leg_rough_roa"
    obs_groups = {"actor": ["policy"], "critic": ["critic"], "privileged": ["privileged"]}

    actor = RslRlActorRoaCfg(
        frame_dim=41,
        history_length=10,
        history_encoder_channels=[30, 20, 10],
        history_kernels=[4, 2],
        history_strides=[2, 1],
        priv_encoder_dims=[256, 128, 20],
        use_velocity_estimation=True,
        velocity_dim=3,
        vel_offset=41,
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0, std_type="scalar"),
    )
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=False)
    algorithm = RslRlAlgorithmRoaCfg(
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
class LWFlatRoaRunnerCfg(LWRoughRoaRunnerCfg):
    max_iterations = 50000
    experiment_name = "LW_leg_flat_roa"
    actor = LWRoughRoaRunnerCfg().actor.replace(priv_encoder_dims=[64, 20])
    algorithm = LWRoughRoaRunnerCfg().algorithm.replace(
        symmetry_cfg=RslRlSymmetryCfg(
            use_data_augmentation=True,
            use_mirror_loss=True,
            mirror_loss_coeff=0.1,
            data_augmentation_func=(
                "robot_lab.tasks.manager_based.locomotion.velocity.mdp.symmetry.lw_leg:compute_roa_symmetric_states"
            ),
        ),
    )
