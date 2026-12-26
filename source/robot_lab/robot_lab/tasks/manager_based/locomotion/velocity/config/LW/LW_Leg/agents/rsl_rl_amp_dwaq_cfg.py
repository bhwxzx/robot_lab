from importlib.resources import files

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlSymmetryCfg

from robot_lab.utils.wrappers.rsl_rl.rl_amp_dwaq_cfg import (
    RslRlOnPolicyRunnerAmpDwaqCfg,
    RslRlActorCriticAmpDwaqCfg,
    RslRlAlgorithmAmpDwaqCfg
)

@configclass
class LWRoughAmpDwaqRunnerCfg(RslRlOnPolicyRunnerAmpDwaqCfg):
    num_steps_per_env = 24
    max_iterations = 100000
    save_interval = 1000
    experiment_name = "LW_leg_rough_amp_dwaq"
    obs_groups = {
        "policy": ["policy"],       
        "critic": ["critic"],
        "amp": ["amp"]    
    }
    policy = RslRlActorCriticAmpDwaqCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        state_dependent_std=False,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        activation="elu",
        vae_hidden_dims=[128, 64],
        latent_dim=16, # 环境参数隐变量
        velocity_dim=3, # 显示监督速度维度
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
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        vae_beta=1.0, # vae系数
        obs_dim=41,   # 本体感知的观测维度
        symmetry_cfg=RslRlSymmetryCfg(
            use_data_augmentation=True,
            use_mirror_loss=True,
            mirror_loss_coeff=0.2,
            data_augmentation_func="robot_lab.tasks.manager_based.locomotion.velocity.mdp.symmetry.lw_leg:compute_symmetric_states"
        ),
    )
    amp_history_length=10
    amp_discr_hidden_dims=[1024, 512, 256]
    # The heading-velocity release requires the 6:28 feature projection in the new AMP loader.
    amp_motion_files = [
        str(files("robot_lab").joinpath(
            "datasets", "LW", "lw_grid153_125hz_tracking_002_heading_velocity", "motion_amp_expert", "motion_*.txt"
        ))
    ]
    amp_num_preload_transitions=200000
    amp_replay_buffer_size=100000
    disc_learning_rate=1.0e-4
    amp_reward_coef=2.0
    amp_task_reward_lerp=0.7

@configclass
class LWFlatAmpDwaqRunnerCfg(LWRoughAmpDwaqRunnerCfg):

    max_iterations = 50000
    experiment_name = "LW_leg_flat_amp_dwaq"
    amp_reward_coef=2.0
    amp_task_reward_lerp=0.4