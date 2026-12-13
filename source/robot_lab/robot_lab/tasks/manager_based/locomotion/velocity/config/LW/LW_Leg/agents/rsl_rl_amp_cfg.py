from importlib.resources import files

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlPpoActorCriticCfg, RslRlSymmetryCfg
from rsl_rl.modules.actor_critic_command_amp import command_amp_actor_name
from robot_lab.utils.wrappers.rsl_rl.rl_amp_cfg import (
    RslRlAlgorithmAmpCfg,
    RslRlOnPolicyRunnerAmpCfg
)

_COMMAND_AMP_EXPERIMENT = "LW_leg_flat_command_amp"


@configclass
class LWRoughAmpRunnerCfg(RslRlOnPolicyRunnerAmpCfg):
    num_steps_per_env = 24
    max_iterations = 50000
    save_interval = 1000
    experiment_name = "LW_leg_rough_amp"
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        state_dependent_std=False,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        activation="elu",
    )
    algorithm = RslRlAlgorithmAmpCfg(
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
        symmetry_cfg=RslRlSymmetryCfg(
            use_data_augmentation=True,
            use_mirror_loss=True,
            mirror_loss_coeff=0.2,
            data_augmentation_func="robot_lab.tasks.manager_based.locomotion.velocity.mdp.symmetry.lw_leg:compute_symmetric_states"
        ),
    )
    amp_history_length=10
    amp_discr_hidden_dims=[1024, 512, 256]
    amp_motion_files=["source/robot_lab/robot_lab/datasets/LW_Leg/motion_amp_expert/motion_*.txt"]
    amp_num_preload_transitions=200000
    amp_replay_buffer_size=100000
    disc_learning_rate=1.0e-4
    amp_reward_coef=0.3
    amp_task_reward_lerp=0.7

@configclass
class LWFlatAmpRunnerCfg(LWRoughAmpRunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.max_iterations = 50000
        self.experiment_name = "LW_leg_flat_amp"


@configclass
class LWFlatCommandAmpRunnerCfg(LWFlatAmpRunnerCfg):
    use_velocity_estimation: bool = True  # True 启用基座三轴线速度估计。
    amp_dataset_version: str = "lw_grid153_125hz_tracking_002_heading_velocity"
    amp_stand_threshold: float = 0.1
    amp_phase_balanced_sampling: bool = True  # 先均匀选步态相位，再均匀选该相位的巡航窗口。
    # Only train.py enables these resets. A probability of zero needs no RSI data.
    amp_rsi_probability: float = 0.5
    amp_rsi_dataset_version: str = "lw_grid153_125hz_tracking_002_heading_velocity_rsi_v1"
    amp_rsi_path: str = ""  # Override the package directory in the sibling LW_datasets checkout.
    amp_rsi_phase_balanced_sampling: bool = True
    amp_rsi_cruise_only: bool = True
    amp_rsi_ground_clearance: float = 0.001
    amp_rsi_max_support_gap: float = 0.005
    amp_rsi_max_resample_attempts: int = 3
    amp_reward_coef=2.0
    amp_task_reward_lerp=0.3
    amp_num_preload_transitions = 0  # Windows are gathered from the selected clip during each AMP update.

    def __post_init__(self):
        super().__post_init__()
        self.experiment_name = _COMMAND_AMP_EXPERIMENT
        self.resolve_command_amp_policy()
        self.algorithm.class_name = "CommandConditionedAMPPPO"
        self.algorithm.symmetry_cfg.data_augmentation_func = (
            "robot_lab.tasks.manager_based.locomotion.velocity.mdp.symmetry.lw_leg:compute_flat_amp_symmetric_states"
        )
        release = files("robot_lab").joinpath("datasets", "LW", self.amp_dataset_version)
        self.amp_motion_files = [str(release.joinpath("motion_amp_expert", "motion_*.txt"))]

    def resolve_command_amp_policy(self):
        """Apply the effective switch before selecting a checkpoint directory or saving agent.yaml."""
        self.policy.class_name = command_amp_actor_name(self.policy.class_name, self.use_velocity_estimation)
        velocity_experiment = f"{_COMMAND_AMP_EXPERIMENT}_velocity"
        if self.experiment_name in (_COMMAND_AMP_EXPERIMENT, velocity_experiment):
            self.experiment_name = velocity_experiment if self.use_velocity_estimation else _COMMAND_AMP_EXPERIMENT


def flat_command_amp_velocity_cfg() -> LWFlatCommandAmpRunnerCfg:
    """Compatibility preset for the existing --agent entry point."""
    return LWFlatCommandAmpRunnerCfg(use_velocity_estimation=True)
