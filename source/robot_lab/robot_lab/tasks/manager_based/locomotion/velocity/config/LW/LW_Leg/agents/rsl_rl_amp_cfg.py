from importlib.resources import files

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlSymmetryCfg

from robot_lab.utils.wrappers.rsl_rl.rl_amp_cfg import (
    RslRlAlgorithmAmpCfg,
    RslRlAmpActorCfg,
    RslRlAmpCriticCfg,
    RslRlOnPolicyRunnerAmpCfg,
)

_DATASET = "lw_grid153_125hz_tracking_002_heading_velocity"
_EXPERIMENTS = (
    "LW_leg_flat_amp", "LW_leg_rough_amp", "LW_leg_flat_command_amp",
    "LW_leg_rough_amp_roa", "LW_leg_flat_amp_roa",
)


class AmpVelocityExperiment:
    """Resolve the run name only for tasks with a switchable velocity head."""

    def __post_init__(self):
        self.resolve_amp_policy()

    def resolve_amp_policy(self):
        """Select the default experiment after overrides. Respect a custom experiment name."""
        if type(self.use_velocity_estimation) is not bool:
            raise ValueError("AMP use_velocity_estimation must be a boolean")
        if hasattr(self.actor, "use_velocity_estimation"):
            self.actor.use_velocity_estimation = self.use_velocity_estimation
        base = self.experiment_name.removesuffix("_velocity")
        if base in _EXPERIMENTS:
            self.experiment_name = base + ("_velocity" if self.use_velocity_estimation else "")


class LWAmpDefaults:
    """Task settings shared by the regular, command, DWAQ and ROA variants."""

    amp_dataset_version = _DATASET
    amp_motion_files = [
        str(files("robot_lab").joinpath("datasets", "LW", _DATASET, "motion_amp_expert", "motion_*.txt"))
    ]
    amp_stand_threshold: float = 0.1
    amp_rsi_probability: float = 0.5
    amp_rsi_dataset_version: str = _DATASET + "_rsi"
    amp_rsi_path: str = ""  # Override the package directory in robot_lab.
    amp_rsi_phase_balanced_sampling: bool = True
    amp_rsi_cruise_only: bool = True
    amp_rsi_ground_clearance: float = 0.001
    amp_rsi_max_support_gap: float = 0.01
    amp_rsi_max_resample_attempts: int = 3
    amp_rsi_terrain_step_threshold: float = 0.03  # Smallest stair riser in the LW terrain mix (m).
    amp_history_length = 10
    amp_phase_balanced_sampling = True
    amp_discr_hidden_dims = [1024, 512, 256]
    amp_num_preload_transitions = 200000
    amp_replay_buffer_size = 100000
    disc_learning_rate = 1.0e-4
    disc_weight_decay = (1.0e-4, 1.0e-2)
    disc_grad_penalty = 10.0
    disc_normalizer_epsilon = 1.0e-4
    disc_normalizer_clip = 10.0
    amp_reward_coef = 2.0
    amp_task_reward_lerp = 0.3


@configclass
class LWRoughAmpRunnerCfg(AmpVelocityExperiment, LWAmpDefaults, RslRlOnPolicyRunnerAmpCfg):
    num_steps_per_env = 24
    max_iterations = 50000
    save_interval = 1000
    experiment_name = "LW_leg_rough_amp"
    compute_final_obs = True
    use_velocity_estimation = True
    velocity_estimation_loss_coef = 1.0
    # Match native PPO's adaptive schedule for the joint PPO + velocity loss.
    velocity_lr_limits = (1.0e-5, 1.0e-2)
    velocity_lr_factor = 1.5
    velocity_kl_factor = 2.0
    obs_groups = {"actor": ["policy"], "critic": ["critic", "terrain"]}
    actor = RslRlAmpActorCfg(
        history_length=10,
        frame_dim=39,
        velocity_estimator_hidden_dims=[128, 64],
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0, std_type="scalar"),
    )
    critic = RslRlAmpCriticCfg(
        history_length=10, frame_dim=48, terrain_dim=187,
        hidden_dims=[512, 256, 128], activation="elu", obs_normalization=False,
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
            data_augmentation_func=(
                "robot_lab.tasks.manager_based.locomotion.velocity.mdp.symmetry.lw_leg:compute_amp_symmetric_states"
            ),
        ),
    )


@configclass
class LWFlatAmpRunnerCfg(LWRoughAmpRunnerCfg):
    experiment_name = "LW_leg_flat_amp"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    critic = LWRoughAmpRunnerCfg().critic.replace(terrain_dim=0)


@configclass
class LWFlatCommandAmpRunnerCfg(LWFlatAmpRunnerCfg):
    experiment_name = "LW_leg_flat_command_amp"
    algorithm = LWRoughAmpRunnerCfg().algorithm.replace(
        class_name="robot_lab.rl.algorithms.command_amp_ppo:CommandAmpPPO"
    )
    amp_num_preload_transitions = 0  # Windows are gathered from the selected clip during each AMP update.


def flat_command_amp_velocity_cfg() -> LWFlatCommandAmpRunnerCfg:
    """Compatibility preset for the existing --agent entry point."""
    return LWFlatCommandAmpRunnerCfg(use_velocity_estimation=True)
