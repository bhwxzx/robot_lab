# SPDX-License-Identifier: BSD-3-Clause
"""LW Wheel privileged PPO and blind student distillation."""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlDistillationAlgorithmCfg,
    RslRlDistillationRunnerCfg,
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)

# Observation and action contract for validating local checkpoints before launching the simulator.
TEACHER_OBS_DIM = 256
STUDENT_OBS_DIM = 390
ACTION_DIM = 10


def _actor(init_std: float = 1.0) -> RslRlMLPModelCfg:
    return RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=init_std, std_type="scalar"),
    )


@configclass
class LWRoughPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 50000
    save_interval = 1000
    experiment_name = "LW_wheel_rough_teacher"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    actor = _actor()
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu", obs_normalization=True)
    algorithm = RslRlPpoAlgorithmCfg(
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
    )


@configclass
class LWRoughDistillationRunnerCfg(RslRlDistillationRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 30000
    save_interval = 1000
    experiment_name = "LW_wheel_rough_student"
    obs_groups = {"student": ["policy"], "teacher": ["teacher"]}
    student = _actor(init_std=0.1)
    teacher = _actor()
    algorithm = RslRlDistillationAlgorithmCfg(
        num_learning_epochs=5,
        learning_rate=1.0e-4,
        optimizer="adam",
        loss_type="mse",
        gradient_length=1,
        max_grad_norm=1.0,
    )
