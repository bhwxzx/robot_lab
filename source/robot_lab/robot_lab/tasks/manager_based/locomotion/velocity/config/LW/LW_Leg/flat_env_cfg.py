# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0
import math
from pathlib import Path

from isaaclab.utils import configclass

import robot_lab.tasks.manager_based.locomotion.velocity.mdp as mdp

from .rough_env_cfg import (
    LWLegCommandAmpObservationsCfg as LWLegCommandAmpObservationsCfg,
    LWLegRoughAmpDwaqEnvCfg,
    LWLegRoughAmpEnvCfg,
    LWLegRoughAmpRoaEnvCfg,
    LWLegRoughCommandAmpEnvCfg,
    LWLegRoughDwaqEnvCfg,
    LWLegRoughNormalPPOEnvCfg,
    LWLegRoughRoaEnvCfg,
)
from robot_lab.tasks.manager_based.locomotion.velocity.mdp.terrains.terrains_cfg import (
    DWAQ_FLAT_TERRAINS_CFG,
)

@configclass
class LWLegFlatNormalPPOEnvCfg(LWLegRoughNormalPPOEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # change terrain to flat
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        # no height scan
        self.scene.height_scanner = None
        # self.scene.height_scanner_base = None
        self.observations.policy.height_scan = None
        self.observations.critic.height_scan = None
        # no terrain curriculum
        self.curriculum.terrain_levels = None

        # events
        self.events.randomize_reset_joints.params["position_range"] = (-0.2, 0.2)
        self.events.randomize_reset_joints.params["velocity_range"] = (-0.3, 0.3)
        self.events.randomize_push_robot.params["velocity_range"] = {"x": (-1.5, 1.5), "y": (-1.5, 1.5)}
        self.events.randomize_rigid_body_mass_base.params["mass_distribution_params"] = (-1.0, 3.0)
        self.events.randomize_com_positions.params["com_range"] = {"x": (-0.075, 0.075), "y": (-0.075, 0.075), "z": (-0.075, 0.075)}

        # Rewards
        self.rewards.base_height_l2.weight = -50.0
        self.rewards.track_lin_vel_xy_exp.weight = 3.5
        self.rewards.track_ang_vel_z_exp.weight = 4.5 
        self.rewards.ang_vel_xy_l2.weight = -0.1 # -0.05
        self.rewards.flat_orientation_l2.weight = -8.0  # -5.0
        self.rewards.stand_still.weight = 0.0
        self.rewards.joint_pos_penalty.weight = -1.0
        self.rewards.joint_pos_penalty.params["stand_still_scale"] = 6.0
        self.rewards.stop_motion.weight = -5.0 # -3.0
        self.rewards.action_rate_l2.weight = -0.05 
        self.rewards.action_smoothness.weight = -0.02
        # self.rewards.rew_keep_ankle_pitch_zero_in_air.weight = 0.5
        self.rewards.feet_air_time.weight = 2.0
        self.rewards.feet_air_time.params["threshold"] = 0.4
        self.rewards.feet_height_body.weight = 0.0
        self.rewards.bipedal_gait_reward.weight = 5.0
        self.rewards.feet_clearance.weight = 1.0
        self.rewards.feet_clearance.params["target_height"] = 0.15
        self.rewards.feet_clearance.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_landing_vel.weight = -0.5 # -0.15
        self.rewards.feet_landing_vel.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_landing_vel.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_landing_vel.params["foot_radius"] = 0.071
        self.rewards.feet_landing_vel.params["about_landing_threshold"] = 0.08
        self.rewards.feet_landing_vel.params["height_scanner_cfg"] = None
        self.rewards.feet_stumble.weight = 0.0

        # If the weight of rewards is 0, set rewards to None
        if self.__class__.__name__ == "LWLegFlatNormalPPOEnvCfg":
            self.disable_zero_weight_rewards()

@configclass
class LWLegFlatNormalPPOEnvCfg_Play(LWLegFlatNormalPPOEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # self.curriculum.terrain_levels = None
        self.commands.base_velocity.ranges.lin_vel_x = (-1.0, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.5, 0.5)
        self.events.randomize_actuator_gains = None
        self.events.randomize_apply_external_force_torque = None
        self.events.push_robot_hard = None
        self.events.randomize_push_robot = None

        # If the weight of rewards is 0, set rewards to None
        if self.__class__.__name__ == "LWLegFlatNormalPPOEnvCfg_Play":
            self.disable_zero_weight_rewards()

@configclass
class LWLegFlatDwaqEnvCfg(LWLegRoughDwaqEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # change terrain to flat
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        # no height scan
        self.scene.height_scanner = None
        # self.scene.height_scanner_base = None
        self.observations.policy.height_scan = None
        self.observations.critic.height_scan = None
        # no terrain curriculum
        self.curriculum.terrain_levels = None

        # events
        self.events.randomize_reset_joints.params["position_range"] = (-0.2, 0.2)
        self.events.randomize_reset_joints.params["velocity_range"] = (-0.3, 0.3)
        self.events.randomize_push_robot.params["velocity_range"] = {"x": (-1.5, 1.5), "y": (-1.5, 1.5)}
        self.events.randomize_rigid_body_mass_base.params["mass_distribution_params"] = (-1.0, 3.0)
        self.events.randomize_com_positions.params["com_range"] = {"x": (-0.075, 0.075), "y": (-0.075, 0.075), "z": (-0.075, 0.075)}
        self.events.randomize_actuator_gains.params["stiffness_distribution_params"] = (0.7, 1.3)
        self.events.randomize_actuator_gains.params["damping_distribution_params"] = (0.7, 1.3)
        self.events.randomize_rigid_body_mass_others.params["mass_distribution_params"] = (0.7, 1.3)

        # Rewards
        self.rewards.base_height_l2.weight = -10.0
        self.rewards.lin_vel_z_l2.weight = -1.0
        self.rewards.track_lin_vel_xy_exp.weight = 3.5
        self.rewards.track_ang_vel_z_exp.weight = 2.5
        self.rewards.lazy_penalty.weight = -2.0
        self.rewards.ang_vel_xy_l2.weight = -0.1 # -0.05
        self.rewards.undesired_contacts.weight = -5.0
        self.rewards.flat_orientation_l2.weight = -2.0  # -5.0
        self.rewards.body_orientation_l2.weight = -3.0
        self.rewards.stand_still.weight = -1.0
        self.rewards.joint_pos_penalty.weight = -0.0
        self.rewards.joint_pos_penalty.params["stand_still_scale"] = 1.0
        self.rewards.stop_motion.weight = -3.0 # -3.0
        self.rewards.action_rate_l2.weight = -0.10 
        self.rewards.action_smoothness.weight = -0.03
        self.rewards.rew_keep_ankle_pitch_zero_in_air.weight = 0.5
        self.rewards.feet_standing_force_without_cmd.weight = 0.0
        self.rewards.feet_air_time.weight = 2.0
        self.rewards.feet_air_time.params["threshold"] = 0.4
        self.rewards.feet_height_body.weight = 0.0
        self.rewards.bipedal_gait_reward.weight = 2.0
        self.rewards.feet_clearance.weight = 2.0
        self.rewards.feet_clearance.params["target_height"] = 0.15
        self.rewards.feet_clearance.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_landing_vel.weight = -0.25 # -0.15
        self.rewards.feet_landing_vel.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_landing_vel.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_landing_vel.params["foot_radius"] = 0.071
        self.rewards.feet_landing_vel.params["about_landing_threshold"] = 0.08
        self.rewards.feet_landing_vel.params["height_scanner_cfg"] = None
        self.rewards.feet_stumble.weight = 0.0
        self.rewards.feet_height_body.weight = 0.0
        self.rewards.feet_distance_y_exp.weight = 6.0
        self.rewards.feet_distance_penalize.weight = -100.0
        self.rewards.ankle_torque.weight = -0.0005
        self.rewards.ankle_torque_limit.weight = -0.01
        self.rewards.ankle_action.weight = -0.001
        self.rewards.feet_impact_reduction.weight = -2.5e-2
        self.rewards.feet_impact_reduction.params["max_delta_v_sq"] = 2.0

        # If the weight of rewards is 0, set rewards to None
        if self.__class__.__name__ == "LWLegFlatDwaqEnvCfg":
            self.disable_zero_weight_rewards()

@configclass
class LWLegFlatDwaqEnvCfg_Play(LWLegFlatDwaqEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # self.curriculum.terrain_levels = None
        self.commands.base_velocity.ranges.lin_vel_x = (-1.0, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.5, 0.5)
        self.events.randomize_actuator_gains = None
        self.events.randomize_apply_external_force_torque = None
        self.events.push_robot_hard = None
        self.events.randomize_push_robot = None

        # If the weight of rewards is 0, set rewards to None
        if self.__class__.__name__ == "LWLegFlatDwaqEnvCfg_Play":
            self.disable_zero_weight_rewards()

@configclass
class LWLegFlatAmpEnvCfg(LWLegRoughAmpEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # change terrain to flat
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        # no height scan
        self.scene.height_scanner = None
        # self.scene.height_scanner_base = None
        self.observations.policy.height_scan = None
        self.observations.critic.height_scan = None
        # no terrain curriculum
        self.curriculum.terrain_levels = None

        # events
        self.events.randomize_reset_joints.params["position_range"] = (-0.2, 0.2)
        self.events.randomize_reset_joints.params["velocity_range"] = (-0.3, 0.3)
        self.events.randomize_push_robot.params["velocity_range"] = {"x": (-1.5, 1.5), "y": (-1.5, 1.5)}
        self.events.randomize_rigid_body_mass_base.params["mass_distribution_params"] = (-1.0, 3.0)
        self.events.randomize_com_positions.params["com_range"] = {"x": (-0.075, 0.075), "y": (-0.075, 0.075), "z": (-0.075, 0.075)}

        # Rewards
        self.rewards.base_height_l2.weight = 0.0
        self.rewards.track_lin_vel_xy_exp.weight = 3.5
        self.rewards.track_ang_vel_z_exp.weight = 2.5
        self.rewards.ang_vel_xy_l2.weight = -0.1 # -0.05
        self.rewards.flat_orientation_l2.weight = -5.0  # -5.0
        self.rewards.stand_still.weight = 0.0
        self.rewards.joint_pos_penalty.weight = -1.0
        self.rewards.joint_pos_penalty.params["stand_still_scale"] = 1.0
        self.rewards.stop_motion.weight = -3.0 # -3.0
        self.rewards.action_rate_l2.weight = -0.02 
        self.rewards.action_smoothness.weight = -0.02
        self.rewards.undesired_contacts.weight = -1.0
        self.rewards.rew_keep_ankle_pitch_zero_in_air.weight = 0.0
        self.rewards.feet_standing_force_without_cmd.weight = 0.0
        self.rewards.feet_air_time.weight = 1.0
        self.rewards.feet_air_time.params["threshold"] = 0.4
        self.rewards.feet_height_body.weight = 0.0
        self.rewards.bipedal_gait_reward.weight = 0.0
        self.rewards.feet_clearance.weight = 0.0
        self.rewards.feet_clearance.params["target_height"] = 0.10
        self.rewards.feet_clearance.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_landing_vel.weight = 0.0 # -0.15
        self.rewards.feet_landing_vel.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_landing_vel.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_landing_vel.params["foot_radius"] = 0.071
        self.rewards.feet_landing_vel.params["about_landing_threshold"] = 0.08
        self.rewards.feet_landing_vel.params["height_scanner_cfg"] = None
        self.rewards.feet_stumble.weight = 0.0
        self.rewards.lazy_penalty.weight = 0.0
        self.rewards.feet_distance_y_exp.weight = 0.0
        self.rewards.feet_distance_penalize.weight = 0.0

        # If the weight of rewards is 0, set rewards to None
        if self.__class__.__name__ == "LWLegFlatAmpEnvCfg":
            self.disable_zero_weight_rewards()

@configclass
class LWLegFlatAmpEnvCfg_Play(LWLegFlatAmpEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        # self.curriculum.terrain_levels = None
        self.commands.base_velocity.ranges.lin_vel_x = (-1.0, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.5, 0.5)
        self.events.randomize_actuator_gains = None
        self.events.randomize_apply_external_force_torque = None
        self.events.push_robot_hard = None
        self.events.randomize_push_robot = None

        # If the weight of rewards is 0, set rewards to None
        if self.__class__.__name__ == "LWLegFlatAmpEnvCfg_Play":
            self.disable_zero_weight_rewards()

@configclass
class LWLegFlatCommandAmpEnvCfg(LWLegRoughCommandAmpEnvCfg):
    command_amp_rsi: dict | None = None

    def configure_command_amp_rsi(self, agent_cfg, repo_root: Path):
        """Bind the effective training settings after Hydra overrides. Evaluation uses ordinary resets."""
        self.command_amp_rsi = None
        if type(self) is not LWLegFlatCommandAmpEnvCfg or agent_cfg.amp_rsi_probability == 0:
            return
        package = repo_root.parent / "LW_datasets" / "amp" / "LW_Leg" / agent_cfg.amp_rsi_dataset_version
        if agent_cfg.amp_rsi_path:
            package = Path(agent_cfg.amp_rsi_path).expanduser()
        self.command_amp_rsi = {
            "package": str(package.resolve()),
            "motion_files": list(agent_cfg.amp_motion_files),
            "dataset_version": agent_cfg.amp_dataset_version,
            "stand_threshold": agent_cfg.amp_stand_threshold,
            "probability": agent_cfg.amp_rsi_probability,
            "phase_balanced_sampling": agent_cfg.amp_rsi_phase_balanced_sampling,
            "cruise_only": agent_cfg.amp_rsi_cruise_only,
            "ground_clearance": agent_cfg.amp_rsi_ground_clearance,
            "max_support_gap": agent_cfg.amp_rsi_max_support_gap,
            "max_resample_attempts": agent_cfg.amp_rsi_max_resample_attempts,
        }

    def __post_init__(self):
        super().__post_init__()

        # Observations
        self.observations.policy.gait_phase = None
        self.observations.critic.gait_phase = None

        # Commands
        self.commands.base_velocity.resampling_time_range = (3.0, 12.0)
        self.commands.base_velocity.rel_standing_envs = 0.1

        # Flat terrain
        # self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = DWAQ_FLAT_TERRAINS_CFG
        self.scene.height_scanner = None
        self.observations.policy.height_scan = None
        self.observations.critic.height_scan = None
        self.curriculum.terrain_levels = None

        # Events
        self.events.randomize_reset_joints.params["position_range"] = (-0.2, 0.2)
        self.events.randomize_reset_joints.params["velocity_range"] = (-0.3, 0.3)
        self.events.randomize_push_robot.params["velocity_range"] = {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}
        self.events.randomize_rigid_body_mass_base.params["mass_distribution_params"] = (0.0, 3.0)
        self.events.randomize_com_positions.params["com_range"] = {"x": (-0.075, 0.075), "y": (-0.075, 0.075), "z": (-0.075, 0.075)}
        self.events.randomize_actuator_gains.params["distribution"] = "uniform"
        self.events.randomize_actuator_gains.params["stiffness_distribution_params"] = (0.8, 1.2)
        self.events.randomize_actuator_gains.params["damping_distribution_params"] = (0.8, 1.2)
        # self.events.randomize_actuator_gains = None
        self.events.randomize_apply_external_force_torque = None
        self.events.randomize_rigid_body_mass_others.params["mass_distribution_params"] = (0.7, 1.3)

        # Rewards
        self.rewards.base_height_l2.weight = -10.0
        self.rewards.track_lin_vel_xy_exp.func = mdp.WindowedLinearVelocityTracking
        self.rewards.track_lin_vel_xy_exp.weight = 5.0
        self.rewards.track_lin_vel_xy_exp.params.update(
            std=0.5, average_std=0.18, window_s=0.8, average_ratio=0.8, transition_s=0.4
        )
        self.rewards.track_ang_vel_z_exp.func = mdp.WindowedYawRateTracking
        self.rewards.track_ang_vel_z_exp.weight = 4.0
        self.rewards.track_ang_vel_z_exp.params.update(
            std=0.3, average_std=0.1, window_s=0.8, average_ratio=0.3, transition_s=0.4,
            yaw_cmd_threshold=0.1, min_linear_speed=0.1,
        )
        self.rewards.lin_vel_z_l2.weight = -2.0
        self.rewards.ang_vel_xy_l2.weight = -0.1
        self.rewards.flat_orientation_l2.weight = -5.0
        self.rewards.body_orientation_l2.weight = 0.0
        self.rewards.stand_still.weight = -3.0
        self.rewards.joint_pos_penalty.weight = -0.0
        self.rewards.joint_pos_penalty.params["stand_still_scale"] = 1.0
        self.rewards.joint_deviation_hip.weight = -0.3 
        self.rewards.hip_adduction_penalty.weight = -0.0
        self.rewards.hip_adduction_penalty.params["threshold_rad"] = math.radians(8.0)
        self.rewards.stop_motion.weight = -3.0
        self.rewards.action_rate_l2.weight = -0.2
        self.rewards.action_smoothness.weight = -0.075
        self.rewards.undesired_contacts.weight = -5.0
        self.rewards.rew_keep_ankle_pitch_zero_in_air.weight = 0.0
        self.rewards.feet_standing_force_without_cmd.weight = 0.0
        self.rewards.feet_air_time.weight = 0.0
        self.rewards.feet_air_time.params["threshold"] = 0.4
        self.rewards.feet_air_time_variance.weight = -0.0
        self.rewards.feet_height_body.weight = 0.0
        self.rewards.bipedal_gait_reward.weight = 0.0
        self.rewards.feet_clearance.weight = 0.0
        self.rewards.feet_clearance.params["target_height"] = 0.10
        self.rewards.feet_clearance.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_landing_vel.weight = -0.25
        self.rewards.feet_landing_vel.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_landing_vel.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_landing_vel.params["foot_radius"] = 0.071
        self.rewards.feet_landing_vel.params["about_landing_threshold"] = 0.08
        self.rewards.feet_landing_vel.params["height_scanner_cfg"] = None
        self.rewards.feet_slide.weight = -0.25
        self.rewards.feet_stumble.weight = 0.0
        self.rewards.lazy_penalty.weight = 0.0
        self.rewards.feet_distance_y_exp.weight = 3.0
        self.rewards.feet_distance_y_exp.params["std"] = 0.2
        self.rewards.feet_distance_penalize.weight = 0.0
        self.rewards.feet_lateral_distance_penalty.weight = -0.0
        self.rewards.feet_lateral_distance_penalty.params["min_width"] = 0.36
        self.rewards.ankle_torque.weight = -0.00 # -0.0005
        self.rewards.ankle_torque_limit.weight = -0.0
        self.rewards.ankle_action.weight = -0.00  # -0.001
        self.rewards.penalize_hip_roll_action.weight = -0.0
        self.rewards.feet_impact_reduction.weight = -2.5e-3
        self.rewards.feet_impact_reduction.params["max_delta_v_sq"] = 2.0

        if self.__class__.__name__ == "LWLegFlatCommandAmpEnvCfg":
            self.disable_zero_weight_rewards()


@configclass
class LWLegFlatCommandAmpEnvCfg_Play(LWLegFlatCommandAmpEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.events.randomize_actuator_gains = None
        self.events.randomize_apply_external_force_torque = None
        self.events.push_robot_hard = None
        self.events.randomize_push_robot = None

        if self.__class__.__name__ == "LWLegFlatCommandAmpEnvCfg_Play":
            self.disable_zero_weight_rewards()


@configclass
class LWLegFlatAmpDwaqEnvCfg(LWLegRoughAmpDwaqEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # change terrain to flat
        # self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = DWAQ_FLAT_TERRAINS_CFG
        # no height scan
        self.scene.height_scanner = None
        # self.scene.height_scanner_base = None
        self.observations.policy.height_scan = None
        self.observations.critic.height_scan = None
        # no terrain curriculum
        self.curriculum.terrain_levels = None

        # events
        self.events.randomize_reset_joints.params["position_range"] = (-0.2, 0.2)
        self.events.randomize_reset_joints.params["velocity_range"] = (-0.3, 0.3)
        self.events.randomize_push_robot.params["velocity_range"] = {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}
        self.events.randomize_rigid_body_mass_base.params["mass_distribution_params"] = (0.0, 3.0)
        self.events.randomize_com_positions.params["com_range"] = {"x": (-0.075, 0.075), "y": (-0.075, 0.075), "z": (-0.075, 0.075)}
        self.events.randomize_actuator_gains.params["distribution"] = "uniform"
        self.events.randomize_actuator_gains.params["stiffness_distribution_params"] = (0.9, 1.1)
        self.events.randomize_actuator_gains.params["damping_distribution_params"] = (0.9, 1.1)
        # self.events.randomize_actuator_gains = None
        # self.events.randomize_apply_external_force_torque = None
        self.events.randomize_rigid_body_mass_others.params["mass_distribution_params"] = (0.7, 1.3)

        # Rewards
        self.rewards.base_height_l2.weight = -10.0
        self.rewards.lin_vel_z_l2.weight = -2.0
        self.rewards.track_lin_vel_xy_exp.weight = 5.0
        self.rewards.track_lin_vel_xy_exp.params["std"] = math.sqrt(0.25)
        self.rewards.track_ang_vel_z_exp.weight = 4.0 # 4.0
        self.rewards.track_ang_vel_z_exp.params["std"] = math.sqrt(0.25)
        self.rewards.ang_vel_xy_l2.weight = -0.1 # -0.05
        self.rewards.flat_orientation_l2.weight = -1.0  # -5.0
        self.rewards.body_orientation_l2.weight = -2.0 # -3.0
        self.rewards.stand_still.weight = -3.0 # -1.0
        self.rewards.joint_pos_penalty.weight = -0.0
        self.rewards.joint_pos_penalty.params["stand_still_scale"] = 1.0
        self.rewards.stop_motion.weight = -5.0 # -3.0
        self.rewards.action_rate_l2.weight = -0.2  # -0.02
        self.rewards.action_smoothness.weight = -0.075 # -0.02
        self.rewards.undesired_contacts.weight = -5.0
        self.rewards.rew_keep_ankle_pitch_zero_in_air.weight = 0.0
        self.rewards.feet_standing_force_without_cmd.weight = 0.0
        self.rewards.feet_air_time.weight = 0.125  # 2.0
        self.rewards.feet_air_time.params["threshold"] = 0.4  # 0.4
        self.rewards.feet_air_time_variance.weight = -10.0 # -10.0
        self.rewards.feet_height_body.weight = 0.0
        self.rewards.bipedal_gait_reward.weight = 5.0 # 2.0
        self.rewards.feet_clearance.weight = 2.0  # 2.0
        self.rewards.feet_clearance.params["target_height"] = 0.125
        self.rewards.feet_clearance.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_landing_vel.weight = -0.25 # -0.15
        self.rewards.feet_landing_vel.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_landing_vel.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_landing_vel.params["foot_radius"] = 0.071
        self.rewards.feet_landing_vel.params["about_landing_threshold"] = 0.08
        self.rewards.feet_landing_vel.params["height_scanner_cfg"] = None
        self.rewards.feet_stumble.weight = 0.0
        self.rewards.lazy_penalty.weight = -1.0
        self.rewards.feet_distance_y_exp.weight = 2.0
        self.rewards.feet_distance_penalize.weight = -100.0
        self.rewards.fly_penalty.weight = -0.0
        self.rewards.ankle_torque.weight = -0.001 # -0.0005
        self.rewards.ankle_torque_limit.weight = -0.1
        self.rewards.ankle_action.weight = -0.002 # -0.001
        self.rewards.penalize_hip_roll_action.weight = -1.0
        self.rewards.feet_impact_reduction.weight = -2.5e-3
        self.rewards.feet_impact_reduction.params["max_delta_v_sq"] = 2.0

        # If the weight of rewards is 0, set rewards to None
        if self.__class__.__name__ == "LWLegFlatAmpDwaqEnvCfg":
            self.disable_zero_weight_rewards()

@configclass
class LWLegFlatAmpDwaqEnvCfg_Play(LWLegFlatAmpDwaqEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.curriculum.terrain_levels = None
        self.commands.base_velocity.ranges.lin_vel_x = (-1.0, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.5, 0.5)
        self.events.randomize_actuator_gains = None
        self.events.randomize_apply_external_force_torque = None
        self.events.push_robot_hard = None
        self.events.randomize_push_robot = None

        # If the weight of rewards is 0, set rewards to None
        if self.__class__.__name__ == "LWLegFlatAmpDwaqEnvCfg_Play":
            self.disable_zero_weight_rewards()

@configclass
class LWLegFlatAmpRoaEnvCfg(LWLegRoughAmpRoaEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # change terrain to flat
        # self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = DWAQ_FLAT_TERRAINS_CFG
        # no height scan
        self.scene.height_scanner = None
        # self.scene.height_scanner_base = None
        self.observations.policy.height_scan = None
        self.observations.critic.height_scan = None
        self.observations.privileged.height_scan = None
        # no terrain curriculum
        self.curriculum.terrain_levels = None
        self.curriculum.action_smoothness = None
        self.curriculum.action_rate_l2 = None

        self.commands.base_velocity.rel_standing_envs = 0.10

        # events
        self.events.randomize_reset_joints.params["position_range"] = (-0.2, 0.2)
        self.events.randomize_reset_joints.params["velocity_range"] = (-0.3, 0.3)
        self.events.randomize_push_robot.params["velocity_range"] = {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}
        self.events.randomize_rigid_body_mass_base.params["mass_distribution_params"] = (0.0, 3.0)
        self.events.randomize_com_positions.params["com_range"] = {"x": (-0.075, 0.075), "y": (-0.075, 0.075), "z": (-0.075, 0.075)}
        self.events.randomize_actuator_gains.params["distribution"] = "uniform"
        self.events.randomize_actuator_gains.params["stiffness_distribution_params"] = (0.8, 1.2)
        self.events.randomize_actuator_gains.params["damping_distribution_params"] = (0.8, 1.2)
        # self.events.randomize_actuator_gains = None
        self.events.randomize_apply_external_force_torque = None
        self.events.randomize_rigid_body_mass_others.params["mass_distribution_params"] = (0.7, 1.3)

        # Rewards
        self.rewards.base_height_l2.weight = -10.0
        self.rewards.lin_vel_z_l2.weight = -2.0
        self.rewards.track_lin_vel_xy_exp.weight = 5.0
        self.rewards.track_lin_vel_xy_exp.params["std"] = math.sqrt(0.25)
        self.rewards.track_ang_vel_z_exp.weight = 4.0
        self.rewards.track_ang_vel_z_exp.params["std"] = math.sqrt(0.25)
        self.rewards.ang_vel_xy_l2.weight = -0.1 # -0.05
        self.rewards.flat_orientation_l2.weight = -5.0  # -5.0
        self.rewards.body_orientation_l2.weight = -3.0
        self.rewards.stand_still.weight = -3.0
        self.rewards.joint_pos_penalty.weight = -0.0
        self.rewards.joint_pos_penalty.params["stand_still_scale"] = 1.0
        self.rewards.stop_motion.weight = -3.0 # -3.0
        self.rewards.action_rate_l2.weight = -0.2  # -0.02
        self.rewards.action_smoothness.weight = -0.075 # -0.02
        self.rewards.undesired_contacts.weight = -5.0
        self.rewards.rew_keep_ankle_pitch_zero_in_air.weight = 0.0
        self.rewards.feet_standing_force_without_cmd.weight = 0.0
        self.rewards.feet_air_time.weight = 1.0
        self.rewards.feet_air_time.params["threshold"] = 0.4
        self.rewards.feet_air_time_variance.weight = -0.0
        self.rewards.feet_height_body.weight = 0.0
        self.rewards.track_adaptive_swing_height.weight = 0.0
        self.rewards.bipedal_gait_reward.weight = 2.0
        self.rewards.feet_clearance.weight = 2.0
        self.rewards.feet_clearance.params["target_height"] = 0.125
        self.rewards.feet_clearance.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_landing_vel.weight = -0.25 # -0.15
        self.rewards.feet_landing_vel.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_landing_vel.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_landing_vel.params["foot_radius"] = 0.071
        self.rewards.feet_landing_vel.params["about_landing_threshold"] = 0.08
        self.rewards.feet_landing_vel.params["height_scanner_cfg"] = None
        self.rewards.feet_stumble.weight = 0.0
        self.rewards.lazy_penalty.weight = -0.0
        self.rewards.feet_distance_y_exp.weight = 3.0
        self.rewards.feet_distance_penalize.weight = -100.0
        self.rewards.fly_penalty.weight = -0.0
        self.rewards.ankle_torque.weight = -0.001 # -0.0005
        self.rewards.ankle_torque_limit.weight = -0.01
        self.rewards.ankle_action.weight = -0.002  # -0.001
        self.rewards.penalize_hip_roll_action.weight = -1.0
        self.rewards.feet_impact_reduction.weight = -2.5e-3
        self.rewards.feet_impact_reduction.params["max_delta_v_sq"] = 2.0

        # If the weight of rewards is 0, set rewards to None
        if self.__class__.__name__ == "LWLegFlatAmpRoaEnvCfg":
            self.disable_zero_weight_rewards()

@configclass
class LWLegFlatAmpRoaEnvCfg_Play(LWLegFlatAmpRoaEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.curriculum.terrain_levels = None
        self.commands.base_velocity.ranges.lin_vel_x = (-0.8, 0.8)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.5, 0.5)
        self.events.randomize_actuator_gains = None
        self.events.randomize_apply_external_force_torque = None
        self.events.push_robot_hard = None
        self.events.randomize_push_robot = None

        # If the weight of rewards is 0, set rewards to None
        if self.__class__.__name__ == "LWLegFlatAmpRoaEnvCfg_Play":
            self.disable_zero_weight_rewards()
@configclass
class LWLegFlatRoaEnvCfg(LWLegRoughRoaEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()

        # change terrain to flat
        # self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = DWAQ_FLAT_TERRAINS_CFG
        # no height scan
        self.scene.height_scanner = None
        # self.scene.height_scanner_base = None
        self.observations.policy.height_scan = None
        self.observations.critic.height_scan = None
        self.observations.privileged.height_scan = None
        self.observations.critic.feet_contact_forces_in_body = None
        self.observations.privileged.feet_contact_forces_in_body = None
        # no terrain curriculum
        self.curriculum.terrain_levels = None

        # events
        self.events.randomize_reset_joints.params["position_range"] = (-0.2, 0.2)
        self.events.randomize_reset_joints.params["velocity_range"] = (-0.3, 0.3)
        self.events.randomize_push_robot.params["velocity_range"] = {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}
        self.events.randomize_rigid_body_mass_base.params["mass_distribution_params"] = (0.0, 3.0)
        self.events.randomize_com_positions.params["com_range"] = {"x": (-0.075, 0.075), "y": (-0.075, 0.075), "z": (-0.075, 0.075)}
        self.events.randomize_actuator_gains.params["distribution"] = "uniform"
        self.events.randomize_actuator_gains.params["stiffness_distribution_params"] = (0.8, 1.2)
        self.events.randomize_actuator_gains.params["damping_distribution_params"] = (0.8, 1.2)
        # self.events.randomize_actuator_gains = None
        self.events.randomize_apply_external_force_torque = None
        self.events.randomize_rigid_body_mass_others.params["mass_distribution_params"] = (0.7, 1.3)

        # Rewards
        self.rewards.base_height_l2.weight = -30.0
        self.rewards.lin_vel_z_l2.weight = -2.0
        self.rewards.track_lin_vel_xy_exp.weight = 5.0
        self.rewards.track_lin_vel_xy_exp.params["std"] = math.sqrt(0.25)
        self.rewards.track_ang_vel_z_exp.weight = 4.0
        self.rewards.track_ang_vel_z_exp.params["std"] = math.sqrt(0.25)
        self.rewards.ang_vel_xy_l2.weight = -0.1 # -0.05
        self.rewards.flat_orientation_l2.weight = -8.0  # -5.0
        self.rewards.body_orientation_l2.weight = -0.0
        self.rewards.stand_still.weight = -3.0
        self.rewards.joint_pos_penalty.weight = -1.0
        self.rewards.joint_pos_penalty.params["stand_still_scale"] = 1.0
        self.rewards.stop_motion.weight = -3.0 # -3.0
        self.rewards.action_rate_l2.weight = -0.2
        self.rewards.action_smoothness.weight = -0.075 # -0.02
        self.rewards.undesired_contacts.weight = -5.0
        self.rewards.rew_keep_ankle_pitch_zero_in_air.weight = 0.0
        self.rewards.feet_standing_force_without_cmd.weight = 0.0
        self.rewards.feet_air_time.weight = 2.0
        self.rewards.feet_air_time.params["threshold"] = 0.4
        self.rewards.feet_air_time_variance.weight = -10.0
        self.rewards.feet_height_body.weight = 0.0
        self.rewards.track_adaptive_swing_height.weight = 0.0
        self.rewards.bipedal_gait_reward.weight = 5.0
        self.rewards.feet_clearance.weight = 2.0
        self.rewards.feet_clearance.params["target_height"] = 0.125
        self.rewards.feet_clearance.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_landing_vel.weight = -0.25 # -0.15
        self.rewards.feet_landing_vel.params["asset_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_landing_vel.params["sensor_cfg"].body_names = [self.foot_link_name]
        self.rewards.feet_landing_vel.params["foot_radius"] = 0.071
        self.rewards.feet_landing_vel.params["about_landing_threshold"] = 0.08
        self.rewards.feet_landing_vel.params["height_scanner_cfg"] = None
        self.rewards.feet_stumble.weight = 0.0
        self.rewards.lazy_penalty.weight = 0.0
        self.rewards.feet_distance_y_exp.weight = 5.0
        self.rewards.feet_distance_penalize.weight = -100.0
        self.rewards.fly_penalty.weight = -0.0
        self.rewards.ankle_torque.weight = -0.001 # -0.0005
        self.rewards.ankle_torque_limit.weight = -0.01
        self.rewards.ankle_action.weight = -0.002  # -0.001
        self.rewards.penalize_hip_roll_action.weight = -0.0
        self.rewards.feet_impact_reduction.weight = -2.5e-3
        self.rewards.feet_impact_reduction.params["max_delta_v_sq"] = 2.0

        # If the weight of rewards is 0, set rewards to None
        if self.__class__.__name__ == "LWLegFlatRoaEnvCfg":
            self.disable_zero_weight_rewards()

@configclass
class LWLegFlatRoaEnvCfg_Play(LWLegFlatRoaEnvCfg):
    def __post_init__(self):
        super().__post_init__()

        self.curriculum.terrain_levels = None
        self.commands.base_velocity.ranges.lin_vel_x = (-1.0, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.0, 0.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.5, 0.5)
        self.events.randomize_actuator_gains = None
        self.events.randomize_apply_external_force_torque = None
        self.events.push_robot_hard = None
        self.events.randomize_push_robot = None

        # If the weight of rewards is 0, set rewards to None
        if self.__class__.__name__ == "LWLegFlatRoaEnvCfg_Play":
            self.disable_zero_weight_rewards()
