from __future__ import annotations

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg

##
# Pre-defined configs
##
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab_isaacsim.sim.spawners.materials import PhysxRigidBodyMaterialCfg

import robot_lab.tasks.manager_based.beyondmimic.mdp as mdp
from robot_lab.assets.LW import lw_contact_partners
from robot_lab.sim import RobotLabPhysicsCfg
from robot_lab.sim.lw_ground import configure_lw_visuals
from robot_lab.sim.lw_materials import RandomizeLWMaterial

##
# Scene definition
##

VELOCITY_RANGE = {
    "x": (-0.5, 0.5),
    "y": (-0.5, 0.5),
    "z": (-0.2, 0.2),
    "roll": (-0.52, 0.52),
    "pitch": (-0.52, 0.52),
    "yaw": (-0.78, 0.78),
}


@configclass
class MySceneCfg(InteractiveSceneCfg):
    """Configuration for the terrain scene with a legged robot."""

    # ground terrain
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=PhysxRigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
            restitution=0.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path="{NVIDIA_NUCLEUS_DIR}/Materials/Base/Architecture/Shingles_01.mdl",
            project_uvw=True,
        ),
    )
    # robots
    robot: ArticulationCfg = MISSING
    # lights
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DistantLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(color=(0.13, 0.13, 0.13), intensity=1000.0),
    )
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True, force_threshold=10.0, debug_vis=False
    )


##
# MDP settings
##


@configclass
class CommandsCfg:
    """Command specifications for the MDP."""

    motion = mdp.MotionCommandCfg(
        asset_name="robot",
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=False,
        pose_range={
            "x": (-0.05, 0.05),
            "y": (-0.05, 0.05),
            "z": (-0.01, 0.01),
            "roll": (-0.1, 0.1),
            "pitch": (-0.1, 0.1),
            "yaw": (-0.2, 0.2),
        },
        velocity_range=VELOCITY_RANGE,
        joint_position_range=(-0.1, 0.1),
    )


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    joint_pos = mdp.JointPositionActionCfg(asset_name="robot", joint_names=[".*"], use_default_offset=True)


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        # observation terms (order preserved)
        command = ObsTerm(func=mdp.generated_commands, params={"command_name": "motion"},clip=(-100.0, 100.0))
        motion_anchor_pos_b = ObsTerm(
            func=mdp.motion_anchor_pos_b, params={"command_name": "motion"}, noise=Unoise(n_min=-0.25, n_max=0.25),clip=(-100.0, 100.0)
        )
        motion_anchor_ori_b = ObsTerm(
            func=mdp.motion_anchor_ori_b, params={"command_name": "motion"}, noise=Unoise(n_min=-0.05, n_max=0.05),clip=(-100.0, 100.0)
        )
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.5, n_max=0.5),clip=(-100.0, 100.0))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2),clip=(-100.0, 100.0))
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, 
                            params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*", preserve_order=True)},
                            clip=(-100.0, 100.0),
                            noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, 
                            params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*", preserve_order=True)},
                            clip=(-100.0, 100.0),
                            noise=Unoise(n_min=-0.5, n_max=0.5))
        actions = ObsTerm(func=mdp.last_action,clip=(-100.0, 100.0))

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class PrivilegedCfg(ObsGroup):
        command = ObsTerm(func=mdp.generated_commands, params={"command_name": "motion"},clip=(-100.0, 100.0))
        motion_anchor_pos_b = ObsTerm(func=mdp.motion_anchor_pos_b, params={"command_name": "motion"},clip=(-100.0, 100.0))
        motion_anchor_ori_b = ObsTerm(func=mdp.motion_anchor_ori_b, params={"command_name": "motion"},clip=(-100.0, 100.0))
        body_pos = ObsTerm(func=mdp.robot_body_pos_b, params={"command_name": "motion"},clip=(-100.0, 100.0))
        body_ori = ObsTerm(func=mdp.robot_body_ori_b, params={"command_name": "motion"},clip=(-100.0, 100.0))
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel,clip=(-100.0, 100.0))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel,clip=(-100.0, 100.0))
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*", preserve_order=True)},clip=(-100.0, 100.0))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*", preserve_order=True)},clip=(-100.0, 100.0))
        actions = ObsTerm(func=mdp.last_action,clip=(-100.0, 100.0))

    # observation groups
    policy: PolicyCfg = PolicyCfg()
    critic: PrivilegedCfg = PrivilegedCfg()


@configclass
class EventCfg:
    """Configuration for events."""

    randomize_actuator_delays: EventTerm | None = None

    # startup
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.3, 1.6),
            "dynamic_friction_range": (0.3, 1.2),
            "restitution_range": (0.0, 0.5),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )

    add_joint_default_pos = EventTerm(
        func=mdp.randomize_joint_default_pos,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
            "pos_distribution_params": (-0.01, 0.01),
            "operation": "add",
        },
    )

    randomize_rigid_body_mass_base = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=""),
            "mass_distribution_params": (0.0, 3.0),  # (-1.0, 3.0)
            "operation": "add",
            "recompute_inertia": True,
        },
    )

    randomize_rigid_body_mass_others = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "mass_distribution_params": (0.8, 1.2),
            "operation": "scale",
            "recompute_inertia": True,
        },
    )

    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "com_range": {"x": (-0.075, 0.075), "y": (-0.075, 0.075), "z": (-0.075, 0.075)},
        },
    )

    randomize_actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.8, 1.2), # (0.5, 2.0)
            "damping_distribution_params": (0.8, 1.2), # (0.5, 2.0)
            "operation": "scale",
            "distribution": "uniform", 
        },
    )

    # interval
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(1.0, 3.0),
        params={"velocity_range": VELOCITY_RANGE},
    )


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    motion_global_anchor_pos = RewTerm(
        func=mdp.motion_global_anchor_position_error_exp,
        weight=0.5,
        params={"command_name": "motion", "std": 0.3},
    )
    motion_global_anchor_ori = RewTerm(
        func=mdp.motion_global_anchor_orientation_error_exp,
        weight=0.5,
        params={"command_name": "motion", "std": 0.4},
    )
    motion_body_pos = RewTerm(
        func=mdp.motion_relative_body_position_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.3},
    )
    motion_body_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.4},
    )
    motion_body_lin_vel = RewTerm(
        func=mdp.motion_global_body_linear_velocity_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 1.0},
    )
    motion_body_ang_vel = RewTerm(
        func=mdp.motion_global_body_angular_velocity_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 3.14},
    )
    # Task-specific takeoff terms are enabled by the LW Leg flat configuration.
    motion_takeoff_pitch_ang_vel = RewTerm(
        func=mdp.motion_phase_anchor_pitch_angular_velocity_error_l2,
        weight=0.0,
        params={
            "command_name": "motion",
            "start_time_s": 1.0,
            "end_time_s": 1.6,
            "ramp_time_s": 0.1,
        },
    )
    motion_takeoff_anchor_ori = RewTerm(
        func=mdp.motion_phase_anchor_orientation_error_exp,
        weight=0.0,
        params={
            "command_name": "motion",
            "std": 0.3,
            "start_time_s": 1.0,
            "end_time_s": 1.6,
            "ramp_time_s": 0.1,
        },
    )
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-1e-1)

    action_smoothness = RewTerm(func=mdp.ActionSmoothnessPenalty, weight=0.0)
    
    joint_limit = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[
                    r"^(?!left_ankle_roll_link$)(?!right_ankle_roll_link$)(?!left_wrist_yaw_link$)(?!right_wrist_yaw_link$).+$"
                ],
            ),
            "threshold": 1.0,
        },
    )
    torque_limit = RewTerm(
        func=mdp.soft_torque_limit_penalty,
        weight=0.0,  
        params={
            "ratio": 0.875,  
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]) # 匹配所有关节
        },
    )
    joint_torques_l2 = RewTerm(
        func=mdp.joint_torques_l2,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*")},
    )
    joint_power = RewTerm(
        func=mdp.joint_power,
        weight=0.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*")},
    )
    joint_vel_wheel_l2 = RewTerm(
        func=mdp.joint_vel_l2, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names="")}
    )
    joint_acc_wheel_l2 = RewTerm(
        func=mdp.joint_acc_l2, weight=0.0, params={"asset_cfg": SceneEntityCfg("robot", joint_names="")}
    )
    wheel_contact_continuous = RewTerm(
        func=mdp.wheel_contact_continuous,
        weight=0.0,
        params={
            "command_name": "motion",
            "sensor_cfg": SceneEntityCfg("contact_forces"),
            "start_time_s": 1.6,
            "min_contact_force": 10.0,
            "stable_contact_time": 0.1,
        },
    )
    joint_symmetry = RewTerm(
        func=mdp.joint_symmetry,
        weight=0.0,
        params={
            "command_name": "motion",
            "asset_cfg": SceneEntityCfg("robot"),
            "joint_scales": (0.1, 0.2, 0.2, 0.2),  # hip, thigh, shank, foot; radians
        },
    )
    leg_symmetry = RewTerm(
        func=mdp.wheel_phase_leg_symmetry,
        weight=0.0,
        params={
            "command_name": "motion",
            "asset_cfg": SceneEntityCfg(
                "robot", body_names=["right_wheel_link", "left_wheel_link"], preserve_order=True,
            ),
            "std": 0.05,
            "start_time_s": 0.0,
            "end_time_s": 1.25,
            "ramp_time_s": 0.0,
        },
    )
    feet_distance_penalize = RewTerm(
        func=mdp.wheel_phase_feet_distance_penalize,
        weight=0.0,
        params={
            "command_name": "motion",
            "asset_cfg": SceneEntityCfg(
                "robot", body_names=["right_wheel_link", "left_wheel_link"], preserve_order=True,
            ),
            "min_feet_distance": 0.496,
            "max_feet_distance": 0.536,
            "start_time_s": 0.0,
            "end_time_s": 1.25,
            "ramp_time_s": 0.0,
        },
    )
    same_foot_x_position = RewTerm(
        func=mdp.wheel_phase_same_feet_x_position,
        weight=0.0,
        params={
            "command_name": "motion",
            "asset_cfg": SceneEntityCfg("robot"),
            "start_time_s": 1.6,
            "ramp_time_s": 0.2,
        },
    )


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    motion_finished = DoneTerm(
        func=mdp.motion_end,
        params={"command_name": "motion"},
        time_out=True  
    )
    anchor_pos = DoneTerm(
        func=mdp.bad_anchor_pos_z_only,
        params={"command_name": "motion", "threshold": 0.25},
    )
    anchor_ori = DoneTerm(
        func=mdp.bad_anchor_ori,
        params={"asset_cfg": SceneEntityCfg("robot"), "command_name": "motion", "threshold": 0.8},
    )
    ee_body_pos = DoneTerm(
        func=mdp.bad_motion_body_pos_z_only,
        params={
            "command_name": "motion",
            "threshold": 0.25,
            "body_names": [
                "left_ankle_roll_link",
                "right_ankle_roll_link",
                "left_wrist_yaw_link",
                "right_wrist_yaw_link",
            ],
        },
    )


@configclass
class LWTerminationsCfg(TerminationsCfg):
    """LW Wheel checks external contact on the thighs and shanks. Leg disables that term."""

    thigh_shank_ground_contact = DoneTerm(
        func=mdp.thigh_shank_ground_contact,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["right_thigh_link", "left_thigh_link", "right_shank_link", "left_shank_link"],
            ),
            "threshold": 1.0,
        },
        time_out=False,
    )


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""

    pass


##
# Environment configuration
##


@configclass
class TrackingEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the reference tracking environment."""

    sim: sim_utils.SimulationCfg = sim_utils.SimulationCfg(physics=RobotLabPhysicsCfg())

    # Scene settings
    scene: MySceneCfg = MySceneCfg(num_envs=4096, env_spacing=2.5)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        """Post initialization."""
        # general settings
        self.decimation = 4
        self.episode_length_s = 10.0
        # simulation settings
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.scene.contact_forces.update_period = self.sim.dt

    def configure_lw_motion(self, *, track_ground_contact: bool = False):
        """Shared control and temporal layout for both LW transitions."""
        configure_lw_visuals(self.scene, self.sim)
        if self.events.physics_material is not None:
            self.events.physics_material = self.events.physics_material.replace(func=RandomizeLWMaterial)
        self.commands.motion.lw_motion = True
        self.commands.motion.initialize_reset_targets = True
        self.scene.contact_forces.history_length = self.decimation
        if track_ground_contact:
            self.scene.contact_forces.filter_prim_paths_expr = lw_contact_partners()
        self.observations.policy.history_length = 10
        self.observations.policy.flatten_history_dim = True
        self.observations.policy.history_order = "term"
        self.observations.policy.history_newest_first = False
        self.events.randomize_actuator_delays = EventTerm(
            func=mdp.randomize_lw_actuator_delays,
            mode="reset",
            params={"strategy": "random", "fixed_steps": {"legs": 0, "foots": 0, "wheels": 0}},
        )
