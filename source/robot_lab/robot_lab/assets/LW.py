# SPDX-License-Identifier: Apache-2.0

"""LW articulation presets for Isaac Lab 3.1."""

import math
from functools import cache
from typing import TYPE_CHECKING, Literal

from isaaclab_isaacsim.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg

import isaaclab.sim as sim_utils
from isaaclab.actuators import DelayedPDActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd_file
from isaaclab.sim.utils import clone

from robot_lab.assets import ISAACLAB_ASSETS_DATA_DIR

if TYPE_CHECKING:
    import torch

    from isaaclab.assets import Articulation

ARMATURE_10010 = 0.0547115
ARMATURE_8009 = 0.01537228935
ARMATURE_4310 = 0.027759656

VISCOUS_FRICTION_10010 = 0.1828
VISCOUS_FRICTION_8009 = 0.07152
VISCOUS_FRICTION_4310 = 0.369

NATURAL_FREQ = 10 * 2.0 * 3.1415926535   # 10Hz
DAMPING_RATIO = 2.0

STIFFNESS_10010 = ARMATURE_10010 * NATURAL_FREQ**2   # 215.99
STIFFNESS_8009 = ARMATURE_8009 * NATURAL_FREQ**2
STIFFNESS_4310 = ARMATURE_4310 * NATURAL_FREQ**2     # 109.59

DAMPING_10010 = 2.0 * DAMPING_RATIO * ARMATURE_10010 * NATURAL_FREQ  # 13.75
DAMPING_8009 = 2.0 * DAMPING_RATIO * ARMATURE_8009 * NATURAL_FREQ   # 3.863
DAMPING_4310 = 2.0 * DAMPING_RATIO * ARMATURE_4310 * NATURAL_FREQ   # 6.977

LW_DESCRIPTION_DIR = f"{ISAACLAB_ASSETS_DATA_DIR}/Robots/LW/LW_description"
LW_URDF_PATH = f"{LW_DESCRIPTION_DIR}/LW.urdf"
LW_USD_PATH = f"{LW_DESCRIPTION_DIR}/usd/LW.usda"
LW_FILTERED_BODY_PAIRS = (("base_link", "right_thigh_link"), ("base_link", "left_thigh_link"))

# Match the policy action channels. Raw solver and sensor indices are backend-specific.
LW_LEG_JOINT_NAMES = tuple(f"{side}_{part}_joint" for part in ("hip", "thigh", "shank") for side in ("right", "left"))
LW_FOOT_JOINT_NAMES = ("right_foot_joint", "left_foot_joint")
LW_WHEEL_JOINT_NAMES = ("right_wheel_joint", "left_wheel_joint")
LW_POSITION_JOINT_NAMES = LW_LEG_JOINT_NAMES + LW_FOOT_JOINT_NAMES
LW_JOINT_NAMES = LW_POSITION_JOINT_NAMES + LW_WHEEL_JOINT_NAMES
LW_BODY_NAMES = ("base_link",) + tuple(name.removesuffix("_joint") + "_link" for name in LW_JOINT_NAMES)

LW_LEG_DEFAULT_JOINT_POS = dict(
    zip(LW_JOINT_NAMES, (0.0, 0.0, -0.4363, 0.4363, -2.234, 2.234, -0.4712, 0.4712, 0.0, 0.0), strict=True)
)
LW_WHEEL_DEFAULT_JOINT_POS = dict(
    zip(LW_JOINT_NAMES, (0.0, 0.0, 0.733, -0.733, -0.1745, 0.1745, 0.0, 0.0, 0.0, 0.0), strict=True)
)


def lw_body_prims(robot):
    """Find the converted LW rigid bodies, ignoring visual prims with matching names."""
    from pxr import Usd, UsdPhysics

    bodies = {}
    for prim in Usd.PrimRange(robot, Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdPhysics.CollisionGroup) or prim.GetRelationship("physics:filteredPairs").GetTargets():
            raise ValueError(f"Expected an unfiltered LW source, found filters at {prim.GetPath()}")
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            name = prim.GetName()
            if name in bodies:
                raise ValueError(f"Duplicate LW rigid body {name}")
            bodies[name] = prim
    if set(bodies) != set(LW_BODY_NAMES):
        raise ValueError(f"Unexpected LW body set: {sorted(bodies)}")
    return bodies


@cache
def _lw_body_paths():
    """Cache only relative path strings, independent of the lifetime of a simulation stage."""
    from pxr import Usd

    stage = Usd.Stage.Open(LW_USD_PATH)
    root = stage.GetDefaultPrim()
    if root.GetVariantSet("Physics").GetVariantSelection() != "physics":
        raise ValueError("LW requires the portable physics variant")
    return {name: str(prim.GetPath().MakeRelativePath(root.GetPath())) for name, prim in lw_body_prims(root).items()}


def lw_body_path(name: str, robot_path: str = "{ENV_REGEX_NS}/Robot") -> str:
    return f"{robot_path}/{_lw_body_paths()[name]}"


def lw_contact_partners() -> list[str]:
    """One column per body. Sensor filters select measured pairs without disabling collisions."""
    return [lw_body_path(name) for name in LW_BODY_NAMES]


def lw_ground_contact(sensor, body_ids, decimation: int, threshold: float) -> "torch.Tensor":
    """Check the external normal force in an LW scene containing only robot and terrain."""
    import torch

    if not math.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("Ground contact termination requires a finite, positive force threshold.")
    data = sensor.data
    net = data.net_normal_forces_w_history.torch
    if net.ndim != 4 or net.shape[1] < decimation or net.shape[-1] != 3:
        raise RuntimeError("Ground contact termination requires a full control-step contact history.")
    matrix = data.normal_force_matrix_w_history
    if matrix is None or matrix.torch.shape != (*net.shape[:-1], len(LW_BODY_NAMES), 3):
        raise RuntimeError("LW ground contact requires one partner column per robot body in every frame.")
    # Both backends store the newest frame first. Sum vectors before taking norms.
    external = net[:, :decimation, body_ids] - matrix.torch[:, :decimation, body_ids].sum(dim=-2)
    torch._assert_async(torch.isfinite(external).all(), "Non-finite LW ground contact force")
    return (external.norm(dim=-1) > threshold).flatten(1).any(dim=1)


def apply_lw_collision_filters(robot, pairs=LW_FILTERED_BODY_PAIRS):
    """Apply only to a spawned source prim, before scene replication."""
    from pxr import UsdPhysics

    bodies = lw_body_prims(robot)
    for a, b in pairs:
        UsdPhysics.FilteredPairsAPI.Apply(bodies[a]).CreateFilteredPairsRel().AddTarget(bodies[b].GetPath())


@clone
def _spawn_lw(prim_path, cfg, translation=None, orientation=None, **kwargs):
    robot = spawn_from_usd_file(prim_path, cfg.usd_path, cfg, translation, orientation, **kwargs)
    # At both nominal poses the single convex hulls overlap despite clearance between the original triangles.
    apply_lw_collision_filters(robot)
    return robot


def _delayed_pd(
    names: tuple[str, ...], *, effort: float, speed: float, kp: float, kd: float, delay: int = 3
) -> DelayedPDActuatorCfg:
    return DelayedPDActuatorCfg(
        joint_names_expr=list(names),
        actuator_effort_limit=effort,
        actuator_velocity_limit=speed,
        # Preserve authored limits. MJWarp does not enforce solver velocity clamps.
        joint_effort_limit=None,
        joint_velocity_limit=None,
        stiffness=kp,
        damping=kd,
        armature=0.01,
        min_delay=0,
        max_delay=delay,
    )


def make_lw_cfg(mode: Literal["leg", "wheel"] = "leg") -> ArticulationCfg:
    """Return independent settings, including mutable actuator groups, for one LW mode."""
    if mode not in ("leg", "wheel"):
        raise ValueError(f"Unknown LW mode {mode!r}")
    leg = mode == "leg"
    return ArticulationCfg(
        spawn=sim_utils.UsdFileCfg(
            func=_spawn_lw,
            usd_path=LW_USD_PATH,
            activate_contact_sensors=True,
            rigid_props=[
                sim_utils.UsdPhysicsRigidBodyCfg(rigid_body_enabled=True),
                PhysxRigidBodyCfg(
                    disable_gravity=False,
                    retain_accelerations=False,
                    linear_damping=0.0,
                    angular_damping=0.0,
                    max_linear_velocity=1000.0,
                    max_angular_velocity=1000.0,
                    max_depenetration_velocity=1.0,
                ),
            ],
            articulation_props=[
                PhysxArticulationCfg(
                    enabled_self_collisions=True, solver_position_iteration_count=8, solver_velocity_iteration_count=4
                ),
                NewtonArticulationCfg(self_collision_enabled=True),
            ],
        ),
        joint_ordering=LW_JOINT_NAMES,
        body_ordering=LW_BODY_NAMES,
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.72 if leg else 0.725),
            joint_pos=(LW_LEG_DEFAULT_JOINT_POS if leg else LW_WHEEL_DEFAULT_JOINT_POS).copy(),
            joint_vel={".*": 0.0},
        ),
        soft_joint_pos_limit_factor=0.9,
        actuators={
            "legs": _delayed_pd(LW_LEG_JOINT_NAMES, effort=120.0, speed=20.0, kp=90.0, kd=3.0, delay=3 if leg else 6),
            "foots": _delayed_pd(LW_FOOT_JOINT_NAMES, effort=27.0, speed=10.0, kp=28.0, kd=1.4),
            "wheels": _delayed_pd(LW_WHEEL_JOINT_NAMES, effort=40.0, speed=33.0, kp=0.0, kd=0.5),
        },
    )


def reset_lw_actuator_delays(
    robot: "Articulation",
    env_ids: "torch.Tensor | slice | None" = None,
    *,
    strategy: Literal["random", "fixed", "off"] = "random",
    fixed_steps: dict[str, int] | None = None,
) -> None:
    """Write one native lag per reset row and group, in physics steps.

    Call once after scene.reset, which clears the selected command histories.
    Keep the allocated max_delay unchanged when switching strategies.
    """
    import torch

    from isaaclab.actuators.newton import write_group_parameter

    if env_ids is None:
        env_ids = slice(None)
    if isinstance(env_ids, slice):
        count = len(range(robot.num_instances)[env_ids])
    else:
        if env_ids.ndim != 1 or env_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected one-dimensional int32/int64 environment indices")
        count = env_ids.numel()
    if not count:
        return

    groups = robot.cfg.actuators
    if strategy not in ("random", "fixed", "off"):
        raise ValueError(f"Unknown LW delay strategy: {strategy!r}")
    if strategy == "fixed" and (fixed_steps is None or fixed_steps.keys() != groups.keys()):
        raise ValueError(f"Expected fixed_steps for exactly {tuple(groups)}")

    # Validate every group before changing any live parameters.
    bounds = {}
    for name, cfg in groups.items():
        capacity = cfg.max_delay
        if type(capacity) is not int or type(cfg.min_delay) is not int or not 0 <= cfg.min_delay <= capacity:
            raise ValueError(f"Invalid LW delay bounds for {name}: {cfg.min_delay}, {capacity}")
        low, high = cfg.min_delay, capacity
        if strategy == "off":
            low = high = 0
        elif strategy == "fixed":
            low = high = fixed_steps[name]
            if type(low) is not int or not 0 <= low <= capacity:
                raise ValueError(f"Expected an integer delay for {name} in [0, {capacity}], got {low!r}")
        # Isaac Lab omits the native delay component for zero-capacity groups.
        if capacity:
            bounds[name] = (low, high)

    for name, (low, high) in bounds.items():
        if low == high:
            lag = torch.full((count, 1), low, device=robot.device, dtype=torch.int32)
        else:
            lag = torch.randint(low, high + 1, (count, 1), device=robot.device, dtype=torch.int32)
        write_group_parameter(
            robot.actuators, name, "delay", "delay_steps",
            values=lag.expand(-1, len(groups[name].joint_names_expr)), env_ids=env_ids,
        )


def lw_rated_joint_speeds(cfg: ArticulationCfg) -> tuple[float, ...]:
    """Rated speeds in policy order, independent of solver clamps and native PD telemetry."""
    speeds = {
        joint: group.actuator_velocity_limit
        for group in cfg.actuators.values()
        for joint in group.joint_names_expr
    }
    return tuple(speeds[name] for name in LW_JOINT_NAMES)


LW_LEG_CFG = make_lw_cfg("leg")
LW_WHEEL_CFG = make_lw_cfg("wheel")
