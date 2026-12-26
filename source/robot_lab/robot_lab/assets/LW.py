# SPDX-License-Identifier: Apache-2.0

"""LW articulation presets for Isaac Lab 3.1."""

from typing import TYPE_CHECKING, Literal

from isaaclab_isaacsim.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg
from isaaclab_newton.physics import NewtonCfg
from isaaclab_newton.sim.schemas import NewtonArticulationCfg
from isaaclab_ov.physics import OvPhysxCfg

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

LW_USD_PATH = f"{ISAACLAB_ASSETS_DATA_DIR}/Robots/LW/LW_description/LW.usd"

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


def _prepare_lw_collisions(robot):
    """Move the LW Xform collider schemas to their meshes in the spawned stage only."""
    from pxr import Usd, UsdGeom, UsdPhysics

    # Newton skips CollisionAPI on Xforms. Keep references, materials, local transforms
    # and the four body-level collision groups. Only open the collision instances.
    for name in LW_BODY_NAMES:
        branch = robot.GetChild(name).GetChild("collisions")
        if branch.IsInstance():
            branch.SetInstanceable(False)
        (collider,) = [p for p in Usd.PrimRange(branch) if p.HasAPI(UsdPhysics.CollisionAPI)]
        if collider.IsA(UsdGeom.Mesh):
            continue
        (mesh,) = [p for p in Usd.PrimRange(collider) if p.IsA(UsdGeom.Mesh)]
        approximation = UsdPhysics.MeshCollisionAPI(collider).GetApproximationAttr().Get()
        UsdPhysics.CollisionAPI.Apply(mesh)
        UsdPhysics.MeshCollisionAPI.Apply(mesh).CreateApproximationAttr(approximation)
        collider.RemoveAPI(UsdPhysics.MeshCollisionAPI)
        collider.RemoveAPI(UsdPhysics.CollisionAPI)


def _expand_lw_collision_groups(robot):
    """Keep the OvPhysX collision group slot available for environment isolation."""
    from pxr import UsdPhysics

    groups = {p.GetPath(): p for p in robot.GetChildren() if p.IsA(UsdPhysics.CollisionGroup)}
    if not groups:
        return
    members = {
        path: group.GetRelationship("collection:colliders:includes").GetTargets() for path, group in groups.items()
    }
    pairs = {
        tuple(sorted((a, b)))
        for path, group in groups.items()
        for other in group.GetRelationship("physics:filteredGroups").GetTargets()
        for a in members[path]
        for b in members[other]
        if a != b
    }
    if len(groups) != 4 or len(pairs) != 45:
        raise ValueError("Unexpected LW collision groups. Review the new USD before expanding its filters.")
    for a, b in sorted(pairs):
        body = robot.GetStage().GetPrimAtPath(a)
        UsdPhysics.FilteredPairsAPI.Apply(body).CreateFilteredPairsRel().AddTarget(b)
    for group in groups.values():
        group.SetActive(False)


@clone
def _spawn_lw(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Prepare the source prim before Isaac Lab replicates it across environments."""
    robot = spawn_from_usd_file(prim_path, cfg.usd_path, cfg, translation, orientation, **kwargs)
    sim = sim_utils.SimulationContext.instance()
    if sim is not None and isinstance(sim.cfg.physics, NewtonCfg):
        _prepare_lw_collisions(robot)
    elif sim is not None and isinstance(sim.cfg.physics, OvPhysxCfg):
        _expand_lw_collision_groups(robot)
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
