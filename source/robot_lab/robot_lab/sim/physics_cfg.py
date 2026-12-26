# SPDX-License-Identifier: Apache-2.0

"""Project physics choices, independent of viewer and sensor rendering."""

from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg
from isaaclab_ov.physics import OvPhysxCfg

from isaaclab.utils import configclass
from isaaclab_tasks.utils import PresetCfg


@configclass
class RobotLabPhysicsCfg(PresetCfg):
    """Use as the physics field of a task's SimulationCfg."""

    ovphysx = OvPhysxCfg(gpu_max_rigid_patch_count=10 * 2**15)
    newton_mjwarp = NewtonCfg(
        # Let Newton collide against terrain triangles. MuJoCo treats a mesh as a convex hull.
        solver_cfg=MJWarpSolverCfg(njmax=1000, nconmax=300, use_mujoco_contacts=False),
        collision_cfg=NewtonCollisionPipelineCfg(max_triangle_pairs=2_500_000),
        num_substeps=2,
    )
    default = ovphysx
