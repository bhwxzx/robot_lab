# SPDX-License-Identifier: BSD-3-Clause
"""RSL-RL 6.x AMP-ROA interfaces."""

from dataclasses import MISSING

from isaaclab.utils import configclass

from .rl_amp_cfg import RslRlAmpBaseRunnerCfg
from .rl_roa_cfg import RslRlActorRoaCfg, RslRlAlgorithmRoaCfg


@configclass
class RslRlAlgorithmAmpRoaCfg(RslRlAlgorithmRoaCfg):
    class_name: str = "robot_lab.rl.algorithms.amp_roa_ppo:AmpRoaPPO"


@configclass
class RslRlOnPolicyRunnerAmpRoaCfg(RslRlAmpBaseRunnerCfg):
    class_name: str = "robot_lab.rl.runners.roa_runner:RoaRunner"
    use_velocity_estimation: bool = MISSING
    velocity_diagnostics: dict | None = MISSING
    amp_grad_pen_batch_size: int | None = MISSING
    actor: RslRlActorRoaCfg = MISSING
    algorithm: RslRlAlgorithmAmpRoaCfg = MISSING
