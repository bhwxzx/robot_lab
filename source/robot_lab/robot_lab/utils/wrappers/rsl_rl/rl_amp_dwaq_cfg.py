# SPDX-License-Identifier: BSD-3-Clause
"""RSL-RL 6.x AMP-DWAQ interfaces."""

from dataclasses import MISSING

from isaaclab.utils import configclass

from .rl_amp_cfg import RslRlAmpBaseRunnerCfg
from .rl_dwaq_cfg import RslRlActorDwaqCfg, RslRlAlgorithmDwaqCfg


@configclass
class RslRlAlgorithmAmpDwaqCfg(RslRlAlgorithmDwaqCfg):
    class_name: str = "robot_lab.rl.algorithms.amp_dwaq_ppo:AmpDwaqPPO"


@configclass
class RslRlOnPolicyRunnerAmpDwaqCfg(RslRlAmpBaseRunnerCfg):
    actor: RslRlActorDwaqCfg = MISSING
    algorithm: RslRlAlgorithmAmpDwaqCfg = MISSING
