from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg

from robot_lab.assets.LW import lw_ground_contact

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def base_illegal_contact(env: ManagerBasedRLEnv, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Terminate on a base-to-terrain contact in any physics sample of the control period."""
    return lw_ground_contact(env.scene.sensors[sensor_cfg.name], sensor_cfg.body_ids, env.cfg.decimation, threshold)
