"""LW Leg Flat CommandAMP training environment."""

import torch
from isaaclab.envs import ManagerBasedRLEnv

from .command_amp_rsi import CommandAmpRsi


class LWLegCommandAmpEnv(ManagerBasedRLEnv):
    """Apply reference states after reset randomization and the command manager's resampling."""

    def load_managers(self):
        super().load_managers()
        cfg = self.cfg.command_amp_rsi
        self.rsi_manager = CommandAmpRsi(self, cfg) if cfg and cfg["probability"] else None

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if self.rsi_manager is not None:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
            self.rsi_manager.apply(self, ids)
