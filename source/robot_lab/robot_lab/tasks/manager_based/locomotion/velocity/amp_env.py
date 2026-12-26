# SPDX-License-Identifier: BSD-3-Clause
"""Native environment shared by ordinary and command-conditioned AMP training."""

import torch
from isaaclab.envs import ManagerBasedRLEnv


class AmpEnv(ManagerBasedRLEnv):
    """Apply reference states after command sampling, before native forward and observation updates."""

    def load_managers(self):
        super().load_managers()
        self.amp_rsi = None
        if self.cfg.amp_rsi is not None:
            from .mdp.amp_rsi import AmpRsi

            self.amp_rsi = AmpRsi(self, self.cfg.amp_rsi)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if self.amp_rsi is not None:
            if isinstance(env_ids, slice):
                env_ids = torch.arange(self.num_envs, device=self.device, dtype=torch.int32)[env_ids]
            if len(env_ids):
                self.amp_rsi.apply(self, env_ids)
