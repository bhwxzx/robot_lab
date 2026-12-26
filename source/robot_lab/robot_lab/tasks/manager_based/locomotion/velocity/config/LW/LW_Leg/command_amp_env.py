"""LW Leg Flat CommandAMP training environment."""

from isaaclab.envs import ManagerBasedRLEnv


class LWLegCommandAmpEnv(ManagerBasedRLEnv):
    """Use native resets for the explicit zero-RSI configuration."""

    def load_managers(self):
        cfg = self.cfg.command_amp_rsi
        if cfg and cfg["probability"] != 0:
            raise NotImplementedError("Native CommandAMP RSI is pending. Set agent.amp_rsi_probability=0 explicitly.")
        super().load_managers()
