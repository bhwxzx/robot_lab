# SPDX-License-Identifier: BSD-3-Clause
"""Keep the RSL-RL learning loop and align its next iteration with ROA's controller schedule."""

from rsl_rl.runners import OnPolicyRunner

from robot_lab.rl.velocity_diagnostics import VelocityDiagnosticConfig, critic_diagnostic_layout


class RoaRunner(OnPolicyRunner):
    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        super().__init__(env, train_cfg, log_dir, device)
        config = self.cfg.get("velocity_diagnostics")
        if config is not None and self.alg.actor.use_velocity_estimation:
            self.alg.diagnostics = (
                VelocityDiagnosticConfig(**config), critic_diagnostic_layout(env, self.alg.actor)
            )

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        infos = super().load(path, load_cfg, strict, map_location)
        if load_cfg is None or load_cfg.get("iteration", False):
            # Official checkpoints record the completed iteration in iter. ROA stores the next one too.
            self.current_learning_iteration = self.alg.counter
        return infos
