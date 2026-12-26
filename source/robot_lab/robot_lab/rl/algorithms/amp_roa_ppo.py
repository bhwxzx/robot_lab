# SPDX-License-Identifier: BSD-3-Clause
"""Only teacher rollouts participate in adversarial motion learning."""

from .amp_common import AmpMixin
from .roa_ppo import RoaPPO


class AmpRoaPPO(AmpMixin, RoaPPO):
    """Keep student distillation independent of AMP scoring, replay and optimization."""

    def _use_style(self) -> bool:
        return not self.student_rollout
