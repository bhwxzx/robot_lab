# SPDX-License-Identifier: BSD-3-Clause
"""Batched motion rewards with the recorded DWAQ behavior code."""

from .amp_common import AmpMixin
from .dwaq_ppo import DwaqPPO


class AmpDwaqPPO(AmpMixin, DwaqPPO):
    """DWAQ owns the PPO and VAE losses. AMP only adds the independent discriminator."""
