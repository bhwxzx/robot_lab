# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Run the Isaac Lab random agent with the selected task presets."""

import warp as wp

# Configure Warp before importing any module that defines its kernels.
wp.config.enable_backward = False

from isaaclab.cli import load_external_tasks  # noqa: E402
from isaaclab_rl.entrypoints import run_random_agent_cli  # noqa: E402

if __name__ == "__main__":
    load_external_tasks()
    raise SystemExit(run_random_agent_cli())
