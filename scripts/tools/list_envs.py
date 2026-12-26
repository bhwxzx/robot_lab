# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""List tasks registered through Isaac Lab's project entry points."""

import sys

from isaaclab.cli.commands.list_envs import command_list_envs

if __name__ == "__main__":
    command_list_envs(sys.argv[1:])
