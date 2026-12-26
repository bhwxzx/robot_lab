# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Package containing task implementations for various robotic environments."""

from isaaclab_tasks.utils import import_packages

# Only registration packages should run during CLI discovery. Gym loads the
# selected environment, MDP and agent configuration from their entry points.
import_packages(__name__, ["utils", ".mdp", ".motions"])
