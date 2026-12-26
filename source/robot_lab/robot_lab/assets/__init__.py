# Copyright (c) 2024-2025 Ziqi Fan
# SPDX-License-Identifier: Apache-2.0

# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Package containing asset and sensor configurations."""

from pathlib import Path

ISAACLAB_ASSETS_DATA_DIR = str(Path(__file__).resolve().parents[2] / "data")
"""Project asset directory in the editable checkout."""
