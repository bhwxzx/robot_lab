# Copyright (c) 2022-2024, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""Resolve each policy family only when requested by a task."""

from importlib import import_module

from isaaclab_rl import rsl_rl as _native

_FAMILIES = {
    "Dwaq": "rl_dwaq_cfg",
    "Amp": "rl_amp_cfg",
    "AmpDwaq": "rl_amp_dwaq_cfg",
    "AmpRoa": "rl_amp_roa_cfg",
    "Roa": "rl_roa_cfg",
}


def __getattr__(name: str):
    for family, module in _FAMILIES.items():
        if name in (f"RslRl{prefix}{family}Cfg" for prefix in ("Actor", "Algorithm", "OnPolicyRunner", "ActorCritic")):
            return getattr(import_module(f".{module}", __name__), name)
    return getattr(_native, name)
