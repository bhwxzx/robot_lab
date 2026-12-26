# SPDX-License-Identifier: BSD-3-Clause
"""Velocity queries on the LW Leg expert grid, independent of any legacy runner."""

from __future__ import annotations

import math
from collections import defaultdict

import torch

from robot_lab.rl.amp_data import AmpExpert


class CommandGridSampler:
    """Draw one bilinear neighbor, then one weighted clip at that grid point."""

    def __init__(self, commands, weights: torch.Tensor, stand_threshold: float):
        if not math.isfinite(stand_threshold) or stand_threshold < 0:
            raise ValueError("Expected a nonnegative finite stand threshold")
        self.stand_threshold = stand_threshold
        groups = defaultdict(list)
        for index, command in enumerate(commands):
            groups[command].append(index)
        xs = sorted({x for x, _ in groups})
        zs = sorted({z for _, z in groups})
        if (0, 0) not in groups or len(xs) * len(zs) != len(groups):
            raise ValueError("CommandAMP requires a rectangular vx/wz grid containing the origin")
        self.axes = tuple(weights.new_tensor(axis) for axis in (xs, zs))
        self.scale = tuple(max(map(abs, axis)) or 1.0 for axis in (xs, zs))
        ids = torch.full((len(xs), len(zs), max(map(len, groups.values()))), -1, dtype=torch.long)
        for i, x in enumerate(xs):
            for j, z in enumerate(zs):
                choices = groups[x, z]
                ids[i, j, : len(choices)] = torch.tensor(choices)
        self.ids = ids.to(weights.device)
        self.weights = weights[self.ids].masked_fill(self.ids < 0, 0.0)

    def validate(self, command: torch.Tensor) -> None:
        if command.ndim != 2 or command.shape[1] != 2:
            raise ValueError("Expected [N, 2] queries in vx, wz order")
        x, z = self.axes
        vx, wz = command.unbind(1)
        if not ((vx >= x[0]) & (vx <= x[-1]) & (wz >= z[0]) & (wz <= z[-1])).all():
            raise ValueError("Non-finite command or command outside the expert grid")

    @staticmethod
    def _neighbors(axis, value):
        hi = torch.searchsorted(axis, value.contiguous()).clamp_max(len(axis) - 1)
        lo = (hi - 1).clamp_min(0)
        span = axis[hi] - axis[lo]
        fraction = (value - axis[lo]) / torch.where(span > 0, span, 1.0)
        return lo, hi, fraction

    def sample_clip_ids(self, command: torch.Tensor) -> torch.Tensor:
        self.validate(command)
        standing = command.norm(dim=1) <= self.stand_threshold
        query = command.masked_fill(standing[:, None], 0.0)
        x, z = self.axes
        x0, x1, u = self._neighbors(x, query[:, 0])
        z0, z1, v = self._neighbors(z, query[:, 1])
        ix = torch.stack((x0, x0, x1, x1), dim=1)
        iz = torch.stack((z0, z1, z0, z1), dim=1)
        probs = torch.stack(((1 - u) * (1 - v), (1 - u) * v, u * (1 - v), u * v), dim=1)
        # A moving query next to zero must not produce a stationary demonstration.
        probs.masked_fill_(~standing[:, None] & (x[ix] == 0) & (z[iz] == 0), 0.0)
        corner = torch.multinomial(probs, 1)
        i, j = ix.gather(1, corner).squeeze(1), iz.gather(1, corner).squeeze(1)
        candidates = self.ids[i, j]
        if candidates.shape[1] == 1:
            return candidates[:, 0]
        choice = torch.multinomial(self.weights[i, j], 1)
        return candidates.gather(1, choice).squeeze(1)


class CommandAmpExpert(AmpExpert):
    conditioned = True

    def __init__(self, cfg: dict, step_dt: float, device: str):
        super().__init__(cfg, step_dt, device)
        self.grid = CommandGridSampler(self.commands, self.weights, cfg["amp_stand_threshold"])
        self.identity.update(
            command_axes=("vx", "wz"), command_scale=self.grid.scale, stand_threshold=self.grid.stand_threshold,
        )

    def sample_for_commands(self, command: torch.Tensor) -> torch.Tensor:
        # Window [1:H+1] of an H+1 segment. The discriminator labels it with the original query.
        starts = self.window_starts(self.grid.sample_clip_ids(command))
        return self.frames[starts[:, None] + 1 + self.offsets].flatten(1)
