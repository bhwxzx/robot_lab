# SPDX-License-Identifier: BSD-3-Clause
"""Episode-local AMP history and unnormalized policy windows."""

from __future__ import annotations

import torch


class AmpReplay:
    """Build windows from consecutive post-action frames and keep a bounded replay ring."""

    def __init__(self, num_envs: int, history: int, width: int, capacity: int, device: str, *, conditioned=False):
        if min(history, width, capacity, num_envs) < 1:
            raise ValueError("AMP history, frame width, capacity and environment count must be positive")
        self.history = torch.zeros(num_envs, history, width, device=device)
        self.lengths = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.windows = torch.empty(capacity, history * width, device=device)
        self.commands = torch.empty(capacity, 2, device=device) if conditioned else None
        self.cursor = self.size = 0

    @torch.no_grad()
    def advance(
        self, frames: torch.Tensor, dones: torch.Tensor, final_obs, *, command=None, reward_mask=None, replay_mask=None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the valid-row mask and its complete windows before clearing finished histories."""
        if frames.shape != self.history[:, 0].shape or dones.shape != self.lengths.shape:
            raise ValueError("Expected one AMP frame and one done flag per environment")
        if (self.commands is None) != (command is None):
            raise ValueError("AMP replay command presence must match the configured replay type")
        done = dones.bool()
        terminal = final_obs.get("amp") if final_obs is not None else None
        if isinstance(terminal, torch.Tensor) and terminal.shape == frames.shape:
            frames = torch.where(done[:, None], terminal.to(frames), frames)
            valid = torch.isfinite(frames).all(1)
        else:
            # Post-reset observations are never terminal frames, even for a timeout.
            valid = ~done & torch.isfinite(frames).all(1)
        # Keep the original non-inference allocation so a later checkpoint load can clear it.
        self.history[:, :-1].copy_(self.history[:, 1:].clone())
        self.history[:, -1].copy_(frames)
        self.lengths.add_(1).clamp_max_(self.history.shape[1])
        ready = valid & (self.lengths == self.history.shape[1])
        if reward_mask is not None:
            ready &= reward_mask
        complete = self.history[ready].flatten(1)
        if command is None:
            self._insert(complete)
        else:
            selected = ready & replay_mask
            self._insert(self.history[selected].flatten(1), command[selected])
        clear = done | ~valid
        self.lengths.masked_fill_(clear, 0)
        self.history.masked_fill_(clear[:, None, None], 0.0)
        return ready, complete

    def _insert(self, windows: torch.Tensor, commands=None) -> None:
        capacity = len(self.windows)
        windows = windows[-capacity:]
        first = min(capacity - self.cursor, len(windows))
        for buffer, batch in ((self.windows, windows), (self.commands, commands)):
            if buffer is not None:
                batch = batch[-capacity:]
                buffer[self.cursor : self.cursor + first].copy_(batch[:first])
                buffer[: len(batch) - first].copy_(batch[first:])
        self.cursor = (self.cursor + len(windows)) % capacity
        self.size = min(self.size + len(windows), capacity)

    def sample_batch(self, size: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.size == 0:
            raise RuntimeError("No complete AMP history available")
        ids = torch.randint(self.size, (size,), device=self.windows.device)
        return self.windows[ids], None if self.commands is None else self.commands[ids]

    def sample(self, size: int) -> torch.Tensor:
        return self.sample_batch(size)[0]

    def clear_history(self) -> None:
        """Break continuity without discarding valid teacher windows."""
        self.history.zero_()
        self.lengths.zero_()

    def clear(self) -> None:
        self.clear_history()
        self.cursor = self.size = 0
