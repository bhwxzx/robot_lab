# SPDX-License-Identifier: BSD-3-Clause
"""AMP sampling from the LW Leg heading-velocity release."""

from __future__ import annotations

import glob
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

FRAME_DIM = 22
_LAYOUT = [
    "base_linear_velocity_heading", "base_angular_velocity_heading",
    "joint_position_offset", "joint_velocity", "foot_position_base",
]
_JOINTS = [f"{side}_{part}_joint" for part in ("hip", "thigh", "shank", "foot") for side in ("right", "left")]
_NOMINAL = [0.0, 0.0, -0.4363, 0.4363, -2.234, 2.234, -0.4712, 0.4712]


def _continuous(frames: np.ndarray) -> bool:
    """Require a plausible seam separately for positions, velocities and feet."""
    for group in np.split(frames, [8, 16], axis=1):
        steps = np.linalg.norm(np.diff(group, axis=0), axis=1)
        if np.linalg.norm(group[-1] - group[0]) > max(1.0e-4, 1.5 * np.percentile(steps, 95)):
            return False
    return True


def motion_segment(motion: dict, step_dt: float, *, conditioned: bool = False) -> tuple[np.ndarray, bool]:
    """Resample inside the usable interval. Only CommandAMP retains heading velocities."""
    if (
        motion["FrameLayout"] != _LAYOUT or motion["RootVelocityFrame"] != "heading"
        or motion["RootVelocityPoint"] != "base_link" or motion["JointNames"] != _JOINTS
        or motion["FootNames"] != ["left_foot_link", "right_foot_link"]
        or motion["NominalJointPositions"] != _NOMINAL
    ):
        raise ValueError("Incompatible LW Leg frame layout, joint reference or foot order")
    frames = np.asarray(motion["Frames"], dtype=np.float32)
    dt = float(motion["FrameDuration"])
    if frames.ndim != 2 or frames.shape[1] != 28 or not np.isfinite(frames).all():
        raise ValueError("Expected finite 28-column motion frames")
    if not all(math.isfinite(v) and v > 0 for v in (dt, step_dt)):
        raise ValueError("Invalid motion or control period")
    if not conditioned:
        frames = frames[:, 6:28]
    if motion["ClipType"] == "episode" and motion["LoopMode"] == "Clamp":
        start, stop = motion["CruiseStart"], motion["BrakeStart"]
        if not 0 <= start < stop <= (len(frames) - 1) * dt + 1.0e-8:
            raise ValueError("Invalid cruise interval")
        frames = frames[math.ceil(start / dt - 1.0e-8) : math.ceil(stop / dt - 1.0e-8)]
    elif motion["ClipType"] != "stand" or motion["LoopMode"] != "Wrap":
        raise ValueError("Expected a clamped episode or a looping stand")
    if len(frames) < 2:
        raise ValueError("Empty or too short AMP clip")
    if not math.isclose(step_dt, dt):
        count = math.floor((len(frames) - 1) * dt / step_dt + 1.0e-8) + 1
        pos = np.minimum(np.arange(count) * step_dt / dt, len(frames) - 1)
        lo = pos.astype(np.int64)
        alpha = (pos - lo).astype(np.float32)[:, None]
        frames = frames[lo] + alpha * (frames[np.minimum(lo + 1, len(frames) - 1)] - frames[lo])
    return frames, not conditioned and motion["LoopMode"] == "Wrap" and len(frames) > 1 and _continuous(frames)


def motion_release(patterns: list[str], dataset_version: str) -> tuple[list[Path], dict[str, str], str]:
    """Resolve exactly one complete expert release, in the same order for AMP and RSI."""
    paths = sorted(Path(p) for pattern in patterns for p in glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No AMP expert files for {patterns}")
    root = paths[0].parent.parent
    checksums = (root / "SHA256SUMS").read_bytes()
    entries = (line.split(maxsplit=1) for line in checksums.decode().splitlines())
    manifest = {name: digest for digest, name in entries}
    expected = sorted(root / name for name in manifest if name.startswith("motion_amp_expert/"))
    if paths != expected or root.name != dataset_version:
        raise ValueError("AMP files must match the complete configured release")
    return paths, manifest, hashlib.sha256(checksums).hexdigest()


def phase_offsets(counts: torch.Tensor, phases: torch.Tensor) -> torch.Tensor:
    """Draw phase first, then a valid repetition. Counts can cover windows or individual reset frames."""
    draw = torch.rand(len(counts), device=counts.device) * phases
    phase = draw.long()
    repeats = 1 + (counts - 1 - phase) // phases
    return phase + (draw.frac() * repeats).long() * phases


class AmpExpert:
    """Select clips by MotionWeight, then select a stride phase and a valid start within the clip."""

    conditioned = False

    def __init__(self, cfg: dict, step_dt: float, device: str):
        self.commands = []
        self.history = cfg["amp_history_length"]
        preload = cfg["amp_num_preload_transitions"]
        if self.conditioned and preload:
            raise ValueError("CommandAMP samples on demand and requires zero preload")
        if self.history < 1 or preload < 0:
            raise ValueError("Invalid AMP history or preload count")
        paths, manifest, checksum = motion_release(cfg["amp_motion_files"], cfg["amp_dataset_version"])
        self.identity = dict(
            version=cfg["amp_dataset_version"], sha256=checksum, step_dt=step_dt,
            history=self.history, layout=_LAYOUT if self.conditioned else _LAYOUT[2:],
            sampling="command" if self.conditioned else "motion_weight",
            phase_balanced=cfg["amp_phase_balanced_sampling"],
        )
        weights, counts, phases, starts, segments = [], [], [], [], []
        offset = 0
        for path in paths:
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != manifest[f"motion_amp_expert/{path.name}"]:
                raise ValueError(f"AMP checksum mismatch in {path}")
            try:
                motion = json.loads(raw)
                frames, wrap = motion_segment(motion, step_dt, conditioned=self.conditioned)
                vx, vy, wz = motion["Command"]
                if vy != 0 or not math.isfinite(vx) or not math.isfinite(wz):
                    raise ValueError("Expected finite commands with zero lateral velocity")
                if (vx == wz == 0) != (motion["ClipType"] == "stand"):
                    raise ValueError("Only a standing clip can have a zero command")
                self.commands.append((vx, wz))
                weight = float(motion["MotionWeight"])
                # CommandAMP samples the post-step window from H+1 consecutive frames.
                count = len(frames) if wrap else len(frames) - self.history + 1 - int(self.conditioned)
                if count <= 0 or not math.isfinite(weight) or weight <= 0.0:
                    raise ValueError("Invalid clip length or MotionWeight")
                stride = 1
                if self.identity["phase_balanced"] and motion["ClipType"] == "episode":
                    steps = motion["StridePeriod"] / step_dt
                    stride = round(steps)
                    if stride < 1 or (self.conditioned and not math.isclose(steps, stride, rel_tol=1e-6)):
                        raise ValueError("Invalid stride period")
            except (KeyError, ValueError, TypeError) as exc:
                raise ValueError(f"Bad AMP motion {path}: {exc}") from exc
            starts.append(offset)
            counts.append(count)
            phases.append(min(count, stride))
            weights.append(weight)
            # Extend only a continuous stand. A single gather may never read the next clip.
            if wrap:
                frames = frames[np.arange(count + self.history - 1) % count]
            segments.append(frames)
            offset += len(frames)
        self.frames = torch.as_tensor(np.concatenate(segments), device=device)
        self.starts = torch.tensor(starts, device=device)
        self.counts = torch.tensor(counts, device=device)
        self.phases = torch.tensor(phases, device=device)
        self.weights = torch.tensor(weights, device=device)
        self.offsets = torch.arange(self.history, device=device)
        # Preselect starts, sharing the immutable backing frames across overlapping windows.
        self.preloaded = self.draw_starts(preload) if preload else None

    def draw_starts(self, size: int) -> torch.Tensor:
        if self.conditioned:
            raise ValueError("CommandAMP needs the policy's pre-action command")
        clips = torch.multinomial(self.weights, size, replacement=True)
        return self.window_starts(clips)

    def window_starts(self, clips: torch.Tensor) -> torch.Tensor:
        return self.starts[clips] + phase_offsets(self.counts[clips], self.phases[clips])

    def sample(self, size: int) -> torch.Tensor:
        if self.preloaded is None:
            starts = self.draw_starts(size)
        else:
            starts = self.preloaded[torch.randint(len(self.preloaded), (size,), device=self.frames.device)]
        return self.frames[starts[:, None] + self.offsets].flatten(1)
