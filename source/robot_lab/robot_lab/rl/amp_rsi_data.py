# SPDX-License-Identifier: BSD-3-Clause
"""Load paired LW reference states without importing the simulator or the legacy RSL-RL package."""

import hashlib
import io
import json
import math
from importlib.resources import files
from pathlib import Path

import numpy as np
import torch

from robot_lab.rl.amp_data import motion_release, phase_offsets
from robot_lab.rl.command_amp_data import CommandGridSampler


def rsi_settings(agent: dict) -> dict | None:
    """Build the reset configuration from the resolved runner settings. Zero requires no data."""
    probability = agent["amp_rsi_probability"]
    if type(probability) not in (int, float) or not 0 <= probability <= 1:
        raise ValueError("amp_rsi_probability must be between 0 and 1")
    if probability == 0:
        return None
    path = agent["amp_rsi_path"]
    package = Path(path).expanduser() if path else Path(str(files("robot_lab").joinpath(
        "datasets", "LW", agent["amp_rsi_dataset_version"]
    )))
    settings = {
        "package": str(package.resolve()),
        "motion_files": list(agent["amp_motion_files"]),
        "dataset_version": agent["amp_dataset_version"],
        "stand_threshold": agent["amp_stand_threshold"],
        "probability": probability,
    }
    for key in ("phase_balanced_sampling", "cruise_only", "ground_clearance", "max_support_gap",
                "max_resample_attempts", "terrain_step_threshold"):
        settings[key] = agent["amp_rsi_" + key]
    if not 0 <= settings["ground_clearance"] <= settings["max_support_gap"] < math.inf:
        raise ValueError("RSI requires 0 <= ground_clearance <= max_support_gap")
    if not 0 < settings["terrain_step_threshold"] < math.inf:
        raise ValueError("amp_rsi_terrain_step_threshold must be positive and finite")
    if type(settings["max_resample_attempts"]) is not int or settings["max_resample_attempts"] < 1:
        raise ValueError("amp_rsi_max_resample_attempts must be a positive integer")
    if any(type(settings[k]) is not bool for k in ("phase_balanced_sampling", "cruise_only")):
        raise ValueError("RSI phase and cruise options must be boolean")
    return settings


_STATE_SHAPES = {
    "root_pos": (3,), "root_quat": (4,), "root_lin_vel": (3,), "root_ang_vel": (3,),
    "joint_pos": (8,), "joint_vel": (8,), "foot_pos": (2, 3), "foot_quat": (2, 4),
    "foot_contact": (2,),
}


def _checked_bytes(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"AMP RSI checksum mismatch: {path}")
    return data


class AmpReferenceStates:
    """Preload matching NPZ states once. Frame indices here are independent of discriminator window starts."""

    def __init__(self, cfg, step_dt, device):
        package = Path(cfg["package"])
        if not (package / "manifest.json").is_file():
            raise FileNotFoundError(
                f"Missing AMP RSI package at {package}. Set agent.amp_rsi_path or agent.amp_rsi_probability=0."
            )
        sums = {name: digest for digest, name in (
            line.split(maxsplit=1) for line in (package / "SHA256SUMS").read_text().splitlines()
        )}
        manifest = json.loads(_checked_bytes(package / "manifest.json", sums["manifest.json"]))
        if manifest["format_version"] != "lw_rsi_v1" or manifest["source_release"] != cfg["dataset_version"]:
            raise ValueError("RSI package does not match the AMP dataset version")
        if not math.isclose(step_dt, manifest["frame_duration"]):
            raise ValueError("RSI requires the same control timestep as the paired AMP frames")
        self.joint_names = manifest["joint_names"]
        self.foot_names = manifest["foot_names"]
        if len(set(self.joint_names)) != 8 or self.foot_names != ["left_foot_link", "right_foot_link"]:
            raise ValueError("Unexpected LW RSI joint or foot layout")

        paths, hashes, source_digest = motion_release(cfg["motion_files"], cfg["dataset_version"])
        if source_digest != manifest["source_sha256sums"]:
            raise ValueError("RSI source checksums differ from the configured AMP release")
        self.identity = {
            "manifest": sums["manifest.json"], "source": source_digest,
            **{k: v for k, v in cfg.items() if k not in ("package", "motion_files")},
        }
        records = {c["amp_file"]: c for c in manifest["trajectories"]}
        if (len(records) != manifest["clips"] or len(paths) != len(records)
                or {f.name for f in paths} != records.keys()):
            raise ValueError("Expected one RSI recording per active AMP clip")
        commands, weights = [], []
        states = {key: [] for key in _STATE_SHAPES}
        lengths, phases = [], []
        for path in paths:
            record = records[path.name]
            # Check the actual files used by the discriminator, including the standing clip.
            if record["amp_sha256"] != hashes[f"motion_amp_expert/{path.name}"]:
                raise ValueError(f"Wrong source hash for {path.name}")
            _checked_bytes(path, record["amp_sha256"])
            name = record["file"]
            if name != f"motion_rsi/{path.stem}.npz" or record["sha256"] != sums[name]:
                raise ValueError(f"Invalid RSI file pairing for {path.name}")
            data = _checked_bytes(package / name, record["sha256"])
            with np.load(io.BytesIO(data), allow_pickle=False) as clip:
                vx, vy, wz = record["command"]
                stand = vx == wz == 0
                weight = float(clip["MotionWeight"])
                if vy != 0 or not all(map(math.isfinite, (vx, wz, weight))) or weight <= 0:
                    raise ValueError(f"Invalid RSI command or weight for {path.name}")
                expected = {
                    "FormatVersion": manifest["format_version"], "SourceAMPFile": path.name,
                    "SourceAMPSHA256": record["amp_sha256"], "SourceRelease": manifest["source_release"],
                    "SourceURDFSHA256": manifest["urdf_sha256"], "Command": record["command"],
                    "ClipType": "stand" if stand else "episode", "FrameDuration": manifest["frame_duration"],
                    "WorldFrame": "Z-up", "RootVelocityFrame": "world", "RootVelocityPoint": "base_link", "QuaternionOrder": "wxyz",
                    "RotationConvention": "link_to_world", "JointNames": self.joint_names, "FootNames": self.foot_names,
                }
                for key, value in expected.items():
                    if clip[key].tolist() != value:
                        raise ValueError(f"Unexpected RSI {key} for {path.name}")

                n = record["frames"]
                time = clip["time"]
                if time.shape != (n,) or not np.allclose(time, np.arange(n) * step_dt, rtol=0, atol=1e-8):
                    raise ValueError(f"Invalid RSI frame times for {path.name}")
                start, end, stride = 0, n, 1
                if not stand:
                    if cfg["cruise_only"]:
                        start = math.ceil(float(clip["CruiseStart"]) / step_dt - 1e-8)
                        end = math.ceil(float(clip["BrakeStart"]) / step_dt - 1e-8)
                    period = float(clip["StridePeriod"]) / step_dt
                    stride = round(period)
                    if not (0 <= start < end <= n and 0 < stride <= end - start and math.isclose(period, stride)):
                        raise ValueError(f"Invalid RSI cruise interval or stride for {path.name}")
                commands.append((vx, wz))
                weights.append(weight)
                lengths.append(end - start)
                phases.append(stride if cfg["phase_balanced_sampling"] else 1)
                for key, shape in _STATE_SHAPES.items():
                    array = clip[key]
                    if array.shape != (n, *shape) or not np.isfinite(array).all():
                        raise ValueError(f"Invalid {key} for {path.name}")
                    if key.endswith("_quat") and not np.allclose(np.linalg.norm(array, axis=-1), 1, atol=1e-6):
                        raise ValueError(f"Invalid quaternion for {path.name}")
                    if key.endswith("_quat"):
                        # Both the root and the feet enter Isaac Lab in XYZW order.
                        array = array[..., [1, 2, 3, 0]]
                    if key == "foot_contact" and (array.dtype != np.bool_ or not array.any(axis=1).all()):
                        raise ValueError(f"Invalid planned support for {path.name}")
                    states[key].append(array[start:end].astype(np.bool_ if key == "foot_contact" else np.float32))

        self.grid = CommandGridSampler(commands, torch.tensor(weights, device=device), cfg["stand_threshold"])
        self.lengths = torch.tensor(lengths, device=device)
        self.starts = self.lengths.cumsum(0) - self.lengths
        self.phases = torch.tensor(phases, device=device)
        self.states = {k: torch.as_tensor(np.concatenate(parts), device=device) for k, parts in states.items()}

    def sample(self, commands: torch.Tensor) -> dict[str, torch.Tensor]:
        clips = self.grid.sample_clip_ids(commands)
        indices = self.starts[clips] + phase_offsets(self.lengths[clips], self.phases[clips])
        return {key: data[indices] for key, data in self.states.items()}
