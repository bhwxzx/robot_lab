# SPDX-License-Identifier: Apache-2.0
"""CPU sampling and checked publication for the 50 Hz LW reference format."""

from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from isaaclab.utils.math import quat_box_minus, quat_slerp
from robot_lab.assets.LW import LW_BODY_NAMES, LW_JOINT_NAMES, LW_USD_PATH
from robot_lab.tasks.manager_based.beyondmimic.mdp.motion_data import LWMotion

FPS = 50
DT = 1.0 / FPS
ROBOTS = {"LW_Leg": "leg", "LW_Wheel": "wheel"}
BACKENDS = ("ovphysx", "newton_mjwarp")
# Old USD traversal order, independent of the current backend's internal ordering.
_ARCHIVE = ("left_hip", "right_hip", "left_thigh", "right_thigh", "left_shank", "right_shank",
            "left_foot", "left_wheel", "right_foot", "right_wheel")
JOINTS = [part + "_joint" for part in _ARCHIVE]
BODIES = ["base_link", *(part + "_link" for part in _ARCHIVE)]
SHAPES = {"joint_pos": (10,), "joint_vel": (10,), "body_pos_w": (11, 3), "body_quat_w": (11, 4),
          "body_lin_vel_w": (11, 3), "body_ang_vel_w": (11, 3)}


@dataclass(frozen=True)
class Samples:
    """CPU float32 root link pose (XYZ, XYZW), COM twist and public joint states."""

    pose: torch.Tensor
    velocity: torch.Tensor
    joint_pos: torch.Tensor
    joint_vel: torch.Tensor

    def __len__(self):
        return len(self.pose)

    @classmethod
    def from_motion(cls, motion):
        return cls(torch.cat((motion.body_pos_w[:, 0], motion.body_quat_w[:, 0]), dim=1),
                   torch.cat((motion.body_lin_vel_w[:, 0], motion.body_ang_vel_w[:, 0]), dim=1),
                   motion.joint_pos, motion.joint_vel)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def asset_hashes():
    root = Path(LW_USD_PATH).resolve(strict=True).parent
    return {str(p.relative_to(root)): digest(p) for p in sorted(root.rglob("*.usd"))}


def _interpolate_quats(left, right, weight):
    # The two training references used float32 dots BEFORE normalization.
    # Keeping that near-coincident branch and sample grid also preserves endpoint velocities.
    dot = (left * right).sum(dim=1, keepdim=True).abs()
    hold = (1.0 - dot) < 4 * torch.finfo(left.dtype).eps
    a, b = (torch.nn.functional.normalize(q.double(), dim=1) for q in (left, right))
    return torch.where(hold, a, quat_slerp(a, b, weight.double()))


def read_csv(path, input_fps=60, frame_range=None, output_fps=FPS):
    """Read one headerless source once. Ranges are 1-based, inclusive before sampling."""
    if type(input_fps) is not int or input_fps <= 0 or output_fps != FPS:
        raise ValueError("expected positive integer input FPS and 50 Hz output")
    path = Path(path).resolve(strict=True)
    raw = path.read_bytes()
    if path.suffix.lower() != ".csv" or not raw or any(not row.strip() for row in raw.splitlines()):
        raise ValueError("expected a nonempty CSV without blank rows")
    values = np.loadtxt(io.BytesIO(raw), delimiter=",", comments=None, ndmin=2, dtype=np.float32)
    if values.shape[1] != 17 or not np.isfinite(values).all():
        raise ValueError("expected 17 finite CSV columns")
    if not np.allclose(np.linalg.norm(values[:, 3:7], axis=1), 1.0, atol=1e-5, rtol=0):
        raise ValueError("non-unit CSV quaternion")
    start, end = (1, len(values)) if frame_range is None else frame_range
    if type(start) is not int or type(end) is not int or not 1 <= start < end <= len(values):
        raise ValueError("invalid inclusive frame range")
    data = torch.from_numpy(values[start - 1:end])
    count = ((end - start) * FPS + input_fps - 1) // input_fps
    if count < 3:
        raise ValueError("at least three output samples required for angular velocity")
    duration = (end - start) / input_fps
    # Keep the original float32 phase arithmetic. Small changes at integer input
    # frames can select a different pair in the near-coincident SLERP branch.
    times = torch.arange(0, duration, DT, dtype=torch.float32, device="cpu")[:count]
    if len(times) != count:
        raise ValueError("incomplete time grid")
    index = times / duration * (end - start)
    low = index.long().clamp_max(len(data) - 2)
    left, right = data[low], data[low + 1]
    weight = (index - low).unsqueeze(1).clamp(0.0, 1.0)
    linear = left * (1.0 - weight) + right * weight
    quat = _interpolate_quats(left[:, 3:7], right[:, 3:7], weight)
    derivative = torch.gradient(linear, spacing=DT, dim=0)[0]
    omega = quat_box_minus(quat[2:], quat[:-2]) / (2 * DT)
    omega = torch.cat((omega[:1], omega, omega[-1:])).float()
    samples = Samples(torch.cat((linear[:, :3], quat.float()), dim=1),
                      torch.cat((derivative[:, :3], omega), dim=1),
                      linear[:, 7:].contiguous(), derivative[:, 7:].contiguous())
    if not all(torch.isfinite(x).all() for x in vars(samples).values()):
        raise ValueError("nonfinite resampled motion")
    source = dict(path=str(path), sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw), fps=input_fps,
                  frames=len(values), frame_range=[start, end], duration_s=duration)
    return samples, source


def read_motion(path, robot):
    """Use the same strict digest, shape and order checks as the training task."""
    path = Path(path).resolve(strict=True)
    manifest = json.loads(path.with_name("conversion_manifest.json").read_bytes())
    declared = manifest.get("robot")
    argv = manifest.get("conversion", {}).get("argv", [])
    if declared is None and "--robot" in argv:
        declared = argv[argv.index("--robot") + 1]
    if declared is not None and robot != declared:
        raise ValueError("robot does not match conversion manifest")
    return LWMotion(path, LW_BODY_NAMES)


def check_destination(path, *, suffix=".npz"):
    """Reserve an entire new folder per manifest. Never write into the source dataset."""
    path = Path(path).absolute()
    datasets = Path(__file__).resolve().parents[3] / "source/robot_lab/robot_lab/datasets"
    if path.suffix != suffix or ".." in path.parts or path != path.resolve():
        raise ValueError(f"use a {suffix} path without symlinks or parent traversal")
    if path.is_relative_to(datasets) or path.parent.exists():
        raise FileExistsError("use a new output directory outside the dataset")
    if not path.parent.parent.is_dir():
        raise FileNotFoundError(path.parent.parent)
    return path


def encode(states, frames):
    """Convert full public-order FK snapshots to the legacy on-disk layout."""
    if set(states) != set(SHAPES) or frames < 3:
        raise ValueError("incomplete LW motion")
    arrays = {"fps": np.array([FPS], dtype=np.int64)}
    joint_ids = [LW_JOINT_NAMES.index(name) for name in JOINTS]
    body_ids = [LW_BODY_NAMES.index(name) for name in BODIES]
    for key, shape in SHAPES.items():
        data = states[key]
        if data.shape != (frames, *shape) or data.dtype != np.float32 or not np.isfinite(data).all():
            raise ValueError(f"invalid LW snapshot: {key}")
        if key == "body_quat_w":
            if not np.allclose(np.linalg.norm(data, axis=-1), 1.0, atol=1e-5, rtol=0):
                raise ValueError("non-unit FK quaternion")
            data = data[..., [3, 0, 1, 2]]
        arrays[key] = np.ascontiguousarray(data[:, joint_ids if key.startswith("joint_") else body_ids])
    payload = io.BytesIO()
    np.savez(payload, **arrays)
    return payload.getvalue()


def publish(path, states, source, robot, physics, assets):
    """Write payload first, publish its manifest last, then verify the entire public-order readback."""
    path = check_destination(path)
    first, last = source["frame_range"]
    frames = ((last - first) * FPS + source["fps"] - 1) // source["fps"]
    payload = encode(states, frames)
    if digest(source["path"]) != source["sha256"] or assets != asset_hashes():
        raise ValueError("CSV or robot asset changed during conversion")
    manifest = dict(
        schema_version=1, robot=robot, physics=physics, input=source, robot_usd_files_sha256=assets,
        motion_format=dict(csv_header=False, csv_quaternion_order="xyzw", csv_joint_order=list(LW_JOINT_NAMES),
                           npz_quaternion_order="wxyz", npz_joint_order=JOINTS, npz_body_order=BODIES,
                           body_pose="link", body_velocity="com", coordinates="world_relative_to_env_origin"),
        conversion=dict(sampling="float32 [0,duration)", rotation="shortest SLERP with legacy 4-eps hold",
                        angular_velocity="world central difference with repeated edges", physics_steps=0),
        output=dict(file=path.name, sha256=hashlib.sha256(payload).hexdigest(), bytes=len(payload),
                    fps=FPS, frames=frames),
    )
    path.parent.mkdir(exist_ok=False)
    with path.open("xb") as stream:
        stream.write(payload)
    with path.with_name("conversion_manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
        stream.write("\n")
    loaded = read_motion(path, robot)
    for key, array in states.items():
        if not np.array_equal(getattr(loaded, key).numpy(), array):
            raise ValueError(f"readback mismatch: {key}")
    return manifest
