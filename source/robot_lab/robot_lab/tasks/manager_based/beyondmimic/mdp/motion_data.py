# SPDX-License-Identifier: Apache-2.0
"""Read the two original LW conversion manifest formats into public articulation order."""

import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import torch

from robot_lab.assets.LW import LW_BODY_NAMES, LW_JOINT_NAMES


# Both legacy exporters wrote in the USD's traversal order, including the
# left wheel before the right foot. The CSV and the 3.1 asset use public order.
_NATIVE = ("left_hip", "right_hip", "left_thigh", "right_thigh", "left_shank", "right_shank",
           "left_foot", "left_wheel", "right_foot", "right_wheel")
_FIELDS = {"joint_pos": (10,), "joint_vel": (10,), "body_pos_w": (11, 3), "body_quat_w": (11, 4),
           "body_lin_vel_w": (11, 3), "body_ang_vel_w": (11, 3)}


def _indices(fmt, body_names):
    if fmt.get("npz_quaternion_order") != "wxyz":
        raise ValueError("LW archive must declare WXYZ quaternions")
    if "npz_native_joint_order" in fmt:
        joints = fmt["npz_native_joint_order"]
        bodies = ["base_link" if name == "base_link" else name + "_link" for name in fmt["npz_native_body_order"]]
    else:
        joints, bodies = fmt["npz_joint_order"], fmt["npz_body_order"]
    if (joints != [name + "_joint" for name in _NATIVE]
            or bodies != ["base_link", *(name + "_link" for name in _NATIVE)]):
        raise ValueError("unexpected LW archive joint or body order")
    if (not body_names or body_names[0] != "base_link" or len(set(body_names)) != len(body_names)
            or not set(body_names) <= set(LW_BODY_NAMES)):
        raise ValueError("expected unique LW tracking bodies starting with base_link")
    return [joints.index(name) for name in LW_JOINT_NAMES], [bodies.index(name) for name in body_names]


class LWMotion:
    """Joints in LW_JOINT_NAMES order, bodies in configured order, orientations XYZW."""

    def __init__(self, path, body_names, *, device="cpu", step_dt=0.02):
        path = Path(path)
        manifest = json.loads(path.with_name("conversion_manifest.json").read_text())
        payload = path.read_bytes()
        self.sha256 = hashlib.sha256(payload).hexdigest()
        try:
            if self.sha256 != manifest["output"]["sha256"]:
                raise ValueError("LW motion SHA-256 mismatch")
            joints, bodies = _indices(manifest["motion_format"], body_names)
        except (KeyError, TypeError) as exc:
            raise ValueError("invalid LW conversion manifest") from exc
        with np.load(io.BytesIO(payload), allow_pickle=False) as data:
            if set(data.files) != {"fps", *_FIELDS}:
                raise ValueError("invalid LW motion fields")
            fps = data["fps"]
            if fps.shape != (1,) or fps.item() != 50 or not math.isclose(fps.item() * step_dt, 1.0):
                raise ValueError("LW motion requires a matching 50 Hz control rate")
            self.fps = fps[0]
            frames = None
            for name, shape in _FIELDS.items():
                values = data[name]
                if values.ndim != len(shape) + 1 or len(values) < 2:
                    raise ValueError(f"invalid LW motion shape: {name}")
                if frames is None:
                    frames = len(values)
                if (values.shape != (frames, *shape) or values.dtype != np.float32
                        or not np.isfinite(values).all()):
                    raise ValueError(f"invalid LW motion array: {name}")
                if name == "body_quat_w":
                    if not np.allclose(np.linalg.norm(values, axis=-1), 1.0, atol=1e-5, rtol=0):
                        raise ValueError("non-unit LW reference quaternion")
                    values = values[..., [1, 2, 3, 0]]
                columns = joints if name.startswith("joint_") else bodies
                setattr(self, name, torch.as_tensor(np.ascontiguousarray(values[:, columns]), device=device))
        self.time_step_total = frames
