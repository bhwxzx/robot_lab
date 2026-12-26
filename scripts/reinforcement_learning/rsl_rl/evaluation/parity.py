# SPDX-License-Identifier: BSD-3-Clause
"""Numerical parity on identical inputs from a bounded window across reset."""

import copy
import math

import torch
from tensordict import TensorDict

from .artifacts import digest
from .contracts import MAX_ERROR


def tensor_sha256(tensor):
    return digest(tensor.detach().contiguous().cpu().numpy().tobytes())


def max_error(reference, actual, limit=MAX_ERROR):
    if (type(limit) not in (float, int) or not math.isfinite(limit)
            or not 0 <= limit <= MAX_ERROR or not reference.numel() or actual.shape != reference.shape
            or actual.dtype != torch.float32 or reference.dtype != torch.float32):
        raise ValueError("invalid LW parity tolerance, shape or dtype")
    error = (reference - actual).abs().amax().item()
    if not math.isfinite(error) or error > limit:
        raise ValueError(f"max absolute action error {error} exceeds {limit}")
    return error


class Corpus:
    """Clone the cached policy frames before the next simulation step mutates them."""

    def __init__(self, steps, reset_step, num_envs, limit=MAX_ERROR):
        if (any(type(n) is not int for n in (steps, reset_step, num_envs))
                or not 1 <= reset_step < steps <= 64 or not 1 <= num_envs <= 64
                or type(limit) not in (float, int) or not 0 <= limit <= MAX_ERROR):
            raise ValueError("invalid parity window")
        self.steps = steps
        self.reset_step = reset_step
        self.num_envs = num_envs
        self.limit = limit
        self.rows = []

    def add(self, observations, action):
        x = observations["policy"]
        if (len(self.rows) >= self.steps or x.ndim != 2 or x.shape[0] != self.num_envs
                or x.dtype != torch.float32 or action.dtype != torch.float32 or x.shape[1] == 0
                or action.shape != (self.num_envs, 10) or not torch.isfinite(x).all()
                or not torch.isfinite(action).all()):
            raise ValueError("invalid LW parity sample")
        self.rows.append((x.detach().to("cpu", copy=True), action.detach().to("cpu", copy=True)))

    @torch.inference_mode()
    def compare(self, policy, artifacts):
        if len(self.rows) != self.steps or set(artifacts) != {"jit", "onnx"}:
            raise ValueError("incomplete parity corpus or artifact pair")
        x, device_action = (torch.cat(seq) for seq in zip(*self.rows, strict=True))
        cpu = copy.deepcopy(policy).cpu().eval()
        action = cpu(TensorDict({"policy": x}, batch_size=[len(x)]))
        result = dict(sample_count=len(x), boundaries=[], observation_batch_sha256=tensor_sha256(x),
                      native_output_sha256=tensor_sha256(device_action),
                      native_device_to_cpu_max_abs_action_error=max_error(device_action, action, self.limit))
        for name, step in (("initial", 0), ("pre_reset", self.reset_step-1),
                           ("post_reset", self.reset_step), ("final", self.steps-1)):
            inputs, outputs = self.rows[step]
            result["boundaries"].append(dict(label=name, step=step, observation_sha256=tensor_sha256(inputs),
                                              native_output_sha256=tensor_sha256(outputs),
                                              input_shape=list(inputs.shape), output_shape=list(outputs.shape)))
        for kind, artifact in artifacts.items():
            actual = artifact(x)
            result[kind] = dict(input_shape=list(x.shape), output_shape=list(actual.shape), finite=True,
                                max_abs_action_error=max_error(action, actual, self.limit),
                                artifact_sha256=artifact.sha256, output_sha256=tensor_sha256(actual))
        return result
