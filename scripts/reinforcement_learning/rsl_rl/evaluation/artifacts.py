# SPDX-License-Identifier: BSD-3-Clause
"""Load an immutable deployment artifact once and execute it on CPU."""

import hashlib
import io

import torch


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


class Artifact:
    def __init__(self, kind, payload, sha256, contract, onnx_contract=None):
        if digest(payload) != sha256:
            raise ValueError(f"{kind} artifact SHA-256 mismatch")
        self.kind = kind
        self.sha256 = sha256
        self.contract = contract
        self.width = contract["input_width"]
        if kind == "jit":
            self.module = torch.jit.load(io.BytesIO(payload), map_location="cpu").eval()
        elif kind == "onnx":
            import onnx
            import onnxruntime as ort
            from onnx_export_contract import _inspect_model, validate_onnx_export_contract

            profile = validate_onnx_export_contract(onnx_contract)
            info = _inspect_model(onnx.load_from_string(payload), profile)
            if (info["input_shape"][1], info["output_shape"][1]) != (self.width, contract["output_width"]):
                raise ValueError("ONNX graph shape mismatch")
            self.static = profile["batch_contract"] == "static_batch_1"
            options = ort.SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            self.session = ort.InferenceSession(payload, sess_options=options, providers=["CPUExecutionProvider"])
        else:
            raise ValueError("expected a JIT or ONNX artifact")

    @torch.inference_mode()
    def __call__(self, obs):
        if (obs.ndim != 2 or obs.shape[1] != self.width or len(obs) == 0
                or obs.dtype != torch.float32 or not torch.isfinite(obs).all()):
            raise ValueError("invalid deployment observation")
        x = obs.detach().cpu().contiguous()
        if self.kind == "jit":
            action = self.module(x)
        else:
            import numpy as np

            array = x.numpy()
            rows = [array[i:i+1] for i in range(len(x))] if self.static else [array]
            output = [self.session.run(["actions"], {"obs": row})[0] for row in rows]
            action = torch.from_numpy(np.concatenate(output, axis=0))
        if (not isinstance(action, torch.Tensor) or action.shape != (len(x), self.contract["output_width"])
                or action.dtype != torch.float32 or not torch.isfinite(action).all()):
            raise ValueError("invalid deployment action")
        return action.to(obs.device)
