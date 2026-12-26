# SPDX-License-Identifier: BSD-3-Clause
import unittest

import torch

from scripts.reinforcement_learning.rsl_rl.evaluation.artifacts import Artifact, digest
from scripts.reinforcement_learning.rsl_rl.evaluation.parity import Corpus, max_error, tensor_sha256


class Echo(torch.nn.Module):
    def forward(self, obs):
        return obs["policy"][:, :10]


class ParityTests(unittest.TestCase):
    def test_invalid_input_or_error_never_passes(self):
        x = torch.zeros(4, 10)
        for value, limit in ((x.double(), 1e-5), (x[:1], 1e-5), (x+1.01e-5, 1e-5), (x, 1.01e-5),
                             (x+float("nan"), 1e-5), (x, float("nan")), (x, -1.)):
            with self.assertRaises(ValueError):
                max_error(x, value, limit)
        for args in ((1, 1, 4), (4, 0, 4), (65, 2, 1), (32, 16, 65), (4, 2, True), (32, 16, 4, 1e-4)):
            with self.assertRaises(ValueError):
                Corpus(*args)

    def test_frozen_inputs_and_all_four_boundaries(self):
        corpus = Corpus(32, 16, 4)
        x = torch.zeros(4, 12)
        for i in range(32):
            x.fill_(i)
            corpus.add({"policy": x}, x[:, :10])
        x.fill_(99)
        class Loaded:
            sha256 = "0"*64

            def __call__(self, x):
                return x[:, :10]

        artifacts = {"onnx": Loaded(), "jit": Loaded()}
        parity = corpus.compare(Echo(), artifacts)
        self.assertEqual(parity["sample_count"], 128)
        self.assertEqual([b["step"] for b in parity["boundaries"]], [0, 15, 16, 31])
        self.assertEqual(parity["boundaries"][2]["observation_sha256"], tensor_sha256(torch.full_like(x, 16)))
        with self.assertRaises(ValueError):
            corpus.compare(Echo(), {"jit": artifacts["jit"]})
        corpus.rows[0][1][2, 0] += .01
        with self.assertRaisesRegex(ValueError, "exceeds"):
            corpus.compare(Echo(), artifacts)

    def test_partial_corpus_and_nonfinite_observations(self):
        corpus = Corpus(32, 16, 4)
        with self.assertRaises(ValueError):
            corpus.compare(Echo(), {})
        with self.assertRaises(ValueError):
            corpus.add({"policy": torch.full((4, 12), float("nan"))}, torch.zeros(4, 10))

    def test_loaded_jit_rejects_wrong_width_dtype_rank_and_nonfinite_output(self):
        import io
        buffer = io.BytesIO()
        torch.jit.save(torch.jit.script(torch.nn.Linear(12, 10).eval()), buffer)
        data = buffer.getvalue()
        model = Artifact("jit", data, digest(data), dict(input_width=12, output_width=10))
        for x in (torch.zeros(4, 13), torch.zeros(4, 12).double(), torch.zeros(0, 12), torch.ones(12),
                  torch.full((4, 12), float("inf"))):
            with self.assertRaises(ValueError):
                model(x)
        for bad in (torch.zeros(4, 9), torch.full((4, 10), float("nan"))):
            model.module = lambda x: bad
            with self.assertRaises(ValueError):
                model(torch.zeros(4, 12))
