# SPDX-License-Identifier: BSD-3-Clause
import hashlib
import io
import unittest

import torch
from scripts.reinforcement_learning.rsl_rl.evaluation.policy import load_policy
from scripts.tests.test_lw_amp_combined_cfg import combined
from scripts.tests.test_lw_distil_checkpoint import build


def encode(state):
    buf = io.BytesIO()
    torch.save(state, buf)
    payload = buf.getvalue()
    return payload, hashlib.sha256(payload).hexdigest()


class PolicyTests(unittest.TestCase):
    @torch.no_grad()
    def test_student_and_normalization(self):
        runner, obs = build("leg", "student")
        policy = runner.get_inference_policy()
        expected = policy(obs)
        checkpoint = encode({"student_state_dict": policy.state_dict()})
        for tensor in policy.state_dict().values():
            tensor.zero_()
        restored = load_policy(runner, *checkpoint, "cpu")
        torch.testing.assert_close(restored(obs), expected, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "student"):
            load_policy(runner, *encode({"actor_state_dict": restored.state_dict()}), "cpu")

    @torch.no_grad()
    def test_actor_contract_and_digest(self):
        for kind in ("Dwaq", "Roa"):
            runner, obs = combined(kind, inference=True)
            alg = runner.alg
            state = {"actor_state_dict": alg.actor.state_dict(), "amp_contract": alg.contract}
            payload, digest = encode(state)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_policy(runner, payload + b"x", digest, "cpu")
            with self.assertRaises(ValueError):
                load_policy(runner, *encode(dict(state, amp_contract={})), "cpu")
            policy = load_policy(runner, payload, digest, "cpu")
            self.assertTrue(torch.isfinite(policy(obs)).all())
            self.assertIsNone(alg.expert)
            self.assertIsNone(alg.discriminator)
            self.assertFalse(alg.optimizer.state)
            with self.assertRaises(ValueError):
                load_policy(runner, *encode({"model_state_dict": policy.state_dict()}), "cpu")
