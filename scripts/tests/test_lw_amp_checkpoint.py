# SPDX-License-Identifier: BSD-3-Clause
"""In-memory AMP checkpoint and inference export checks, with no optimization."""

import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import onnx
import torch
from onnx.reference import ReferenceEvaluator

from robot_lab.rl.amp_rsi_data import AmpReferenceStates, rsi_settings
from scripts.tests.test_lw_amp_algorithm import LWFlatAmpRunnerCfg, build


def checkpoint(runner):
    output = io.BytesIO()
    runner.current_learning_iteration = 17
    with patch.object(runner.logger, "save_model"):
        runner.save(output, infos={"synthetic": True})
    output.seek(0)
    return output


class AmpCheckpointTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_full_resume_and_dataset_identity(self):
        source, obs = build()
        src = source.alg
        # Previously accepted time-first checkpoints describe the same logical frames.
        self.assertEqual(src.contract["actor"], (10, 39))
        self.assertEqual(src.contract["critic"], (10, 48))
        self.assertEqual(src.contract["layout"], "time_oldest_first")
        src.train_mode()
        src.discriminator.normalizer.update(torch.randn(8, 220), src.expert.sample(8))
        src.disc_optimizer.param_groups[0]["lr"] = 7e-5
        src.optimizer.param_groups[0]["lr"] = 9e-4
        saved = checkpoint(source)
        target, _ = build()
        dst = target.alg
        with torch.inference_mode():
            dst.train_mode()
            for _ in range(10):
                dst.replay.advance(obs["amp"], torch.zeros(4), None)
            self.assertEqual(dst.replay.size, 4)
        self.assertEqual(target.load(saved, map_location="cpu"), {"synthetic": True})
        self.assertEqual(target.current_learning_iteration, 17)
        self.assertEqual(dst.learning_rate, 9e-4)
        self.assertEqual(dst.disc_optimizer.param_groups[0]["lr"], 7e-5)
        self.assertEqual(dst.replay.size, 0)
        self.assertFalse(dst.replay.lengths.any())
        for name in ("actor", "critic", "discriminator"):
            torch.testing.assert_close(getattr(src, name).state_dict(), getattr(dst, name).state_dict())
        dst.disc_optimizer.param_groups[0]["lr"] = 1e-4
        dst.optimizer.param_groups[0]["lr"] = 1e-3
        saved.seek(0)
        target.load(saved, load_cfg={**dst.get_default_load_cfg(), "optimizer": False}, map_location="cpu")
        self.assertEqual(dst.disc_optimizer.param_groups[0]["lr"], 1e-4)
        self.assertEqual(dst.optimizer.param_groups[0]["lr"], 1e-3)
        saved.seek(0)
        altered = torch.load(saved, weights_only=True)
        altered["amp_data"]["sha256"] = "wrong"
        with self.assertRaisesRegex(ValueError, "motion release"):
            dst.load(altered)
        self.assertFalse(src.disc_optimizer.state or dst.disc_optimizer.state)

    def test_reference_resume_identity_and_policy_only(self):
        cfg = rsi_settings(LWFlatAmpRunnerCfg().to_dict())
        reset = SimpleNamespace(cfg=cfg, data=AmpReferenceStates(cfg, .02, "cpu"))
        source, _ = build(rsi=.5, reset=reset)
        source.alg.train_mode()
        saved = checkpoint(source)
        restored, _ = build(rsi=.5, reset=reset)
        self.assertEqual(restored.load(saved, map_location="cpu"), {"synthetic": True})
        self.assertEqual(restored.alg.expert.identity["rsi"], reset.data.identity)
        saved.seek(0)
        wrong = torch.load(saved, weights_only=True)
        wrong["amp_data"]["rsi"]["manifest"] = "another release"
        with self.assertRaisesRegex(ValueError, "motion release"):
            restored.alg.load(wrong)
        disabled, _ = build(rsi=0.)
        with self.assertRaisesRegex(ValueError, "motion release"):
            disabled.alg.load(source.alg.save())
        mismatched, _ = build(rsi=1., reset=reset)
        with self.assertRaisesRegex(ValueError, "RSI settings"):
            mismatched.alg.train_mode()
        policy, _ = build(inference=True)
        policy.alg.load(wrong, {"actor": True})
        self.assertIsNone(policy.alg.expert)
        self.assertIsNone(policy.alg.rsi_identity)

    def test_command_resume_and_incompatible_layout(self):
        source, obs = build(command=True, velocity=False)
        src = source.alg
        src.train_mode()
        src.discriminator.normalizer.update(torch.rand(3, 280), torch.randn(3, 280))
        target, _ = build(command=True, velocity=False)
        target.alg.act(obs)
        self.assertEqual(target.load(checkpoint(source), map_location="cpu"), {"synthetic": True})
        self.assertFalse(target.alg.command_steps.any() or target.alg.episode_steps.any())
        torch.testing.assert_close(src.discriminator.state_dict(), target.alg.discriminator.state_dict())
        saved = src.save()
        for kwargs in (dict(command=True), dict(velocity=False), dict(rough=True)):
            other, _ = build(inference=True, **kwargs)
            with self.assertRaisesRegex(ValueError, "layout"):
                other.alg.load(saved, {"actor": True})
        saved.pop("amp_contract")
        with self.assertRaisesRegex(ValueError, "layout"):
            target.alg.load(saved, {"actor": True})

    @torch.no_grad()
    def test_actor_only_and_policy_exports(self):
        for rough, command in ((False, False), (True, False), (False, True)):
            for velocity in (False, True):
                with self.subTest(rough=rough, command=command, velocity=velocity):
                    self.check_export(rough, command, velocity)

    def check_export(self, rough, command, velocity):
        source, obs = build(rough, command=command, velocity=velocity)
        target, _ = build(rough, inference=True, command=command, velocity=velocity, rsi=0.5)
        check_policy_exports(self, source, target, obs)


def check_policy_exports(test, source, target, obs):
    """Export with no dependency on privileged features, reference files or critic input."""
    actor_only = io.BytesIO()
    torch.save({
        "actor_state_dict": source.alg.actor.state_dict(), "amp_contract": source.alg.contract, "infos": {},
    }, actor_only)
    actor_only.seek(0)
    target.load(actor_only, load_cfg={"actor": True}, map_location="cpu")
    model = target.get_inference_policy()
    x = obs["policy"]
    reference = source.get_inference_policy()(obs)
    for k in obs.keys():
        if k != "policy":
            obs[k].fill_(torch.nan)
    torch.testing.assert_close(model(obs), reference)
    test.assertIsNone(target.alg.expert)
    test.assertIsNone(target.alg.discriminator)
    data = io.BytesIO()
    torch.jit.save(torch.jit.script(model.as_jit().eval()), data)
    data.seek(0)
    torch.testing.assert_close(torch.jit.load(data)(x), reference)
    export = model.as_onnx().eval()
    program = torch.onnx.export(
        export, export.get_dummy_inputs(), f=None, opset_version=18, dynamo=True, verbose=False,
        input_names=export.input_names, output_names=export.output_names,
    )
    proto = program.model_proto
    onnx.checker.check_model(proto)
    entry, = proto.graph.input
    test.assertEqual([d.dim_value for d in entry.type.tensor_type.shape.dim], [1, 390])
    result, = ReferenceEvaluator(proto).run(None, {entry.name: x[:1].numpy()})
    torch.testing.assert_close(torch.from_numpy(result), reference[:1], atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
