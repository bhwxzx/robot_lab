# SPDX-License-Identifier: BSD-3-Clause
"""CPU fixtures for the official runner and in-memory deployment checks."""

import contextlib
import io
import unittest
from types import SimpleNamespace

import torch
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner
from isaaclab_tasks.utils import resolve_task_config
from tensordict import TensorDict

import robot_lab.tasks  # noqa: F401
from robot_lab.rl.storage.dwaq_storage import CODE


def build_runner(mode="wheel-Dwaq"):
    cfg, agent = resolve_task_config(
        f"RobotLab-Isaac-Velocity-Flat-LW-{mode}-v0", "rsl_rl_cfg_entry_point", overrides=[]
    )
    agent.device = "cpu"
    policy_shape, critic_size = {
        "wheel-Dwaq": ((195,), 57),
        "leg-Dwaq": ((205,), 65),
        "leg-normal-ppo": ((410,), 410),
    }[mode]
    obs = TensorDict({"policy": torch.randn(4, *policy_shape), "critic": torch.randn(4, critic_size)}, batch_size=[4])
    env = SimpleNamespace(get_observations=lambda: obs, cfg=cfg, num_actions=10, num_envs=4, unwrapped=None)
    with contextlib.redirect_stdout(io.StringIO()):
        runner = create_rsl_rl_runner(env, agent, inference=True)
    return runner, obs


class DwaqModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_context_and_inference(self):
        for mode, width in (("leg-Dwaq", 41), ("wheel-Dwaq", 39)):
            with self.subTest(mode=mode), torch.no_grad():
                runner, obs = build_runner(mode)
                actor = runner.get_inference_policy()
                vae = actor.vae
                history = obs["policy"]
                self.assertEqual(history.shape, (4, 5 * width))
                features = vae.backbone(history)
                expected = torch.cat((vae.velocity_mean(features), vae.latent_mean(features), history[:, -width:]), -1)
                self.assertEqual(expected.shape, (4, width + 19))
                torch.testing.assert_close(actor.get_latent(obs), expected)
                result = actor(obs)
                self.assertEqual(result.shape, (4, 10))
                torch.testing.assert_close(result, actor.mlp(expected))
                with self.assertRaisesRegex(ValueError, "rollout code"):
                    actor(obs, stochastic_output=True)
                code, mu, logvar = vae.sample(history)
                self.assertEqual(code.shape, (4, 19))
                self.assertEqual(mu.shape, logvar.shape)
                self.assertEqual(mu.shape, (4, 16))
                self.assertEqual(vae.decoder(code).shape, (4, width))
                obs.set(CODE, code)
                obs["critic"].fill_(float("nan"))
                torch.testing.assert_close(actor(obs), result, atol=0, rtol=0)
                torch.testing.assert_close(actor.get_latent(obs)[:, :19], code)

    def test_flat_deployment_input(self):
        import onnx
        from onnx.reference import ReferenceEvaluator

        for mode, size in (("leg-Dwaq", 205), ("wheel-Dwaq", 195)):
            with self.subTest(mode=mode), torch.no_grad():
                runner, obs = build_runner(mode)
                actor = runner.get_inference_policy()
                flat = obs["policy"]
                expected = actor(obs)
                buffer = io.BytesIO()
                torch.jit.save(torch.jit.script(actor.as_jit().eval()), buffer)
                buffer.seek(0)
                scripted = torch.jit.load(buffer)
                torch.testing.assert_close(scripted(flat), expected)
                model = actor.as_onnx().eval()
                self.assertEqual(model.get_dummy_inputs()[0].shape, (1, size))
                program = torch.onnx.export(
                    model, model.get_dummy_inputs(), f=None, opset_version=18, dynamo=True, verbose=False,
                    input_names=model.input_names, output_names=model.output_names,
                )
                proto = program.model_proto
                onnx.checker.check_model(proto)
                self.assertEqual(len(proto.graph.input), 1)
                self.assertEqual([d.dim_value for d in proto.graph.input[0].type.tensor_type.shape.dim], [1, size])
                actual, = ReferenceEvaluator(proto).run(None, {"obs": flat[:1].numpy()})
                torch.testing.assert_close(torch.from_numpy(actual), expected[:1], atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
