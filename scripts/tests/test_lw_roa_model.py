# SPDX-License-Identifier: BSD-3-Clause
"""CPU ROA fixtures and in-memory deployment parity."""

import contextlib
import io
import unittest
from itertools import product
from types import SimpleNamespace

import torch
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner
from tensordict import TensorDict

from robot_lab.assets.LW import LW_JOINT_NAMES

if __package__:
    from .test_lw_roa_cfg import resolve
else:
    from test_lw_roa_cfg import resolve


def build_runner(mode="leg", terrain="Flat", *, enabled=True, overrides=()):
    cfg, agent = resolve(mode, terrain, overrides=overrides)
    agent.device = "cpu"
    agent.actor.use_velocity_estimation = enabled
    agent.velocity_diagnostics = None
    n = 41 if mode == "leg" else 39
    width = 223 if mode == "leg" and terrain == "Rough" else 30
    priv = torch.randn(4, width)
    obs = TensorDict({
        "policy": torch.randn(4, 10 * n),
        "critic": torch.cat((torch.randn(4, n + 3), priv), dim=-1),
        "privileged": priv,
    }, batch_size=[4])
    raw = SimpleNamespace(scene={"robot": SimpleNamespace(joint_names=LW_JOINT_NAMES)})
    env = SimpleNamespace(get_observations=lambda: obs, cfg=cfg, num_actions=10, num_envs=4, unwrapped=raw)
    with contextlib.redirect_stdout(io.StringIO()):
        runner = create_rsl_rl_runner(env, agent, inference=True)
    return runner, obs


class RoaModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    @torch.no_grad()
    def test_student_and_teacher(self):
        for mode, terrain, enabled in product(("leg", "wheel"), ("Flat", "Rough"), (True, False)):
            with self.subTest(mode=mode, terrain=terrain, enabled=enabled):
                runner, obs = build_runner(mode, terrain, enabled=enabled)
                actor = runner.get_inference_policy()
                history = obs["policy"]
                hist, vel = actor.history_encoder(history)
                n = actor.frame_dim
                self.assertEqual(history.shape, (4, 10 * n))
                self.assertEqual(actor.obs_dim, n + (23 if enabled else 20))
                self.assertEqual(hist.shape, (4, 20))
                self.assertEqual(vel.shape, (4, 3 if enabled else 0))
                self.assertEqual(actor.history_encoder.velocity is not None, enabled)
                self.assertEqual(runner.alg.critic(obs).shape, (4, 1))
                student = actor(obs)
                torch.testing.assert_close(student, actor.mlp(torch.cat((history[:, -n:], vel, hist), -1)))
                actual = obs["critic"][:, n : n + actor.velocity_dim]
                teacher, latent = actor.teacher_output(obs, actual)
                torch.testing.assert_close(teacher, actor.mlp(torch.cat((history[:, -n:], actual, latent), -1)))
                obs["critic"].fill_(float("nan"))
                obs["privileged"].fill_(float("nan"))
                torch.testing.assert_close(student, actor(obs), rtol=0, atol=0)
                torch.testing.assert_close(student, actor(obs.select("policy")), rtol=0, atol=0)

    @torch.no_grad()
    def test_student_exports(self):
        import onnx
        from onnx.reference import ReferenceEvaluator

        for mode, enabled in product(("leg", "wheel"), (True, False)):
            with self.subTest(mode=mode, enabled=enabled):
                runner, obs = build_runner(mode, enabled=enabled)
                actor = runner.get_inference_policy()
                flat = obs["policy"]
                reference = actor(obs.select("policy"))
                buf = io.BytesIO()
                torch.jit.save(torch.jit.script(actor.as_jit().eval()), buf)
                buf.seek(0)
                policy = torch.jit.load(buf)
                torch.testing.assert_close(policy(flat), reference)
                torch.testing.assert_close(policy(flat=flat), reference)
                model = actor.as_onnx().eval()
                self.assertFalse(any("priv_encoder" in k for k in model.state_dict()))
                shape = [1, 410 if mode == "leg" else 390]
                program = torch.onnx.export(
                    model, model.get_dummy_inputs(), f=None, opset_version=18, dynamo=True, verbose=False,
                    input_names=model.input_names, output_names=model.output_names,
                )
                proto = program.model_proto
                onnx.checker.check_model(proto)
                self.assertEqual(len(proto.graph.input), 1)
                self.assertEqual([d.dim_value for d in proto.graph.input[0].type.tensor_type.shape.dim], shape)
                actual, = ReferenceEvaluator(proto).run(None, {"obs": flat[:1].numpy()})
                torch.testing.assert_close(torch.from_numpy(actual), reference[:1], atol=1e-6, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
