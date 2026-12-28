# SPDX-License-Identifier: Apache-2.0
"""LW tracking tensor order, environment history and deterministic export."""

import unittest

import torch

from scripts.tests.test_lw_motion_evaluation_cfg import BACKENDS, TASKS, resolve, make_models
from evaluation.contracts import JOINTS, live_contract
from evaluation.export import encode_pair, load_pair
from evaluation.motion_contracts import export_scenario
from evaluation.motion import prepare
from evaluation.parity import Corpus
from evaluation.policy import replay_actor
from onnx_export_contract import get_onnx_export_contract


def pair():
    import io
    from evaluation.artifacts import digest

    task, cfg, agent = resolve("leg", "ovphysx")
    tensor = live_contract(task, cfg, agent)
    out = io.BytesIO()
    torch.save(make_models(agent), out)
    actor = replay_actor(out.getvalue(), digest(out.getvalue()), std_type="scalar")
    profile = get_onnx_export_contract("static_batch_1_opset18")
    payloads, graph = encode_pair(actor, tensor, profile)
    return actor, tensor, profile, payloads, graph


class MotionExportTests(unittest.TestCase):
    def test_three_registered_tracking_contracts(self):
        for kind in TASKS:
            for physics in BACKENDS:
                task, cfg, agent = resolve(kind, physics)
                contract = live_contract(task, cfg, agent)
                self.assertEqual([t["start"] for t in contract["observation_terms"]], [0, 200, 260, 290, 390, 490])
                self.assertEqual([t["stop"] for t in contract["observation_terms"]], [200, 260, 290, 390, 490, 590])
                self.assertEqual([c["joint"] for c in contract["action_channels"]], JOINTS)
                self.assertEqual([c["scale"] for c in contract["action_channels"]], [.25]*8 + [1.]*2)
                self.assertEqual(contract["masked_position_joints"], JOINTS[-2:])
                window = dict(num_envs=1, seed=42, parity_steps=32)
                cfg.scene.num_envs = 1
                recorders = cfg.recorders
                prepare(cfg, export_scenario(contract, window), record=False)
                self.assertIs(cfg.recorders, recorders)
                self.assertTrue(cfg.commands.motion.fixed_start)

    def test_layout_drift_is_rejected_before_export(self):
        for field in ("history", "actor", "order", "scale", "reference", "normalization", "mask"):
            task, cfg, agent = resolve("leg", "ovphysx")
            if field == "history":
                cfg.observations.policy.history_order = "time"
            if field == "actor":
                agent.actor.activation = "relu"
            if field == "order":
                cfg.actions.joint_vel.joint_names = list(reversed(JOINTS[8:]))
            if field == "scale":
                cfg.actions.joint_pos.scale = 1.
            if field == "reference":
                cfg.commands.motion.body_names = list(reversed(cfg.commands.motion.body_names))
            if field == "normalization":
                agent.actor.obs_normalization = True
            if field == "mask":
                cfg.observations.policy.joint_pos.params["wheel_asset_cfg"].joint_names = JOINTS[:2]
            with self.subTest(field=field), self.assertRaises(ValueError):
                live_contract(task, cfg, agent)

    def test_static_graph_and_parity_across_reset(self):
        actor, tensor, profile, payloads, graph = pair()
        self.assertEqual((graph["input_shape"], graph["output_shape"]), ([1, 590], [1, 10]))
        corpus = Corpus(32, 16, 1)
        for i in range(32):
            obs = {"policy": torch.zeros(1, 590) if i in (0, 16) else torch.randn(1, 590)}
            corpus.add(obs, actor(obs))
        result = corpus.compare(actor, load_pair(payloads, tensor, profile))
        self.assertEqual([r["step"] for r in result["boundaries"]], [0, 15, 16, 31])
        self.assertEqual(result["boundaries"][0]["observation_sha256"], result["boundaries"][2]["observation_sha256"])
        self.assertLessEqual(max(result[k]["max_abs_action_error"] for k in payloads), 1e-5)
