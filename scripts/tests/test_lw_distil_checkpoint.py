# SPDX-License-Identifier: BSD-3-Clause
"""In-memory checkpoint handoff, inference and export with the installed RSL-RL runners."""

import contextlib
import io
import json
import signal
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import onnx
import torch
from isaaclab_rl.entrypoints.backends import train_rsl_rl
from isaaclab_rl.entrypoints.backends.runner_rsl_rl import create_rsl_rl_runner, rsl_rl_load_cfg
from isaaclab_tasks.utils import resolve_task_config
from onnx.reference import ReferenceEvaluator
from tensordict import TensorDict

from scripts.reinforcement_learning.rsl_rl import play, train
from scripts.tests.test_lw_distil_cfg import PREFIX, resolve
from scripts.tests.test_lw_train_launchers import native_args


def build(mode, role):
    cfg, agent = resolve(mode, role)
    agent.device = "cpu"
    teacher, student = (258, 410) if mode == "leg" else (256, 390)
    x = torch.randn(4, teacher)
    fields = {"policy": x, "critic": x.clone()} if role == "teacher" else {
        "policy": torch.randn(4, student), "teacher": x
    }
    obs = TensorDict(fields, batch_size=[4])
    env = SimpleNamespace(get_observations=lambda: obs, cfg=cfg, num_actions=10, num_envs=4, unwrapped=None)
    with contextlib.redirect_stdout(io.StringIO()):
        runner = create_rsl_rl_runner(env, agent)
    return runner, obs


def save(runner, iteration):
    source = io.BytesIO()
    runner.current_learning_iteration = iteration
    with patch.object(runner.logger, "save_model"):
        runner.save(source, infos={"synthetic": True})
    source.seek(0)
    return source


class DistillationCheckpointTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    @torch.no_grad()
    def test_ppo_to_teacher_and_student_resume(self):
        for mode in ("leg", "wheel"):
            ppo, original = build(mode, "teacher")
            ppo.alg.actor.update_normalization(original)
            expected = ppo.get_inference_policy()(original)
            runner, obs = build(mode, "student")
            initial = runner.alg.student(obs).clone()
            runner.alg.optimizer.param_groups[0]["lr"] = 0.0007
            runner.load(save(ppo, 99), map_location="cpu")
            self.assertTrue(runner.alg.teacher_loaded)
            self.assertEqual(runner.current_learning_iteration, 0)
            self.assertEqual(runner.alg.optimizer.param_groups[0]["lr"], 0.0007)
            runner.alg.train_mode()
            self.assertFalse(runner.alg.teacher.training)
            obs["teacher"] = original["policy"]
            runner.alg.act(obs)
            torch.testing.assert_close(runner.alg.transition.privileged_actions, expected, atol=0, rtol=0)
            torch.testing.assert_close(runner.alg.student(obs), initial, atol=0, rtol=0)
            self.assertEqual({id(p) for g in runner.alg.optimizer.param_groups for p in g["params"]},
                             {id(p) for p in runner.alg.student.parameters()})
            runner.alg.student.update_normalization(obs)
            restored, _ = build(mode, "student")
            restored.load(save(runner, 17), map_location="cpu")
            self.assertTrue(restored.alg.teacher_loaded)
            self.assertEqual(restored.current_learning_iteration, 17)
            self.assertEqual(restored.alg.optimizer.param_groups[0]["lr"], 0.0007)
            torch.testing.assert_close(restored.alg.teacher(obs), expected)
            torch.testing.assert_close(restored.alg.student(obs), runner.alg.student(obs))
            self.assertFalse(restored.alg.optimizer.state)

    @torch.no_grad()
    def test_student_cli_loads_teacher_or_resumes_student(self):
        no_optimizer = "--no-resume_optimizer_state"
        for mode in ("leg", "wheel"):
            task = PREFIX + mode + "-student-v0"
            for role, flags, has_optimizer in (
                ("teacher", [], True),
                ("teacher", [no_optimizer], True),
                ("student", ["--resume"], True),
                ("student", ["agent.resume=true"], True),
                ("student", ["--resume", no_optimizer], True),
                ("student", ["--resume", no_optimizer], False),
                ("student", ["agent.resume=true", no_optimizer], False),
            ):
                with self.subTest(mode=mode, role=role, flags=flags, has_optimizer=has_optimizer):
                    resume = role == "student"
                    source, _ = build(mode, role)
                    source.alg.optimizer.param_groups[0]["lr"] = 0.0007
                    data = torch.load(save(source, 17), weights_only=True)
                    if not has_optimizer:
                        data.pop("optimizer_state_dict")
                    # Use an existing path for the file check and keep all weights in memory.
                    original = sys.argv
                    with patch.object(torch, "load", return_value=data) as read:
                        argv = native_args(["--task", task, "--checkpoint", __file__, *flags])
                    read.assert_called_once_with(Path(__file__), map_location="cpu", weights_only=True)
                    self.assertIs(sys.argv, original)
                    with patch.object(sys, "argv", ["train.py"]):
                        args = train_rsl_rl._parse_args(argv)
                        _, agent = resolve_task_config(args.task, args.agent)
                    self.assertEqual(agent.resume, resume)
                    self.assertEqual(args.checkpoint, __file__)

                    target, _ = build(mode, "student")
                    target.alg.optimizer.param_groups[0]["lr"] = 0.0003
                    expected_teacher = data["teacher_state_dict" if resume else "actor_state_dict"]
                    expected_student = (
                        data["student_state_dict"] if resume else deepcopy(target.alg.student.state_dict())
                    )
                    buffer = io.BytesIO()
                    torch.save(data, buffer)
                    buffer.seek(0)
                    load_cfg = rsl_rl_load_cfg(target, args.resume_optimizer_state)
                    target.load(buffer, load_cfg=load_cfg, map_location="cpu")
                    self.assertTrue(target.alg.teacher_loaded)
                    torch.testing.assert_close(target.alg.teacher.state_dict(), expected_teacher, rtol=0, atol=0)
                    torch.testing.assert_close(target.alg.student.state_dict(), expected_student, rtol=0, atol=0)
                    self.assertEqual(target.current_learning_iteration, 17 if resume else 0)
                    expected_lr = 0.0007 if resume and no_optimizer not in flags else 0.0003
                    self.assertEqual(target.alg.optimizer.param_groups[0]["lr"], expected_lr)

    def test_student_cli_rejects_wrong_role_and_missing_requested_optimizer(self):
        for mode in ("leg", "wheel"):
            flags = ["--task", PREFIX + mode + "-student-v0", "--checkpoint", __file__, "agent.resume=true"]
            with self.subTest(mode=mode), patch.object(train, "run_train_cli") as launch:
                teacher, _ = build(mode, "teacher")
                student, _ = build(mode, "student")
                data = torch.load(save(student, 17), weights_only=True)
                data.pop("optimizer_state_dict")
                with patch.object(torch, "load", return_value=data):
                    with self.assertRaisesRegex(ValueError, "optimizer state"):
                        train.main(flags)
                with patch.object(torch, "load", return_value=torch.load(save(teacher, 17), weights_only=True)):
                    with self.assertRaisesRegex(ValueError, "Missing LW teacher"):
                        train.main([*flags, "--no-resume_optimizer_state"])
                launch.assert_not_called()

    @torch.no_grad()
    def test_play_real_weights_and_wrong_checkpoint(self):
        teacher, _ = build("leg", "teacher")
        source, obs = build("leg", "student")
        source.alg.student.update_normalization(obs)
        target, _ = build("leg", "student")
        reference = source.get_inference_policy()(obs.select("policy"))
        self.assertFalse(torch.equal(target.get_inference_policy()(obs), reference))
        task = PREFIX + "leg-student-v0"
        env = SimpleNamespace(unwrapped=SimpleNamespace(device="cpu"))
        with (
            patch.object(sys, "argv", ["test"]),
            tempfile.TemporaryDirectory() as directory,
            patch.object(play.play_rsl_rl, "_resolve_checkpoint") as select,
            patch.object(play, "launch_simulation") as launch,
            patch.object(play, "create_isaaclab_env"),
            patch.object(play, "wrap_rsl_rl_env", return_value=env),
            patch.object(play, "create_rsl_rl_runner", return_value=target),
            patch.object(play.play_rsl_rl, "play_policy") as invoke,
            patch.object(play, "close_env"),
        ):
            paths = [Path(directory) / name for name in ("student.pt", "teacher.pt")]
            for path, runner in zip(paths, (source, teacher), strict=True):
                path.write_bytes(save(runner, 3).getvalue())
            select.side_effect = paths
            argv = ["--task", task, "--headless", "--max_steps=1", "agent.device=cpu"]
            play.main(argv)
            policy = invoke.call_args.args[1]
            torch.testing.assert_close(policy(obs.select("policy")), reference, atol=0, rtol=0)
            self.assertFalse(target.alg.teacher_loaded)
            with self.assertRaisesRegex(ValueError, "student checkpoint"):
                play.main(argv)
            self.assertEqual(invoke.call_count, 1)
            launch.assert_called_once()

    @torch.no_grad()
    def test_student_only_exports(self):
        for mode in ("leg", "wheel"):
            runner, obs = build(mode, "student")
            runner.alg.student.update_normalization(obs)
            model = runner.get_inference_policy()
            x = obs["policy"]
            ref = model(obs.select("policy"))
            obs["teacher"].fill_(torch.nan)
            torch.testing.assert_close(model(obs), ref)
            data = io.BytesIO()
            torch.jit.save(torch.jit.script(model.as_jit().eval()), data)
            data.seek(0)
            torch.testing.assert_close(torch.jit.load(data)(x), ref)
            export = model.as_onnx().eval()
            program = torch.onnx.export(
                export, export.get_dummy_inputs(), f=None, opset_version=18, dynamo=True, verbose=False,
                input_names=export.input_names, output_names=export.output_names,
            )
            proto = program.model_proto
            onnx.checker.check_model(proto)
            self.assertEqual(len(proto.graph.input), 1)
            entry, = proto.graph.input
            self.assertEqual([d.dim_value for d in entry.type.tensor_type.shape.dim], [1, x.shape[1]])
            result, = ReferenceEvaluator(proto).run(None, {entry.name: x[:1].numpy()})
            torch.testing.assert_close(torch.from_numpy(result), ref[:1], atol=1e-6, rtol=1e-5)

    def test_wrong_runtime_blocks_checkpoint_and_teacher_handoff(self):
        directory = Path("synthetic-only")
        task = PREFIX + "leg-teacher-v0"
        with (patch("importlib.util.find_spec", return_value=None),
              patch.object(torch, "load") as load, patch.object(train, "_check_lw_models") as models):
            with self.assertRaisesRegex(ValueError, "PYTHONPATH"):
                train.check_lw_checkpoint(directory / "model_2.pt", task, resume=True)
            with self.assertRaisesRegex(ValueError, "PYTHONPATH"):
                train.completed_teacher_checkpoint(directory, task, 0)
            load.assert_not_called()
            models.assert_not_called()

    def test_handoff_checks_manifest_iteration_and_weights(self):
        runner, _ = build("wheel", "teacher")
        data = torch.load(save(runner, 16), weights_only=True)
        task = PREFIX + "wheel-teacher-v0"
        directory = Path("synthetic-only")
        manifest = {"task": task, "library": "rsl_rl"}

        read_text = Path.read_text

        def read(path, *args, **kwargs):
            if not path.is_relative_to(directory):
                return read_text(path, *args, **kwargs)
            if path.name == "run.json":
                return json.dumps(manifest)
            self.assertEqual(path, directory / "params/agent.yaml")
            return "max_iterations: 12"
        with (
            patch.object(Path, "read_text", read),
            patch.object(Path, "is_file", return_value=True),
            patch.object(torch, "load", return_value=data),
        ):
            final = train.completed_teacher_checkpoint(directory, task, 5)
            self.assertEqual(final, directory / "model_16.pt")
            self.assertEqual(train.check_lw_checkpoint(final, PREFIX + "wheel-student-v0", resume=False), 16)
            with self.assertRaises(ValueError):
                train.check_lw_checkpoint(final, PREFIX + "leg-student-v0", resume=False)
            with self.assertRaises(ValueError):
                train.completed_teacher_checkpoint(directory, task, 0)
            bias = data["actor_state_dict"].pop("mlp.0.bias")
            with self.assertRaisesRegex(ValueError, "Incompatible actor"):
                train.completed_teacher_checkpoint(directory, task, 5)
            data["actor_state_dict"]["mlp.0.bias"] = bias
            data["actor_state_dict"]["mlp.0.weight"][0, 0] = torch.nan
            with self.assertRaises(ValueError):
                train.completed_teacher_checkpoint(directory, task, 5)
            del data["actor_state_dict"]
            with self.assertRaises(ValueError):
                train.completed_teacher_checkpoint(directory, task, 5)

    def test_legacy_and_wrong_source_rejected_before_launch(self):
        student, _ = build("leg", "student")
        data = torch.load(save(student, 18), weights_only=True)
        args = ["--task", PREFIX + "leg-student-v0", "--checkpoint", "fake.pt"]
        with (
            patch.object(Path, "is_file", lambda p: p.name == "fake.pt"),
            patch.object(torch, "load", return_value=data) as load,
            patch.object(train, "run_train_cli", return_value=0) as launch,
        ):
            train.main([*args, "--resume"])
            launch.assert_called_once()
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                train.main(["--task", PREFIX + "wheel-student-v0", "--checkpoint", "fake.pt", "--resume"])
            with self.assertRaises(ValueError):
                train.main(args)
            load.return_value = {"model_state_dict": {}}
            with self.assertRaisesRegex(ValueError, "legacy"):
                train.main(args)
            launch.assert_called_once()

    def test_suppressed_interrupt_returns_failure_and_restores_handler(self):
        original = signal.getsignal(signal.SIGINT)

        def interrupted(argv):
            with contextlib.suppress(KeyboardInterrupt):
                signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
            return 0

        with patch.object(train, "run_train_cli", side_effect=interrupted):
            self.assertEqual(train.main(["--task", PREFIX + "leg-teacher-v0"]), 130)
        self.assertIs(signal.getsignal(signal.SIGINT), original)


if __name__ == "__main__":
    unittest.main()
