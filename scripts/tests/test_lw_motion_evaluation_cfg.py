# SPDX-License-Identifier: Apache-2.0
"""CPU-only dispatch, scenario and RSL-RL 6 motion contracts."""

import hashlib
import io
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import torch
from tensordict import TensorDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reinforcement_learning/rsl_rl"))
import cli_args
from policy_evaluation_evidence import check_lw_identity, lw_motion_task, lw_task
from evaluation.motion import action, prepare
from evaluation.native import check_request, resolve_config
from evaluation.policy import motion_distribution, replay_actor
from scripts.tests.test_lw_beyondmimic_cfg import BACKENDS, TASKS, resolve
from scripts.tests.test_lw_beyondmimic_data import MOTIONS
from scripts.tests.test_lw_motion_evaluation_runtime import make_models


def scenario(kind="leg", mode="nominal_start"):
    path = MOTIONS[kind.split("-")[0]]
    return dict(scenario_id="tracking", command_schedule=[], duration_steps=192, num_envs=1, seed=42,
                scenario_overrides={"evaluation.motion_mode": mode, "evaluation.motion_action_mode": "mean",
                                    "evaluation.motion_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                    "evaluation.motion_physics_window": [0, 169]})


class NativeMotionTests(unittest.TestCase):
    def test_registered_ids_and_scenarios(self):
        for kind in TASKS:
            task = f"RobotLab-Isaac-BeyondMimic-Flat-LW-{kind}-v0"
            cli_args.validate_lw_task(task, "rsl_rl_cfg_entry_point")
            self.assertTrue(lw_motion_task(task))
            self.assertFalse(lw_task(task))
            self.assertEqual(check_lw_identity(dict(task=task, backend="rsl_rl", runner="OnPolicyRunner",
                                                    algorithm="PPO")), ("OnPolicyRunner", "PPO"))
            for backend in BACKENDS:
                for mode in ("nominal_start", "randomized_start", "randomized_phase"):
                    with self.subTest(kind=kind, backend=backend, mode=mode):
                        case = scenario(kind, mode)
                        cfg, _ = resolve_config(task, case, physics=backend, device="cpu")
                        prepare(cfg, case)
                        self.assertEqual(cfg.scene.motion_substeps.prim_path, "{ENV_REGEX_NS}/Robot/Geometry/base_link")
                        self.assertEqual(type(cfg.sim.physics).__name__, BACKENDS[backend])
                        self.assertEqual(cfg.commands.motion.fixed_start, mode != "randomized_phase")
                        self.assertEqual(cfg.observations.policy.enable_corruption, mode != "nominal_start")
                        self.assertEqual(cfg.events.base_com is None, mode == "nominal_start")
                        self.assertEqual(cfg.events.randomize_actuator_delays.params["strategy"],
                                         "off" if mode == "nominal_start" else "random")
                        self.assertEqual(cfg.scene.robot.actuators["legs"].max_delay, 3)
                        self.assertEqual(cfg.commands.motion.motion_file, str(MOTIONS[kind.split("-")[0]]))
        self.assertNotIn("omni.kit.app", sys.modules)

    def test_reject_unregistered_motion_and_deployment(self):
        task = "RobotLab-Isaac-BeyondMimic-Flat-LW-leg-v0"
        for invalid in (task.replace("-v0", "-Play-v0"), task.replace("leg", "wheel-dynamic")):
            with self.subTest(task=invalid), self.assertRaises(ValueError):
                cli_args.validate_lw_task(invalid, "rsl_rl_cfg_entry_point")
        with self.assertRaises(ValueError):
            cli_args.validate_lw_task(task, "rsl_rl_velocity_cfg_entry_point")
        self.assertFalse(cli_args.is_lw_motion(task.replace("LW-leg", "G1")))
        valid = dict(task=task, device="cuda:0", no_video=True, video_path=None, follow_robot_camera=False,
                     artifact_kind="native", require_idle_gpu=True, allow_training_overlap=False,
                     telemetry_path="telemetry.json.gz", telemetry_stride=1, telemetry_env_index=0, num_envs=1,
                     batch_id="case", checkpoint="m", checkpoint_sha256="a"*64, artifact_path="m",
                     artifact_sha256="a"*64, duration_steps=192)
        check_request(SimpleNamespace(**valid), [])
        for change in (dict(artifact_kind="jit"), dict(artifact_kind="onnx"), dict(no_video=False),
                       dict(num_envs=2), dict(batch_id=None), dict(telemetry_stride=2), dict(artifact_path="other")):
            with self.assertRaises(ValueError):
                check_request(SimpleNamespace(**{**valid, **change}), [])
        cfg, _ = resolve_config(task, scenario(), physics="ovphysx", device="cpu")
        with self.assertRaisesRegex(ValueError, "hash"):
            prepare(cfg, scenario("wheel"))

    def test_artifact_video_requires_idle_gpu_and_receipt(self):
        settings = dict(task="RobotLab-Isaac-BeyondMimic-Flat-LW-wheel-v0", device="cuda:0", no_video=False,
                        video_path="video.mp4", follow_robot_camera=True, follow_camera_offset_json=None,
                        require_idle_gpu=True, allow_training_overlap=False, telemetry_path="telemetry.json.gz",
                        telemetry_stride=1, telemetry_env_index=0, num_envs=1, batch_id="motion", duration_steps=96,
                        export_receipt_reference_json="{}")
        for kind in ("jit", "onnx"):
            check_request(SimpleNamespace(artifact_kind=kind, **settings), [])
            for invalid in (dict(require_idle_gpu=False, allow_training_overlap=True), dict(device="cpu"),
                            dict(follow_robot_camera=False), dict(telemetry_env_index=1), dict(video_path=None)):
                with self.assertRaises(ValueError):
                    check_request(SimpleNamespace(artifact_kind=kind, **{**settings, **invalid}), [])

    def test_frozen_gaussian_matches_actor_and_clamps_parameter(self):
        _, _, agent = resolve("leg", "ovphysx")
        obs = TensorDict({"policy": torch.randn(1, 590)}, batch_size=[1])
        for mode in ("scalar", "log"):
            agent.actor.distribution_cfg.std_type = mode
            state = make_models(agent)
            key = "distribution." + ("std_param" if mode == "scalar" else "log_std_param")
            state["actor_state_dict"][key][0] = -50
            data = io.BytesIO()
            torch.save(state, data)
            buf = data.getvalue()
            digest = hashlib.sha256(buf).hexdigest()
            actor = replay_actor(buf, digest, std_type=mode)
            snapshot = {name: v.clone() for name, v in actor.state_dict().items()}
            dist = motion_distribution(actor)
            self.assertAlmostEqual(dist["action_std"][0], 1e-6, places=10)
            rng = torch.get_rng_state()
            _, mean = action(actor, obs, "mean")
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            direct = actor(obs, stochastic_output=True)
            torch.set_rng_state(rng)
            sample, sampled_mean = action(actor, obs, "sample")
            torch.testing.assert_close(sample, direct, atol=0, rtol=0)
            torch.testing.assert_close(mean, sampled_mean)
            self.assertTrue(all(torch.equal(snapshot[k], v) for k, v in actor.state_dict().items()))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                replay_actor(buf, "0"*64, std_type=mode)
