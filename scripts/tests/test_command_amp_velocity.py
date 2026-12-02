"""CPU regressions for the optional Flat CommandAMP velocity estimator."""
import importlib.util
import io
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from test_command_conditioned_amp import SyntheticEnv, make_runner
from rsl_rl.modules import ActorCritic, CommandAmpVelocityActorCritic


class VelocityHistoryEnv(SyntheticEnv):
    num_actions = 10

    def __init__(self):
        super().__init__()
        self.observation_manager = SimpleNamespace(
            active_terms={"policy": ["proprioception"], "critic": ["proprioception", "base_lin_vel_heading", "feet"]},
            group_obs_term_dim={"policy": [(10, 41)], "critic": [(10, 41), (10, 3), (10, 6)]},
        )

    def get_observations(self):
        obs = super().get_observations()
        obs["policy"] = torch.randn(self.num_envs, 10, 41)
        obs["critic"] = torch.cat((obs["policy"], torch.randn(self.num_envs, 10, 9)), dim=-1)
        return obs


class CommandAmpVelocityTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        self.env = VelocityHistoryEnv()

    def test_actor_uses_only_normalized_history_and_detaches_estimated_velocity(self):
        policy = make_runner(env=self.env, normalize=True, velocity_estimator=True).alg.policy
        obs = self.env.get_observations()
        policy.update_normalization(obs)
        actor_only = obs.select("policy")
        history = policy.actor_obs_normalizer(obs["policy"].flatten(1))
        velocity = policy.estimate_velocity(actor_only)
        self.assertEqual(velocity.shape, (self.env.num_envs, 3))
        self.assertEqual(policy.actor[0].in_features, 410)
        self.assertEqual(policy.actor[1][0].in_features, 413)
        actions = policy.act_inference(actor_only)
        torch.testing.assert_close(actions, policy.actor[1](torch.cat((history, velocity), dim=-1)))
        obs["critic"].fill_(123.0)
        torch.testing.assert_close(policy.act_inference(obs), actions)
        torch.testing.assert_close(policy.estimate_velocity(obs), velocity)

        actions.square().mean().backward()
        self.assertTrue(all(p.grad is None for p in policy.actor[0].parameters()))
        self.assertGreater(policy.actor[1][0].weight.grad.abs().sum().item(), 0.)
        policy.zero_grad(set_to_none=True)
        velocity.square().mean().backward()
        self.assertGreater(policy.actor[0].estimator[0].weight.grad.abs().sum().item(), 0.)
        self.assertTrue(all(p.grad is None for p in policy.actor[1].parameters()))

    def test_ppo_uses_pre_action_labels_and_reports_errors_including_mirrors(self):
        # Load the same tensor transform the task registers without starting Isaac Sim.
        path = (Path(__file__).resolve().parents[2] / "source/robot_lab/robot_lab/tasks/manager_based"
                / "locomotion/velocity/mdp/symmetry/lw_leg.py")
        spec = importlib.util.spec_from_file_location("lw_leg_symmetry", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        mirror = module.compute_flat_amp_symmetric_states
        alg = make_runner(steps=2, env=self.env, velocity_estimator=True).alg
        alg.symmetry = {"use_data_augmentation": True, "use_mirror_loss": True, "mirror_loss_coeff": 1.,
                        "data_augmentation_func": mirror, "_env": self.env}
        label = alg.velocity_target_slice
        self.assertEqual(label, slice(41, 44))
        with torch.inference_mode():
            obs = self.env.get_observations()
            for step in range(2):
                pre_label = obs["critic"][:, -1, label].clone()
                actions = alg.act(obs, obs["amp"].flatten(1))
                post, rewards, dones, extras = self.env.step(actions)
                dones[0] = 1
                post["critic"][:, -1, label] = torch.tensor([2., -3., 4.]) + step
                alg.process_env_step(post, rewards, dones, extras, post["amp"].flatten(1))
                torch.testing.assert_close(alg.storage.observations["critic"][step, :, -1, label], pre_label)
                obs = post
            alg.compute_returns(obs)
            batch = alg.storage.observations.flatten(0, 1)
            augmented, _ = mirror(self.env, obs=batch)
            original, reflected = augmented["critic"][:, -1, label].chunk(2)
            torch.testing.assert_close(reflected, original * torch.tensor([1., -1., 1.]))
            expected = (alg.policy.estimate_velocity(augmented) - augmented["critic"][:, -1, label]).square().mean(0)
            before = alg.policy.actor[0].estimator[0].weight.clone()
        stats = alg.update()
        self.assertFalse(torch.equal(alg.policy.actor[0].estimator[0].weight, before))
        self.assertAlmostEqual(stats["velocity/mse"], expected.mean().item(), places=5)
        for axis, rmse in zip(("vx", "vy", "vz"), expected.sqrt().tolist()):
            self.assertAlmostEqual(stats[f"velocity/rmse_{axis}"], rmse, places=5)

    def test_checkpoint_roundtrip_and_mismatched_agent(self):
        baseline = make_runner(env=self.env, normalize=True, velocity_estimator=False)
        candidate = make_runner(env=self.env, normalize=True, velocity_estimator=True)
        other = make_runner(env=self.env, normalize=True, velocity_estimator=True)
        obs = self.env.get_observations()
        candidate.alg.policy.update_normalization(obs)
        for runner, incompatible, required in ((baseline, candidate, "false"), (candidate, baseline, "true")):
            runner.logger_type = "tensorboard"
            fp = io.BytesIO()
            runner.save(fp)
            fp.seek(0)
            with self.assertRaisesRegex(ValueError, rf"agent\.use_velocity_estimation={required}"):
                incompatible.load(fp)
        fp.seek(0)
        other.load(fp)
        torch.testing.assert_close(candidate.alg.policy.estimate_velocity(obs), other.alg.policy.estimate_velocity(obs))
        torch.testing.assert_close(candidate.alg.policy.act_inference(obs), other.alg.policy.act_inference(obs))

    def test_explicit_off_overrides_velocity_preset_and_legacy_config_still_loads(self):
        legacy = make_runner(env=self.env, actor_name="CommandAmpVelocityActorCritic")
        disabled = make_runner(env=self.env, actor_name="CommandAmpVelocityActorCritic", velocity_estimator=False)
        self.assertIs(type(legacy.alg.policy), CommandAmpVelocityActorCritic)
        self.assertIs(type(disabled.alg.policy), ActorCritic)
        self.assertIsNone(disabled.alg.velocity_target_slice)

    def test_flat_history_jit_and_onnx_match_around_reset(self):
        import onnxruntime

        policy = make_runner(env=self.env, normalize=True, velocity_estimator=True).alg.policy
        obs = self.env.get_observations()
        policy.update_normalization(obs)
        policy.eval()
        wrapper = torch.nn.Sequential(policy.actor_obs_normalizer, policy.actor).eval()
        jit = torch.jit.script(wrapper)
        buffer = io.BytesIO()
        torch.onnx.export(wrapper, obs["policy"][:1].flatten(1), buffer, dynamo=False,
                          input_names=["history"], output_names=["actions"])
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        session = onnxruntime.InferenceSession(buffer.getvalue(), sess_options=options,
                                               providers=["CPUExecutionProvider"])
        self.assertEqual(session.get_inputs()[0].shape, [1, 410])
        self.assertEqual(session.get_outputs()[0].shape, [1, 10])
        with torch.inference_mode():
            actor_obs = obs[:1].select("policy")
            for step in range(3):
                if step == 1:
                    policy.reset(torch.ones(1))
                    actor_obs["policy"] = obs["policy"][1:2, -1:].repeat(1, 10, 1)
                elif step == 2:
                    actor_obs["policy"] = torch.cat((actor_obs["policy"][:, 1:], obs["policy"][2:3, -1:]), dim=1)
                flat = actor_obs["policy"].flatten(1)
                expected = policy.act_inference(actor_obs)
                torch.testing.assert_close(jit(flat), expected)
                actual = session.run(["actions"], {"history": flat.numpy()})[0]
                torch.testing.assert_close(torch.from_numpy(actual), expected, rtol=1e-5, atol=1e-6)

    def test_estimator_requires_the_named_critic_label(self):
        self.env.observation_manager.active_terms["critic"][1] = "other_velocity"
        with self.assertRaisesRegex(ValueError, "base_lin_vel_heading"):
            make_runner(env=self.env, velocity_estimator=True)


if __name__ == "__main__":
    unittest.main()
