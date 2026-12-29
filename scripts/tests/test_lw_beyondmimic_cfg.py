# SPDX-License-Identifier: Apache-2.0
"""Resolve the registered native tasks and exercise the launcher without running train.py."""

from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest

import torch
from tensordict import TensorDict

from isaaclab_rl.entrypoints.backends.runner_rsl_rl import configure_rsl_rl_env_cfg
from isaaclab_tasks.utils import resolve_task_config
import robot_lab.tasks  # noqa: F401
from robot_lab.assets.LW import LW_BODY_NAMES, LW_JOINT_NAMES, LW_USD_PATH, lw_contact_partners
from robot_lab.tasks.manager_based.beyondmimic.mdp.commands import MotionCommand
from robot_lab.tasks.manager_based.beyondmimic.mdp.observations import joint_pos_rel_without_wheel
from robot_lab.tasks.manager_based.beyondmimic.mdp.terminations import bad_anchor_ori
from robot_lab.tasks.manager_based.beyondmimic.mdp.terminations import thigh_shank_ground_contact
from scripts.tests.test_lw_beyondmimic_data import MOTIONS

TASKS = {
    "leg": "LW_leg_beyongdmimic",
    "wheel": "LW_wheel_beyongdmimic",
}
BACKENDS = {"ovphysx": "OvPhysxCfg", "newton_mjwarp": "NewtonCfg"}


def resolve(kind, physics):
    task = f"RobotLab-Isaac-BeyondMimic-Flat-LW-{kind}-v0"
    cfg, agent = resolve_task_config(
        task, "rsl_rl_cfg_entry_point", play_mode=False, overrides=[f"physics={physics}"] if physics else []
    )
    configure_rsl_rl_env_cfg(cfg, agent, inference=True)
    cfg.validate()
    agent.validate()
    return task, cfg, agent


class TrackingConfigTests(unittest.TestCase):
    def test_native_contract(self):
        for kind, experiment in TASKS.items():
            for physics in (None, *BACKENDS):
                with self.subTest(kind=kind, physics=physics):
                    _, cfg, agent = resolve(kind, physics)
                    self.assertEqual(type(cfg.sim.physics).__name__, BACKENDS[physics or "ovphysx"])
                    self.assertEqual((cfg.sim.dt, cfg.decimation, cfg.episode_length_s), (0.005, 4, 10.0))
                    self.assertEqual(cfg.scene.contact_forces.history_length, 4)
                    self.assertEqual(cfg.scene.contact_forces.update_period, cfg.sim.dt)
                    self.assertEqual(cfg.scene.robot.spawn.usd_path, LW_USD_PATH)
                    self.assertEqual(cfg.scene.contact_forces.filter_prim_paths_expr,
                                     lw_contact_partners() if kind == "wheel" else [])
                    self.assertTrue(cfg.terminations.motion_finished.time_out)
                    contact = cfg.terminations.thigh_shank_ground_contact
                    self.assertEqual(contact is None, kind == "leg")
                    if contact is not None:
                        self.assertFalse(contact.time_out)
                        self.assertEqual(contact.params["threshold"], 1.0)
                    motion = cfg.commands.motion
                    self.assertEqual(Path(motion.motion_file), MOTIONS[kind.split("-")[0]])
                    self.assertTrue(motion.lw_motion and motion.initialize_reset_targets)
                    self.assertFalse(motion.fixed_start)
                    self.assertEqual(tuple(motion.body_names), LW_BODY_NAMES[:9])
                    self.assertEqual(tuple(motion.joint_names), LW_JOINT_NAMES)
                    policy = cfg.observations.policy
                    self.assertTrue(policy.enable_corruption and policy.flatten_history_dim)
                    self.assertEqual((policy.history_length, policy.history_order, policy.history_newest_first),
                                     (10, "term", False))
                    for action, names, scale in ((cfg.actions.joint_pos, LW_JOINT_NAMES[:8], 0.25),
                                                 (cfg.actions.joint_vel, LW_JOINT_NAMES[8:], 1.0)):
                        self.assertEqual(tuple(action.joint_names), names)
                        self.assertEqual(action.scale, scale)
                        self.assertEqual(action.clip, {".*": (-100.0, 100.0)})
                        self.assertTrue(action.use_default_offset and action.preserve_order)
                    for group in cfg.scene.robot.actuators.values():
                        self.assertEqual((group.min_delay, group.max_delay), (0, 3))
                    self.assertEqual(cfg.events.randomize_actuator_delays.params["strategy"], "random")
                    self.assertEqual(cfg.rewards.joint_symmetry.weight, -0.5)
                    self.assertEqual(agent.experiment_name, experiment)
                    self.assertEqual(agent.obs_groups, {"actor": ["policy"], "critic": ["critic"]})
                    for model in (agent.actor, agent.critic):
                        self.assertEqual(list(model.hidden_dims), [512, 256, 128])
                        self.assertEqual(model.activation, "elu")
                        self.assertFalse(model.obs_normalization)
                    self.assertEqual(agent.actor.distribution_cfg.init_std, 1.0)
                    self.assertEqual((agent.num_steps_per_env, agent.max_iterations, agent.save_interval),
                                     (24, 50000, 1000))
                    symmetry = agent.algorithm.symmetry_cfg
                    self.assertTrue(symmetry.use_data_augmentation and symmetry.use_mirror_loss)
                    self.assertEqual(symmetry.mirror_loss_coeff, 0.1)
                    algo = agent.algorithm
                    self.assertEqual((algo.learning_rate, algo.entropy_coef, algo.gamma, algo.lam,
                                      algo.num_learning_epochs, algo.num_mini_batches), (0.001, 0.005, 0.99, 0.95, 5, 4))
        self.assertNotIn("omni.kit.app", sys.modules)

    @torch.inference_mode()
    def test_official_models_on_cpu(self):
        import rsl_rl
        from rsl_rl.models import MLPModel

        root = Path(__file__).resolve().parents[2]
        self.assertFalse(Path(rsl_rl.__file__).resolve().is_relative_to(root / "rsl_rl"))
        obs = TensorDict({"policy": torch.randn(4, 590), "critic": torch.randn(4, 146)}, batch_size=[4])
        for kind in TASKS:
            for backend in BACKENDS:
                _, _, agent = resolve(kind, backend)
                for role, width in (("actor", 10), ("critic", 1)):
                    with self.subTest(kind=kind, backend=backend, model=role):
                        kwargs = getattr(agent, role).to_dict()
                        self.assertEqual(kwargs.pop("class_name"), "MLPModel")
                        model = MLPModel(obs, agent.obs_groups, role, width, **kwargs)
                        outputs = model(obs)
                        self.assertEqual(outputs.shape, (4, width))
                        self.assertTrue(torch.isfinite(outputs).all())
                        self.assertFalse(outputs.requires_grad)

    def test_public_wheel_mask_precedes_selection_and_survives_noise(self):
        positions = torch.arange(40.0).reshape(4, 10)
        data = SimpleNamespace(joint_pos=SimpleNamespace(torch=positions),
                               default_joint_pos=SimpleNamespace(torch=torch.ones_like(positions)))
        env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)})
        wheels = SimpleNamespace(joint_ids=[8, 9])
        expected = positions - 1.0
        expected[:, -2:] = 0
        for order in (list(range(10)), list(reversed(range(10)))):
            selected = SimpleNamespace(name="robot", joint_ids=order)
            actual = joint_pos_rel_without_wheel(env, selected, wheels)
            torch.testing.assert_close(actual, expected[:, order])
        for kind in TASKS:
            _, cfg, _ = resolve(kind, None)
            noise = cfg.observations.policy.joint_pos.noise
            noisy = noise.func(expected.clone(), noise)
            self.assertFalse(noisy[:, -2:].any())
            self.assertTrue((noisy - expected).abs().max() <= 0.01001)
            self.assertTrue((noisy[:, :8] != expected[:, :8]).any())

    def test_xyzw_heading_alignment_and_projected_gravity(self):
        identity = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
        yaw = torch.tensor([[0.0, 0.0, 0.5 ** 0.5, 0.5 ** 0.5]])
        cmd = SimpleNamespace(
            cfg=SimpleNamespace(body_names=["base_link", "right_hip_link"]),
            anchor_pos_w=torch.tensor([[0.0, 0.0, 0.6]]), anchor_quat_w=identity,
            body_pos_w=torch.tensor([[[0.0, 0.0, 0.6], [1.0, 0.0, 0.4]]]),
            body_quat_w=identity[:, None].repeat(1, 2, 1),
            robot_anchor_pos_w=torch.tensor([[3.0, 4.0, 0.8]]), robot_anchor_quat_w=yaw,
        )
        MotionCommand._refresh_relative_body_targets(cmd)
        torch.testing.assert_close(cmd._body_pos_relative_w, torch.tensor([[[3.0, 4.0, 0.6], [3.0, 5.0, 0.4]]]))
        torch.testing.assert_close(cmd._body_quat_relative_w, yaw[:, None].expand(-1, 2, -1))
        env = SimpleNamespace(cfg=SimpleNamespace(sim=SimpleNamespace(gravity=(0.0, 0.0, -9.81))),
                              command_manager=SimpleNamespace(get_term=lambda _: cmd))
        self.assertFalse(bad_anchor_ori(env, None, "motion", 0.8).item())
        cmd.robot_anchor_quat_w = torch.tensor([[1., 0., 0., 0.]])
        self.assertTrue(bad_anchor_ori(env, None, "motion", 0.8).item())

    def test_ground_contact_any_substep_and_selected_bodies(self):
        sensor = SimpleNamespace(name="contact_forces", body_ids=[2, 3, 4, 5])
        forces = torch.zeros(6, 4, 11, 3)
        forces[range(4), range(4), range(2, 6), 2] = 1.01
        forces[4, :, 8, 2] = 300.0
        forces[5, :, 2, 2] = 1.0
        proxy = SimpleNamespace(torch=forces)
        data = SimpleNamespace(
            net_normal_forces_w_history=proxy,
            normal_force_matrix_w_history=SimpleNamespace(torch=torch.zeros(6, 4, 11, 11, 3)),
        )
        env = SimpleNamespace(cfg=SimpleNamespace(decimation=4), scene={sensor.name: SimpleNamespace(data=data)})
        self.assertEqual(thigh_shank_ground_contact(env, sensor).tolist(), [True] * 4 + [False, False])
        proxy.torch = forces[:, :3]
        with self.assertRaises(RuntimeError):
            thigh_shank_ground_contact(env, sensor)

    def test_launcher_only_parses_arguments(self):
        script = Path(__file__).resolve().parents[1] / "start_beyondmimic.sh"
        subprocess.run(["bash", "-n", script], check=True)
        # Intercept exec before sourcing the script so Python can never be launched.
        def parse(*args):
            return subprocess.run(["bash", "-c", 'function exec() { printf "%s\\n" "$@"; }; source "$0"',
                                   str(script), *args], capture_output=True, text=True)
        for kind, count, physics, args in (
            ("leg", 4096, "ovphysx", ()),
            ("wheel", 4, "newton_mjwarp", ("--type", "wheel", "--physics", "newton_mjwarp", "--num_envs", "4")),
        ):
            result = parse(*args)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.splitlines(), [
                "python", "scripts/reinforcement_learning/rsl_rl/train.py",
                f"--task=RobotLab-Isaac-BeyondMimic-Flat-LW-{kind}-v0", f"--log_project_name=LW_{kind}_beyondmimic",
                "--logger=tensorboard", f"--num_envs={count}", "--headless", f"physics={physics}",
            ])
        for args in (
            ("--physics", "physx"), ("--type", "other"), ("--type", "wheel-dynamic"), ("--num_envs", "0"), ("--type",)
        ):
            self.assertNotEqual(parse(*args).returncode, 0)
