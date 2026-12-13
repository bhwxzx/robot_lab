"""CPU tests of CommandAMP resets. No Isaac Sim launch or writes to expert files."""

import ast
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from rsl_rl.utils.command_amp_loader import CommandConditionedAMPLoader

ROOT = Path(__file__).resolve().parents[2]
LAB = Path(importlib.util.find_spec("isaaclab").submodule_search_locations[0])
LEG = ROOT / "source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/LW/LW_Leg"
VERSION = "lw_grid153_125hz_tracking_002_heading_velocity"
PACKAGE = ROOT.parent / "LW_datasets/amp/LW_Leg" / (VERSION + "_rsi_v1")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Import the installed Isaac Lab math and buffer implementations without importing the simulator.
math_utils = load_module("rsi_math", LAB / "utils/math.py")
CircularBuffer = load_module("rsi_buffer", LAB / "utils/buffers/circular_buffer.py").CircularBuffer
with patch.dict(sys.modules, {"isaaclab.utils.math": math_utils}):
    rsi = load_module("command_amp_rsi", LEG / "command_amp_rsi.py")


def sample(commands):
    n = len(commands)
    return {
        "root_pos": torch.tensor([[2., 3., .68]]).repeat(n, 1),
        "root_quat": torch.tensor([[1., 0., 0., 0.]]).repeat(n, 1),
        "root_lin_vel": torch.tensor([[.4, 0., .01]]).repeat(n, 1),
        "root_ang_vel": torch.tensor([[0., .1, -.2]]).repeat(n, 1),
        "joint_pos": torch.arange(8).float().repeat(n, 1) / 10,
        "joint_vel": torch.full((n, 8), -.3),
        "foot_pos": torch.tensor([[[2., 3.2, -.002], [2., 2.8, .08]]]).repeat(n, 1, 1),
        "foot_quat": torch.tensor([[[1., 0., 0., 0.]]]).repeat(n, 2, 1),
        "foot_contact": torch.tensor([[True, False]]).repeat(n, 1),
    }


SOLES = [SimpleNamespace(vertices=torch.tensor([[0., 0., 0.], [.1, 0., 0.]]), round_shapes=[]) for _ in range(2)]


def flat(points):
    return torch.zeros_like(points[..., 2])


def make_env():
    n = 5
    ring = CircularBuffer(4, n, device="cpu")
    ring.append(torch.full((n, 8), 5.))
    ring.reset(torch.tensor([1, 2, 3, 4]))
    legs = [1, 0, 3, 2, 5, 4, 8, 6]
    wheels = [9, 7]
    data = SimpleNamespace(
        root_link_pose_w=torch.tensor([[7., -2., .72, 1., 0., 0., 0.]]).repeat(n, 1),
        default_joint_pos=torch.zeros(n, 10),
    )
    actuator = SimpleNamespace(positions_delay_buffer=SimpleNamespace(_circular_buffer=ring), joint_indices=legs)
    robot = Mock(data=data, actuators={"legs": actuator})
    terms = {}
    for name, ids, scale, bias in [("joint_pos", legs, .25, .04), ("joint_vel", wheels, 1., 0.)]:
        terms[name] = SimpleNamespace(
            action_dim=len(ids), _joint_ids=ids, _scale=scale, _offset=torch.full((n, len(ids)), bias),
            raw_actions=torch.zeros(n, len(ids)), processed_actions=torch.zeros(n, len(ids)),
        )
    actions = SimpleNamespace(
        action=torch.zeros(n, 10), prev_action=torch.zeros(n, 10), active_terms=list(terms), get_term=terms.get,
    )
    command = SimpleNamespace(
        is_standing_env=torch.tensor([False, False, True, False, False]),
        command=torch.tensor([[.8, 0., 0.], [.35, 0., .2], [.4, 0., .2], [.1, 0., 0.], [0., 0., -.25]]),
    )
    env = SimpleNamespace(
        num_envs=n, device="cpu", step_dt=.02, common_step_counter=0, extras={"log": {}},
        scene=SimpleNamespace(env_origins=torch.zeros(n, 3)), sim=Mock(), action_manager=actions,
        termination_manager=SimpleNamespace(terminated=torch.zeros(n, dtype=torch.bool),
                                            time_outs=torch.zeros(n, dtype=torch.bool)),
    )
    reset = object.__new__(rsi.CommandAmpRsi)
    reset.data = SimpleNamespace(stand_threshold=.1, sample=Mock(side_effect=sample))
    reset.command, reset.robot, reset.leg_ids = command, robot, legs
    reset.soles, reset.terrain_height = SOLES, flat
    reset.probability, reset.attempts, reset.clearance, reset.max_gap = 1., 3, .001, .005
    reset.stats = rsi.ResetStatistics(env)
    return env, reset, ring


class ResetTests(unittest.TestCase):
    def test_restore_yaw_world_velocities_and_highest_terrain_corner(self):
        state = sample([0])
        pose = torch.tensor([[7., -2., .72, 1., 0., 0., 1.]])
        pose[:, 3:] /= 2**.5

        def terrain(points):
            return torch.where(points[..., 1] > -1.95, .02, 0.)

        root, dz, valid = rsi.place_reference(state, pose, torch.zeros(1), SOLES, terrain, .001, .005)
        self.assertTrue(valid.item())
        torch.testing.assert_close(dz, torch.tensor([.023]))
        torch.testing.assert_close(root[0, :3], torch.tensor([7., -2., .703]))
        torch.testing.assert_close(root[0, 3:7], pose[0, 3:])
        torch.testing.assert_close(root[0, 7:], torch.tensor([0., .4, .01, -.1, 0., -.2]))

    def test_partial_reset_matches_command_and_primes_only_selected_rows(self):
        env, reset, ring = make_env()
        ids = torch.tensor([4, 3, 2, 1])
        before = ring.buffer.clone()
        reset.apply(env, ids)
        torch.testing.assert_close(reset.data.sample.call_args.args[0], torch.tensor([[0., -.25], [.35, .2]]))
        torch.testing.assert_close(reset.command.command[2], torch.zeros(3))
        torch.testing.assert_close(reset.command.command[3], torch.tensor([.1, 0., 0.]))
        torch.testing.assert_close(reset.command.command[1], torch.tensor([.35, 0., .2]))
        call = reset.robot.write_joint_state_to_sim.call_args
        torch.testing.assert_close(call.kwargs["env_ids"], torch.tensor([4, 1]))
        pos, vel = call.args
        torch.testing.assert_close(pos[:, reset.leg_ids], sample([0, 0])["joint_pos"])
        torch.testing.assert_close(vel[:, reset.leg_ids], torch.full((2, 8), -.3))
        torch.testing.assert_close(vel[:, [7, 9]], torch.zeros(2, 2))
        torch.testing.assert_close(ring.buffer[[0, 2, 3]], before[[0, 2, 3]])
        torch.testing.assert_close(ring.buffer[1], pos[1, reset.leg_ids].expand(4, -1))
        actions = env.action_manager
        torch.testing.assert_close(actions.action, actions.prev_action)
        torch.testing.assert_close(actions.action[[0, 2, 3]], torch.zeros(3, 10))
        torch.testing.assert_close(actions.action[1, :8], (pos[1, reset.leg_ids] - .04) / .25)
        torch.testing.assert_close(actions.action[1, 8:], torch.zeros(2))
        reset.robot.set_joint_position_target.assert_called_once()
        env.sim.physics_sim_view.update_articulations_kinematic.assert_called_once()
        self.assertEqual(env.extras["log"]["RSI/reset_fraction"], .5)

    def test_rejection_misses_and_exhausted_retries_preserve_default(self):
        env, reset, _ = make_env()
        ids = torch.tensor([1, 4])
        reset.terrain_height = lambda p: torch.full_like(p[..., 2], -torch.inf)
        reset.apply(env, ids)
        self.assertEqual(reset.data.sample.call_count, 3)
        reset.robot.write_root_link_state_to_sim.assert_not_called()
        reset.robot.write_joint_state_to_sim.assert_not_called()
        self.assertEqual(env.extras["log"]["RSI/fallback_fraction"], 1.)
        state = sample([0])
        state["foot_contact"][:] = True
        _, _, valid = rsi.place_reference(
            state, reset.robot.data.root_link_pose_w[:1], torch.zeros(1), SOLES, flat, .001, .005
        )
        self.assertFalse(valid.item())

    def test_mixed_probability_and_retry_only_rejected_rows(self):
        env, reset, _ = make_env()
        reset.probability = .5
        initial = sample([0, 4])
        initial["foot_contact"][1] = True  # planned double support with the second foot too high
        reset.data.sample.side_effect = [initial, sample([4])]
        with patch.object(torch, "rand", return_value=torch.tensor([.1, .8, .3])):
            reset.apply(env, torch.tensor([0, 1, 4]))
        first, retry = reset.data.sample.call_args_list
        torch.testing.assert_close(first.args[0], torch.tensor([[.8, 0.], [0., -.25]]))
        torch.testing.assert_close(retry.args[0], torch.tensor([[0., -.25]]))
        reset.robot.write_root_link_state_to_sim.assert_called_once()
        written = reset.robot.write_root_link_state_to_sim.call_args.kwargs["env_ids"]
        torch.testing.assert_close(written, torch.tensor([0, 4]))
        self.assertEqual(env.extras["log"]["RSI/fallback_fraction"], 0.)
        self.assertAlmostEqual(env.extras["log"]["RSI/reset_fraction"].item(), 2 / 3)

    def test_no_moving_command_and_early_failure_accounting(self):
        env, reset, _ = make_env()
        reset.apply(env, torch.tensor([2, 3]))
        reset.data.sample.assert_not_called()
        reset.apply(env, torch.tensor([1, 4]))
        env.common_step_counter = 20
        env.termination_manager.terminated[[1, 2]] = True
        env.termination_manager.time_outs[3] = True
        reset.apply(env, torch.tensor([1, 2, 3]))
        env.common_step_counter = 51
        env.termination_manager.terminated[4] = True
        reset.apply(env, torch.tensor([4]))
        self.assertEqual(env.extras["log"]["RSI/early_failure_rate"], .5)
        self.assertEqual(env.extras["log"]["RSI/default_early_failure_rate"], 1.)


class IntegrationTests(unittest.TestCase):
    def test_training_configuration_play_and_zero_probability(self):
        # Isolate the actual config method without importing Isaac Sim's environment modules.
        tree = ast.parse((LEG / "flat_env_cfg.py").read_text())
        cls = next(node for node in tree.body if getattr(node, "name", None) == "LWLegFlatCommandAmpEnvCfg")
        cls.bases = []
        cls.decorator_list = []
        cls.body = [node for node in cls.body if getattr(node, "name", None) == "configure_command_amp_rsi"]
        namespace = {"Path": Path}
        exec(compile(ast.Module([cls], type_ignores=[]), "flat_env_cfg.py", "exec"), namespace)
        env_type = namespace[cls.name]
        env = env_type()
        play = type("LWLegFlatCommandAmpEnvCfg_Play", (env_type,), {})()
        cfg = SimpleNamespace(amp_rsi_probability=.5, amp_rsi_dataset_version=PACKAGE.name, amp_rsi_path="",
                              amp_motion_files=["*.txt"], amp_dataset_version=VERSION, amp_stand_threshold=.1,
                              amp_rsi_phase_balanced_sampling=True, amp_rsi_cruise_only=True,
                              amp_rsi_ground_clearance=.001, amp_rsi_max_support_gap=.005,
                              amp_rsi_max_resample_attempts=3)
        env.configure_command_amp_rsi(cfg, ROOT)
        self.assertEqual(env.command_amp_rsi["package"], str(PACKAGE.resolve()))
        self.assertEqual(env.command_amp_rsi["probability"], .5)
        play.configure_command_amp_rsi(cfg, ROOT)
        self.assertIsNone(play.command_amp_rsi)
        cfg.amp_rsi_probability = 0.
        env.configure_command_amp_rsi(cfg, ROOT)
        self.assertIsNone(env.command_amp_rsi)

    def test_reset_order_no_mid_episode_hook_and_disabled_path(self):
        events = []

        class Base:
            device = "cpu"

            def load_managers(self):
                events.append("load")

            def _reset_idx(self, ids):
                events.append("new commands")

        manager = Mock()
        manager.return_value.apply.side_effect = lambda env, ids: events.append(("restore", ids.tolist()))
        with patch.dict(sys.modules, {
            "isaaclab.envs": SimpleNamespace(ManagerBasedRLEnv=Base),
            "lw_test.command_amp_rsi": SimpleNamespace(CommandAmpRsi=manager),
        }):
            cls = load_module("lw_test.command_amp_env", LEG / "command_amp_env.py").LWLegCommandAmpEnv
        env = cls()
        env.cfg = SimpleNamespace(command_amp_rsi=None)
        env.load_managers()
        env._reset_idx([1])
        manager.assert_not_called()
        self.assertNotIn("step", cls.__dict__)
        env.cfg.command_amp_rsi = {"probability": .5}
        env.load_managers()
        env._reset_idx([2, 0])
        self.assertEqual(events, ["load", "new commands", "load", "new commands", ("restore", [2, 0])])


@unittest.skipUnless(PACKAGE.is_dir(), "Requires the sibling LW_datasets RSI v1 package")
class PairedDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = {
            "package": str(PACKAGE), "dataset_version": VERSION, "stand_threshold": .1,
            "motion_files": [str(ROOT / "source/robot_lab/robot_lab/datasets/LW" / VERSION / "motion_amp_expert/*.txt")],
            "phase_balanced_sampling": True, "cruise_only": True,
        }
        cls.data = rsi.ReferenceStates(cls.cfg, .02, "cpu")
        cls.amp = CommandConditionedAMPLoader(
            "cpu", .02, cls.cfg["motion_files"], 10, stand_threshold=.1, frame_dim=28, phase_balanced_sampling=True,
        )

    def test_exact_cruise_and_source_alignment(self):
        db, amp = self.data, self.amp
        torch.testing.assert_close(db.starts, amp.starts)
        torch.testing.assert_close(db.lengths, amp.window_counts + 10)
        self.assertEqual(db.lengths[db.phases == 40].sum(), 41280)
        self.assertEqual(db.lengths[db.phases == 1].sum(), 41)
        x = db.states
        q = x["root_quat"]
        heading = math_utils.yaw_quat(q)
        nominal = torch.tensor([0., 0., -.4363, .4363, -2.234, 2.234, -.4712, .4712])
        rel_feet = math_utils.quat_apply_inverse(
            q[:, None].expand(-1, 2, -1), x["foot_pos"] - x["root_pos"][:, None],
        )
        restored = torch.cat((
            math_utils.quat_apply_inverse(heading, x["root_lin_vel"]),
            math_utils.quat_apply_inverse(heading, x["root_ang_vel"]),
            x["joint_pos"] - nominal, x["joint_vel"], rel_feet.flatten(1),
        ), dim=1)
        torch.testing.assert_close(restored, amp.frames, rtol=0, atol=1e-5)

    def test_clip_probabilities_match_and_reset_includes_last_frame(self):
        query = torch.tensor([[.35, .2], [0., -.35], [-.8, 0.], [.05, .05]]).repeat(500, 1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(12)
            expected = self.amp.sample_clip_ids(query)
            torch.manual_seed(12)
            torch.testing.assert_close(self.data.sample_clip_ids(query), expected)
            offsets = self.data.sample_offsets(torch.full((40000,), 200), torch.full((40000,), 40))
        self.assertEqual(offsets.max(), 199)
        self.assertTrue(torch.all((torch.bincount(offsets % 40) - 1000).abs() < 150))

    def test_reject_incompatible_package(self):
        with self.assertRaisesRegex(ValueError, "version"):
            rsi.ReferenceStates({**self.cfg, "dataset_version": "other"}, .02, "cpu")
        with self.assertRaisesRegex(ValueError, "timestep"):
            rsi.ReferenceStates(self.cfg, .01, "cpu")
        with self.assertRaisesRegex(ValueError, "checksum"):
            rsi._checked_bytes(PACKAGE / "manifest.json", "0" * 64)


if __name__ == "__main__":
    unittest.main()
