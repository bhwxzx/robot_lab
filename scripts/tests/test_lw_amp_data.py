# SPDX-License-Identifier: BSD-3-Clause
"""Check the real paired releases and synthetic AMP boundary cases on CPU."""

import contextlib
import hashlib
import io
import json
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

import robot_lab.tasks  # noqa: F401
from robot_lab.rl.amp_data import AmpExpert, motion_segment
from robot_lab.rl.amp_rsi_data import AmpReferenceStates, rsi_settings
from robot_lab.tasks.manager_based.locomotion.velocity.config.LW.LW_Leg.agents.rsl_rl_amp_cfg import LWFlatAmpRunnerCfg
from scripts.tools.amp import replay_amp_data as replay


class ExpertTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(42)
        cls.cfg = LWFlatAmpRunnerCfg().to_dict()
        cls.expert = AmpExpert(cls.cfg, 0.02, "cpu")
        cls.root = Path(cls.cfg["amp_motion_files"][0]).parent.parent
        cls.paths = sorted((cls.root / "motion_amp_expert").glob("motion_*.txt"))

    def test_reference_path_override_and_corruption(self):
        local = rsi_settings(self.cfg)
        cfg = rsi_settings({**self.cfg, "amp_rsi_dataset_version": "missing", "amp_rsi_path": local["package"]})
        self.assertEqual(cfg, local)
        missing = {**cfg, "package": "/missing/lw_rsi"}
        with self.assertRaisesRegex(FileNotFoundError, "amp_rsi_path"):
            AmpReferenceStates(missing, .02, "cpu")
        original = Path.read_bytes
        for extension in (".txt", ".npz", ".json"):
            def damaged(path):
                raw = original(path)
                return raw + b"!" if path.suffix == extension else raw

            with self.subTest(extension=extension), patch.object(Path, "read_bytes", damaged):
                with self.assertRaisesRegex(ValueError, "checksum"):
                    AmpReferenceStates(cfg, .02, "cpu")

    def test_pairing_and_feature_projection(self):
        rsi = self.root.with_name(self.root.name + "_rsi")
        release = replay.AmpRelease(self.root, rsi)
        manifest = json.loads((rsi / "manifest.json").read_bytes())
        self.assertEqual(manifest["source_sha256sums"], self.expert.identity["sha256"])
        self.assertEqual(manifest["format_version"], "lw_rsi_v1")
        self.assertEqual(len(self.paths), 153)
        records = {r["amp_file"]: r for r in manifest["trajectories"]}
        self.assertEqual(set(records), {p.name for p in self.paths})
        frames = 0
        for i, path in enumerate(self.paths):
            raw, record = path.read_bytes(), records[path.name]
            self.assertEqual(hashlib.sha256(raw).hexdigest(), record["amp_sha256"])
            self.assertEqual(hashlib.sha256((rsi / record["file"]).read_bytes()).hexdigest(), record["sha256"])
            clip = json.loads(raw)
            self.assertEqual(len(clip["Frames"]), record["frames"])
            motion = release.load_motion(path)
            self.assertEqual((len(motion), motion.dt, list(motion.joint_names)),
                             (record["frames"], clip["FrameDuration"], clip["JointNames"]))
            with np.load(rsi / record["file"], allow_pickle=False) as state:
                pose = np.column_stack((state["root_pos"], state["root_quat"][:, [1, 2, 3, 0]]))
                velocity = np.column_stack((state["root_lin_vel"], state["root_ang_vel"]))
                for actual, expected in (
                    (motion.pose, pose), (motion.velocity, velocity),
                    (motion.joint_pos, state["joint_pos"]), (motion.joint_vel, state["joint_vel"]),
                ):
                    np.testing.assert_array_equal(actual.numpy(), expected.astype(np.float32))
            frames += record["frames"]
            first = round(clip.get("CruiseStart", 0) / 0.02)
            count = int(self.expert.counts[i])
            start = int(self.expert.starts[i])
            if clip["ClipType"] == "episode":
                self.assertEqual(first + count + 9, round(clip["BrakeStart"] / 0.02))
            else:
                self.assertEqual(count, 41)
            expected = torch.tensor(clip["Frames"])[first : first + count + 9, 6:28]
            if clip["ClipType"] == "stand":
                expected = torch.cat((expected, expected[:9]))
            torch.testing.assert_close(self.expert.frames[start : start + count + 9], expected)
            self.assertAlmostEqual(self.expert.weights[i].item(), clip["MotionWeight"], places=7)
        self.assertEqual(frames, 109353)

    def test_replay_validation_is_simulator_free(self):
        stand = next(path for path in self.paths if "stand" in path.name)
        _, rsi = replay.paired_paths(stand)
        npz = rsi / "motion_rsi" / stand.with_suffix(".npz").name
        self.assertEqual(replay.paired_paths(npz), (stand, rsi))
        probe = """
import runpy, sys
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
assert {"isaaclab", "isaacsim", "omni.kit.app", "rsl_rl", "robot_lab.tasks"}.isdisjoint(sys.modules)
"""
        result = subprocess.run([sys.executable, "-B", "-c", probe, replay.__file__, "--motion_file", str(npz),
                                 "--validate-only"], capture_output=True, text=True, timeout=45)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("41 frames at 50 Hz", result.stdout)

    def test_invalid_replay_never_opens_a_scene(self):
        path = self.paths[0]
        original = Path.read_bytes
        with patch.object(replay, "create_scene") as launch, contextlib.redirect_stderr(io.StringIO()):
            for args in (["--frames", "0"], ["--loops", "-1"], ["--frames", "999999"],
                         ["--headless", "--viz", "newton_gl"], ["--fps", "nan"], ["--data_type", "relative"]):
                with self.subTest(args=args), self.assertRaises(SystemExit) as error:
                    replay.main(["--motion_file", str(path), *args])
                self.assertEqual(error.exception.code, 2)

            def wrong_clip(p):
                if p.name == path.with_suffix(".npz").name:
                    return original(p.with_name(self.paths[1].with_suffix(".npz").name))
                return original(p)

            with patch.object(Path, "read_bytes", wrong_clip), self.assertRaises(SystemExit) as error:
                replay.main(["--motion_file", str(path)])
            self.assertEqual(error.exception.code, 2)
            launch.assert_not_called()

    def test_native_replay_config_without_launch(self):
        from isaaclab.app import validate_launch

        class Checked(Exception):
            pass

        def check(configs, options):
            sim, scene = configs
            _, runtimes = validate_launch(configs, options)
            self.assertFalse(runtimes)
            self.assertEqual(type(sim.physics).__name__, expected)
            if backend == "newton_mjwarp":
                self.assertEqual(type(sim.physics.solver_cfg).__name__, "MJWarpSolverCfg")
            self.assertEqual((sim.dt, scene.num_envs), (.02, 1))
            self.assertEqual(options["visualizer"], [viewer])
            raise Checked()

        with patch("isaaclab.app.launch_simulation", side_effect=check):
            for backend, expected in (("ovphysx", "OvPhysxCfg"), ("newton_mjwarp", "NewtonCfg")):
                for viewer in ("none", "newton_gl"):
                    with self.subTest(backend=backend, viewer=viewer), self.assertRaises(Checked):
                        with replay.create_scene(backend, "cuda:0", viewer, .02):
                            self.fail("unexpected simulation")

    def test_bounded_link_replay_and_joint_mapping(self):
        from robot_lab.assets.LW import LW_JOINT_NAMES

        path, rsi = replay.paired_paths(self.paths[0])
        motion = replay.AmpRelease(self.root, rsi).load_motion(path)
        original = motion.pose.clone()
        names = tuple(reversed(LW_JOINT_NAMES))
        ids = [names.index(name) for name in motion.joint_names]
        trace = Mock()
        defaults = torch.arange(10, dtype=torch.float32).reshape(1, 10)
        robot = SimpleNamespace(
            joint_names=names, data=SimpleNamespace(default_joint_pos=SimpleNamespace(torch=defaults)),
            write_joint_position_to_sim_index=trace.position, write_joint_velocity_to_sim_index=trace.speed,
            write_root_link_pose_to_sim_index=trace.pose, write_root_link_velocity_to_sim_index=trace.velocity,
        )

        class Scene(dict):
            env_origins = torch.tensor([[1., -2., .25]])
            update = trace.update

        scene = Scene(robot=robot)
        sim = SimpleNamespace(device="cpu", visualizers=[], forward=trace.forward, get_physics_step_count=lambda: 7)
        self.assertEqual(replay.replay(motion, sim, scene, 2, 2), 4)
        self.assertEqual([call[0] for call in trace.mock_calls],
                         ["position", "speed", "pose", "velocity", "forward", "update"] * 4)
        for i, frame in enumerate((0, 1, 0, 1)):
            expected_pose = original[frame:frame + 1].clone()
            expected_pose[:, :3] += scene.env_origins
            torch.testing.assert_close(trace.pose.call_args_list[i].kwargs["root_pose"], expected_pose)
            root_velocity = trace.velocity.call_args_list[i].kwargs["root_velocity"]
            torch.testing.assert_close(root_velocity[0], motion.velocity[frame])
            position = trace.position.call_args_list[i].kwargs["position"][0]
            speed = trace.speed.call_args_list[i].kwargs["velocity"][0]
            torch.testing.assert_close(position[ids], motion.joint_pos[frame])
            torch.testing.assert_close(speed[ids], motion.joint_vel[frame])
            torch.testing.assert_close(position[:2], defaults[0, :2])
            torch.testing.assert_close(speed[:2], torch.zeros(2))
            self.assertEqual(trace.update.call_args_list[i].args, (motion.dt,))
        torch.testing.assert_close(motion.pose, original)
        # A closed viewer stops the bounded loop after the frame that processed the close event.
        robot.data.root_link_pos_w = SimpleNamespace(torch=torch.tensor([[2., -1., .5]]))
        sim.visualizers = [SimpleNamespace(is_running=lambda: False)]
        sim.set_camera_view, sim.render = Mock(), Mock()
        self.assertEqual(replay.replay(motion, sim, scene, 2, 2), 1)
        self.assertEqual(sim.set_camera_view.call_args.args[1], [2., -1., .5])
        sim.render.assert_called_once_with()
        sim.visualizers = []
        sim.get_physics_step_count = Mock(side_effect=[7, 8])
        with self.assertRaisesRegex(RuntimeError, "Physics advanced"):
            replay.replay(motion, sim, scene, 1, 1)

    def test_weighted_phase_balanced_starts(self):
        expert = self.expert
        self.assertEqual(expert.identity["sampling"], "motion_weight")
        source = torch.tensor([json.loads(path.read_bytes())["MotionWeight"] for path in self.paths])
        torch.testing.assert_close(expert.weights / expert.weights.sum(), source / source.sum())
        self.assertGreater(source.max(), source.min())
        starts = expert.preloaded
        self.assertEqual(len(starts), 200000)
        self.assertEqual(expert.counts.sum().item(), 39953)
        ids = torch.searchsorted(expert.starts, starts, right=True) - 1
        offsets = starts - expert.starts[ids]
        self.assertTrue(((offsets >= 0) & (offsets < expert.counts[ids])).all())
        self.assertEqual(len(ids.unique()), 153)
        stand = expert.weights.argmax()
        self.assertAlmostEqual((ids == stand).float().mean().item(), 0.05, delta=0.003)
        self.assertEqual(expert.phases[stand].item(), 1)
        for period in expert.phases.unique().tolist():
            if period > 1:
                mask = expert.phases[ids] == period
                counts = (offsets[mask] % period).bincount(minlength=period).float()
                self.assertLess((counts / counts.mean() - 1).abs().max().item(), 0.15)
        self.assertEqual(expert.sample(97).shape, (97, 220))

    def test_interpolation_and_seam(self):
        path = next(p for p in self.paths if "stand" in p.name)
        clip = json.loads(path.read_bytes())
        clip["Frames"] = [[float(i)] * 28 for i in range(5)]
        frames, wrap = motion_segment(clip, 0.01)
        self.assertFalse(wrap)
        np.testing.assert_allclose(frames[:, 0], np.arange(9) * 0.5)
        clip["Frames"] = [[1.0] * 28] * 5
        self.assertTrue(motion_segment(clip, 0.02)[1])

    def test_bad_release_fails_closed(self):
        clip = json.loads(self.paths[0].read_bytes())
        for key, value in (
            ("FrameLayout", []), ("JointNames", list(reversed(clip["JointNames"]))),
            ("FootNames", list(reversed(clip["FootNames"]))), ("RootVelocityFrame", "world"),
            ("FrameDuration", 0), ("Frames", [[0.0] * 22]), ("Frames", [[float("nan")] * 28]),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                motion_segment({**clip, key: value}, 0.02)
        with self.assertRaisesRegex(ValueError, "complete"):
            AmpExpert({**self.cfg, "amp_motion_files": [str(self.paths[0])]}, 0.02, "cpu")


if __name__ == "__main__":
    unittest.main()
