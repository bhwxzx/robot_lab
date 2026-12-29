# SPDX-License-Identifier: BSD-3-Clause
"""Replay a paired LW Leg AMP/RSI recording from frame zero without stepping physics."""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from zipfile import BadZipFile

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class Motion:
    """World root-link pose (XYZ, XYZW), world link twist and eight absolute joint states."""

    dt: float
    joint_names: tuple[str, ...]
    pose: torch.Tensor
    velocity: torch.Tensor
    joint_pos: torch.Tensor
    joint_vel: torch.Tensor

    def __len__(self):
        return len(self.pose)


def paired_paths(path: Path) -> tuple[Path, Path]:
    """Find the AMP text file and the root of its sibling RSI package."""
    path = path.expanduser().resolve(strict=True)
    root = path.parent.parent
    if path.suffix == ".txt" and path.parent.name == "motion_amp_expert":
        return path, root.with_name(root.name + "_rsi")
    if path.suffix == ".npz" and path.parent.name == "motion_rsi" and root.name.endswith("_rsi"):
        amp = root.with_name(root.name.removesuffix("_rsi")) / "motion_amp_expert"
        return amp / path.with_suffix(".txt").name, root
    raise ValueError("Expected a release motion_amp_expert/*.txt or its paired motion_rsi/*.npz")


class AmpRelease:
    """Use the training loader's checksum, timestamp, name and WXYZ-to-XYZW checks on CPU."""

    def __init__(self, root: Path, package: Path):
        from robot_lab.rl.amp_data import motion_release
        from robot_lab.rl.amp_rsi_data import AmpReferenceStates

        patterns = [glob.escape(str(root / "motion_amp_expert")) + "/motion_*.txt"]
        self.paths, self.hashes, _ = motion_release(patterns, root.name)
        # Keep start-up and braking. Do not draw random RSI resets or discriminator windows.
        cfg = dict(
            package=str(package), dataset_version=root.name, motion_files=patterns,
            cruise_only=False, phase_balanced_sampling=False, stand_threshold=0.1,
        )
        self.dt = float(json.loads((package / "manifest.json").read_bytes())["frame_duration"])
        if not math.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("Invalid RSI frame duration")
        self.reference = AmpReferenceStates(cfg, self.dt, "cpu")

    def load_motion(self, path: Path) -> Motion:
        import torch
        from robot_lab.rl.amp_data import motion_segment

        if path not in self.paths:
            raise ValueError(f"Not a member of this AMP release: {path}")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != self.hashes[f"motion_amp_expert/{path.name}"]:
            raise ValueError(f"AMP checksum mismatch: {path}")
        clip = json.loads(raw)
        # Validate the full 28-column input, but never use the cropped training segment for playback.
        motion_segment(clip, self.dt, conditioned=True)
        ref = self.reference
        i = self.paths.index(path)
        start, count = int(ref.starts[i]), int(ref.lengths[i])
        if (clip["FrameDuration"] != self.dt or len(clip["Frames"]) != count
                or clip["JointNames"] != ref.joint_names or clip["FootNames"] != ref.foot_names):
            raise ValueError(f"AMP and RSI timing or layout mismatch: {path}")
        state = {key: value[start:start + count] for key, value in ref.states.items()}
        frames = torch.tensor(clip["Frames"], dtype=torch.float32)
        nominal = frames.new_tensor(clip["NominalJointPositions"])
        if (not torch.allclose(state["joint_pos"], frames[:, 6:14] + nominal, atol=1e-6, rtol=1e-6)
                or not torch.equal(state["joint_vel"], frames[:, 14:22])):
            raise ValueError(f"AMP and RSI joint states disagree: {path}")
        return Motion(
            self.dt, tuple(ref.joint_names),
            torch.cat((state["root_pos"], state["root_quat"]), dim=1),
            torch.cat((state["root_lin_vel"], state["root_ang_vel"]), dim=1),
            state["joint_pos"].clone(), state["joint_vel"].clone(),
        )


@contextmanager
def create_scene(physics, device, viz, dt):
    """Import Native components only after validation, for a single LW leg articulation."""
    import isaaclab.sim as sim_utils
    from isaaclab.app import launch_simulation
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.utils import configclass
    from robot_lab.assets.LW import make_lw_cfg
    from robot_lab.sim import RobotLabPhysicsCfg
    from robot_lab.sim.lw_ground import BACKGROUND_COLOR, ground_material

    @configclass
    class ReplaySceneCfg(InteractiveSceneCfg):
        ground = AssetBaseCfg(
            prim_path="/World/Ground",
            spawn=sim_utils.CuboidCfg(size=(40.0, 40.0, 0.02), visual_material=ground_material()),
            init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.01)),
        )
        robot = make_lw_cfg("leg").replace(prim_path="{ENV_REGEX_NS}/Robot")
        light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2000.0))

    cfg = sim_utils.SimulationCfg(device=device, dt=dt, physics=getattr(RobotLabPhysicsCfg(), physics))
    scene_cfg = ReplaySceneCfg(num_envs=1, env_spacing=4.0)
    if viz == "newton_gl":
        from isaaclab.visualizers.visualizer_cfg import VisualizerCfg, WindowCfg
        from isaaclab_visualizers.newton import NewtonGLBackendCfg

        cfg.visualizer_cfgs = [
            VisualizerCfg(
                backend=NewtonGLBackendCfg(),
                headless=False,
                background_color=BACKGROUND_COLOR,
                window=WindowCfg(size=(640, 384)),
                enable_markers=False,
            )
        ]
        cfg.default_visualizer_cfg = None
    with (launch_simulation((cfg, scene_cfg), {"visualizer": [viz], "device": device}),
          sim_utils.build_simulation_context(sim_cfg=cfg) as sim,
          closing(InteractiveScene(scene_cfg)) as scene):
        sim.reset()
        manager = sim.backend_manager
        actual = type(manager if physics == "ovphysx" else manager.backend.solver_ops).__name__
        if actual != {"ovphysx": "OvPhysxManager", "newton_mjwarp": "MJWarpSolver"}[physics]:
            raise RuntimeError(f"Unexpected physics backend: {actual}")
        if len(sim.visualizers) != int(viz != "none") or not math.isclose(sim.get_physics_dt(), dt):
            raise RuntimeError("Unexpected LW viewer or timestep")
        yield sim, scene


def write_frame(sim, scene, pose, velocity, position, speed, dt):
    robot = scene["robot"]
    robot.write_joint_position_to_sim_index(position=position)
    robot.write_joint_velocity_to_sim_index(velocity=speed)
    robot.write_root_link_pose_to_sim_index(root_pose=pose)
    # RSI velocities are measured at base_link, not the center of mass.
    robot.write_root_link_velocity_to_sim_index(root_velocity=velocity)
    sim.forward()
    scene.update(dt)


def replay(motion, sim, scene, frames, loops, fps=None):
    """Map public joint names once, keep wheel defaults, and follow the robot in environment zero."""
    if not 1 <= frames <= len(motion) or loops < 1:
        raise ValueError("Expected a positive frame count within the clip and positive loops")
    robot = scene["robot"]
    names = tuple(robot.joint_names)
    if len(names) != 10 or set(names) != {*motion.joint_names, "left_wheel_joint", "right_wheel_joint"}:
        raise ValueError(f"Unexpected LW joint layout: {names}")
    ids = [names.index(name) for name in motion.joint_names]
    positions = robot.data.default_joint_pos.torch.expand(frames, -1).clone()
    speeds = positions.new_zeros(positions.shape)
    positions[:, ids] = motion.joint_pos[:frames].to(sim.device)
    speeds[:, ids] = motion.joint_vel[:frames].to(sim.device)
    poses = motion.pose[:frames].to(sim.device, copy=True)
    poses[:, :3] += scene.env_origins
    velocities = motion.velocity[:frames].to(sim.device)
    viewer = sim.visualizers[0] if sim.visualizers else None
    period = motion.dt if fps is None else 1.0 / fps
    steps = sim.get_physics_step_count()
    played = 0
    for _ in range(loops):
        for i in range(frames):
            start = time.monotonic()
            row = slice(i, i + 1)
            write_frame(sim, scene, poses[row], velocities[row], positions[row], speeds[row], motion.dt)
            if viewer is not None:
                x, y, z = robot.data.root_link_pos_w.torch[0].tolist()
                sim.set_camera_view([x + 1.55, y - 1.9, z + 0.65], [x, y, z])
                sim.render()
            if sim.get_physics_step_count() != steps:
                raise RuntimeError("Physics advanced during AMP replay")
            played += 1
            if viewer is not None:
                if not viewer.is_running():
                    return played
                time.sleep(max(0.0, period - (time.monotonic() - start)))
    return played


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--motion_file", type=Path, required=True, help="Official AMP TXT or paired RSI NPZ")
    parser.add_argument("--validate-only", action="store_true", help="Check paired data on CPU without simulation")
    parser.add_argument("--physics", choices=("ovphysx", "newton_mjwarp"), default="ovphysx")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--viz", choices=("none", "newton_gl"), default="none")
    parser.add_argument("--headless", action="store_true", help="Require --viz none")
    parser.add_argument("--frames", type=int, help="Frames per pass from frame zero (default: entire clip)")
    parser.add_argument("--loops", type=int, default=1, help="Number of complete passes")
    parser.add_argument("--fps", type=float, help="Viewer pacing only (default: source rate)")
    args = parser.parse_args(argv)
    if args.loops < 1 or (args.frames is not None and args.frames < 1):
        parser.error("--frames and --loops must be positive")
    if args.headless and args.viz != "none":
        parser.error("--headless requires --viz none")
    if args.fps is not None and (not math.isfinite(args.fps) or args.fps <= 0):
        parser.error("--fps must be finite and positive")
    return parser, args


def main(argv=None):
    parser, args = parse_args(argv)
    try:
        path, package = paired_paths(args.motion_file)
        motion = AmpRelease(path.parent.parent, package).load_motion(path)
        frames = args.frames if args.frames is not None else len(motion)
        if frames > len(motion):
            parser.error(f"--frames exceeds the {len(motion)} available frames")
    except (OSError, ValueError, KeyError, TypeError, BadZipFile) as error:
        parser.error(f"Invalid paired AMP data: {error}")
    print(f"[LW] {path.name} + RSI: {len(motion)} frames at {1 / motion.dt:g} Hz")
    if args.validate_only:
        return
    import torch

    with create_scene(args.physics, args.device, args.viz, motion.dt) as (sim, scene), torch.inference_mode():
        played = replay(motion, sim, scene, frames, args.loops, args.fps)
    print(f"[LW] Replayed {played} frames ({args.physics}, {args.viz})")


if __name__ == "__main__":
    main()
