# SPDX-License-Identifier: Apache-2.0
"""One Native LW articulation, with FK refreshes independent of the optional viewer."""

from contextlib import closing, contextmanager
from pathlib import Path
import time

import numpy as np
import torch

import isaaclab.sim as sim_utils
from isaaclab.app import launch_simulation
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.utils import configclass
from robot_lab.assets.LW import LW_BODY_NAMES, LW_JOINT_NAMES, make_lw_cfg
from robot_lab.sim import RobotLabPhysicsCfg
from robot_lab.sim.lw_ground import BACKGROUND_COLOR, ground_material

if __package__:
    from .lw_motion_io import BACKENDS, DT, ROBOTS, SHAPES, check_destination
else:
    from lw_motion_io import BACKENDS, DT, ROBOTS, SHAPES, check_destination


@configclass
class MotionSceneCfg(InteractiveSceneCfg):
    # A local visual surface avoids remote ground USD and texture requests during FK.
    ground = AssetBaseCfg(
        prim_path="/World/Ground",
        spawn=sim_utils.CuboidCfg(size=(12.0, 12.0, 0.02), visual_material=ground_material()),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -0.01)),
    )
    robot = make_lw_cfg().replace(prim_path="{ENV_REGEX_NS}/Robot")
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2000.0))


@contextmanager
def _scene(robot, physics, device, viz, capture):
    if physics not in BACKENDS or robot not in ROBOTS or viz not in ("none", "newton_gl"):
        raise ValueError("unknown LW mode, physics backend or viewer")
    cfg = sim_utils.SimulationCfg(device=device, dt=DT, physics=getattr(RobotLabPhysicsCfg(), physics))
    scene_cfg = MotionSceneCfg(num_envs=1, env_spacing=4.0)
    scene_cfg.robot = make_lw_cfg(ROBOTS[robot]).replace(prim_path="{ENV_REGEX_NS}/Robot")
    if viz == "newton_gl":
        from isaaclab.visualizers.visualizer_cfg import VisualizerCfg, WindowCfg
        from isaaclab_visualizers.newton import NewtonGLBackendCfg

        cfg.visualizer_cfgs = [
            VisualizerCfg(
                backend=NewtonGLBackendCfg(),
                headless=capture,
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
            raise RuntimeError(f"unexpected physics backend: {actual}")
        if len(sim.visualizers) != int(viz != "none") or sim.get_physics_dt() != DT:
            raise RuntimeError("unexpected Native viewer or timestep")
        asset = scene["robot"]
        if tuple(asset.joint_names) != LW_JOINT_NAMES or tuple(asset.body_names) != LW_BODY_NAMES:
            raise RuntimeError("unexpected public LW joint/body order")
        print(f"[LW] {actual}, {device}, {viz}, {robot}", flush=True)
        yield sim, scene


def _write_frame(sim, scene, pose, velocity, position, speed):
    robot = scene["robot"]
    world = pose.clone()
    world[:, :3] += scene.env_origins
    robot.write_joint_position_to_sim_index(position=position)
    robot.write_joint_velocity_to_sim_index(velocity=speed)
    robot.write_root_link_pose_to_sim_index(root_pose=world)
    robot.write_root_com_velocity_to_sim_index(root_velocity=velocity)
    sim.forward()
    scene.update(DT)
    data = robot.data
    return dict(joint_pos=data.joint_pos.torch[0], joint_vel=data.joint_vel.torch[0],
                body_pos_w=data.body_link_pos_w.torch[0] - scene.env_origins[0],
                body_quat_w=data.body_link_quat_w.torch[0],
                body_lin_vel_w=data.body_com_lin_vel_w.torch[0], body_ang_vel_w=data.body_com_ang_vel_w.torch[0])


def _show(sim, target, index, capture_dir, keyframes):
    eye = target + np.array([1.55, -1.9, 0.65])
    sim.set_camera_view(eye.tolist(), target.tolist())
    sim.render()
    viewer, = sim.visualizers
    if capture_dir is None:
        if not viewer.is_running():
            raise InterruptedError("LW viewer closed")
    elif index in keyframes:
        from PIL import Image

        frame = viewer.render_rgb_array()
        if frame is None or frame.shape != (384, 640, 3) or frame.dtype != np.uint8 or frame.std() < 2:
            raise RuntimeError("invalid Native frame")
        with (capture_dir / f"frame-{index:04d}.png").open("xb") as stream:
            Image.fromarray(frame).save(stream, format="PNG")


@torch.inference_mode()
def run(samples, robot, physics, device, *, frames=None, loops=1, viz="none", capture_dir=None):
    """Author frames starting at zero. Copy proxies before the next FK refresh."""
    frames = len(samples) if frames is None else frames
    if not 1 <= frames <= len(samples) or loops < 1:
        raise ValueError("expected a positive frame count within the motion and positive loops")
    if capture_dir is not None:
        if viz != "newton_gl" or loops != 1:
            raise ValueError("capture requires one pass with --viz newton_gl")
        capture_dir = check_destination(Path(capture_dir) / "frame-0000.png", suffix=".png").parent
        capture_dir.mkdir(exist_ok=False)
    keyframes = {0, frames // 4, frames // 2, 3 * frames // 4, frames - 1}
    torch.manual_seed(42)
    with _scene(robot, physics, device, viz, capture_dir is not None) as (sim, scene):
        start_steps = sim.get_physics_step_count()
        buffers = {k: torch.empty((frames, *shape), device=sim.device, dtype=torch.float32)
                   for k, shape in SHAPES.items()}
        inputs = [field[:frames].to(sim.device).contiguous() for field in
                  (samples.pose, samples.velocity, samples.joint_pos, samples.joint_vel)]
        for _ in range(loops):
            for frame in range(frames):
                start = time.monotonic()
                state = _write_frame(sim, scene, *(x[frame:frame + 1] for x in inputs))
                for key, data in state.items():
                    buffers[key][frame].copy_(data)
                if viz != "none":
                    target = scene["robot"].data.body_link_pos_w.torch[0, 0].cpu().numpy()
                    _show(sim, target, frame, capture_dir, keyframes)
                    if capture_dir is None:
                        time.sleep(max(0.0, DT - (time.monotonic() - start)))
        if sim.get_physics_step_count() != start_steps:
            raise RuntimeError("physics advanced during kinematic playback")
        result = {key: value.cpu().numpy() for key, value in buffers.items()}
    if not all(np.isfinite(a).all() for a in result.values()):
        raise ValueError("nonfinite Native state")
    return result
