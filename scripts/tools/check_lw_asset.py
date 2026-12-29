# SPDX-License-Identifier: Apache-2.0

"""Exercise the LW asset on flat ground, independently of task registration or training."""

import argparse
import json
import os
import time
from contextlib import closing, contextmanager
from itertools import combinations
from pathlib import Path

import warp as wp

wp.config.enable_backward = False

import torch

import isaaclab.sim as sim_utils
from isaaclab.app import launch_simulation
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass

from robot_lab.assets.LW import (
    LW_BODY_NAMES,
    LW_FILTERED_BODY_PAIRS,
    LW_JOINT_NAMES,
    apply_lw_collision_filters,
    lw_body_prims,
    make_lw_cfg,
    reset_lw_actuator_delays,
)
from robot_lab.sim import RobotLabPhysicsCfg

DT = 0.005
DECIMATION = 4
FILTERS = ("none", "thighs", "reference")


def diagnostic_pairs(policy):
    """Additional exclusions only. Both solvers already exclude adjacent joint links."""
    if policy == "none":
        return set()
    if policy == "thighs":
        return set(LW_FILTERED_BODY_PAIRS)
    if policy == "reference":
        return {p for p in combinations(LW_BODY_NAMES, 2) if set(p).intersection(LW_BODY_NAMES[1:7])}
    raise ValueError(f"Unknown collision filter {policy}")


def configure_candidate(scene_cfg, usd_path, policy):
    """Only the diagnostic scene receives this reference and these in-memory relationships."""
    from pxr import Usd

    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd_file
    from isaaclab.sim.utils import clone

    pairs = diagnostic_pairs(policy)
    path = str(Path(usd_path).resolve(strict=True))
    stage = Usd.Stage.Open(path)
    root = stage.GetDefaultPrim()
    bodies = lw_body_prims(root)
    scene_cfg.contacts.filter_prim_paths_expr = [
        f"{{ENV_REGEX_NS}}/Robot/{bodies[name].GetPath().MakeRelativePath(root.GetPath())}"
        for name in LW_BODY_NAMES
    ]

    @clone
    def spawn(prim_path, cfg, translation=None, orientation=None, **kwargs):
        robot = spawn_from_usd_file(prim_path, cfg.usd_path, cfg, translation, orientation, **kwargs)
        apply_lw_collision_filters(robot, sorted(pairs))
        return robot

    scene_cfg.robot.spawn.usd_path = path
    scene_cfg.robot.spawn.func = spawn


@configclass
class LWSceneCfg(InteractiveSceneCfg):
    ground = AssetBaseCfg(prim_path="/World/Ground", spawn=sim_utils.GroundPlaneCfg(), collision_group=-1)
    robot = make_lw_cfg().replace(prim_path="{ENV_REGEX_NS}/Robot")
    contacts = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=4,
        track_air_time=True,
        track_friction_forces=True,
        force_threshold=1.0,
    )
    light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2000.0))


def parser_for_asset(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--physics", choices=("ovphysx", "newton_mjwarp"), default="ovphysx")
    parser.add_argument("--mode", choices=("leg", "wheel"), default="leg")
    return parser


def configure_viewer(cfg, viz):
    from isaaclab.visualizers.visualizer_cfg import VisualizerCfg, WindowCfg

    viewer = VisualizerCfg(
        window=WindowCfg(size=(1152, 648), fps=30.0),
        headless=False,
        eye=(1.25, -1.55, 0.93),
        lookat=(0.02, 0.0, 0.47),
        focal_length=23.0,
        enable_markers=False,
        enable_live_plots=False,
    )
    if viz == "newton_rtx":
        from isaaclab_ov.renderers import OVRTXRendererCfg
        from isaaclab_visualizers.newton.newton_visualizer_cfg import NewtonGLBackendCfg

        viewer.backend = NewtonGLBackendCfg(
            rtx_renderer_cfg=OVRTXRendererCfg(
                async_rendering=False, log_file_path=str(Path.cwd() / f"ovrtx-{os.getpid()}.log")
            )
        )
    cfg.visualizer_cfgs = [viewer]


class LWFixture:
    """A fresh scene with explicit state, command and delay-buffer resets."""

    def __init__(self, sim, scene, mode):
        self.sim = sim
        self.scene = scene
        self.mode = mode
        self.robot = scene["robot"]
        self.data = self.robot.data
        self.commands = self.robot.actuators.target_command
        self.sensor = scene["contacts"]
        # OvPhysX and Newton expose different names for the sensor's native ordering.
        names = self.sensor.sensor_names if hasattr(self.sensor, "sensor_names") else self.sensor.body_names
        self.sensor_names = tuple(names)
        assert sorted(names) == sorted(LW_BODY_NAMES), names
        assert tuple(self.robot.joint_names) == LW_JOINT_NAMES
        assert tuple(self.robot.body_names) == LW_BODY_NAMES
        self.reset()

    def reset(self, ids=None, *, initial=None):
        selection = slice(None) if ids is None else ids
        if initial is None:
            pose = self.data.default_root_pose.torch[selection].clone()
            root_velocity = self.data.default_root_vel.torch[selection]
            position = self.data.default_joint_pos.torch[selection]
            velocity = self.data.default_joint_vel.torch[selection]
        else:
            state = initial.to(self.sim.device).split((7, 6, 10, 10), dim=1)
            pose, root_velocity, position, velocity = (part.contiguous().clone() for part in state)
        pose[:, :3] += self.scene.env_origins[selection]
        self.scene.reset(env_ids=ids)
        reset_lw_actuator_delays(self.robot, ids, strategy="off" if initial is not None else "random")
        if not self.robot.is_fixed_base:
            self.robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
            self.robot.write_root_velocity_to_sim_index(root_velocity=root_velocity, env_ids=ids)
        self.robot.write_joint_position_to_sim_index(position=position, env_ids=ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=velocity, env_ids=ids)
        self.commands.set_position_index(value=position, env_ids=ids)
        self.commands.set_velocity_index(value=velocity if initial is None else torch.zeros_like(velocity), env_ids=ids)
        self.commands.set_effort_index(value=torch.zeros_like(position), env_ids=ids)
        self.sim.forward()

    def initial_state(self):
        """Environment-relative root pose, world COM twist, joint positions and velocities."""
        pose = self.data.root_link_pose_w.torch.clone()
        pose[:, :3] -= self.scene.env_origins
        return torch.cat((pose, self.data.root_com_vel_w.torch, self.data.joint_pos.torch,
                          self.data.joint_vel.torch), dim=1)

    def normal_forces(self):
        """Return copies with both axes in policy order, independent of backend ordering."""
        data = self.sensor.data
        rows = [self.sensor_names.index(name) for name in LW_BODY_NAMES]
        # OvPhysX preserves explicit filter expression order. Newton publishes its own order.
        partners = getattr(self.sensor, "filter_object_names", LW_BODY_NAMES)
        assert sorted(partners) == sorted(LW_BODY_NAMES), partners
        cols = [partners.index(name) for name in LW_BODY_NAMES]
        return data.net_normal_forces_w.torch[:, rows], data.normal_force_matrix_w.torch[:, rows][:, :, cols]

    def step(self):
        self.scene.write_data_to_sim()
        self.sim.step(render=False)
        self.scene.update(DT)

    def support_indices(self):
        part = "foot" if self.mode == "leg" else "wheel"
        return [self.sensor_names.index(f"{side}_{part}_link") for side in ("right", "left")]

    def drive(self, direction):
        pos = self.data.default_joint_pos.torch.clone()
        vel = self.data.default_joint_vel.torch.clone()
        if self.mode == "leg":
            pos[:, 2] += direction * 0.015
            pos[:, 3] -= direction * 0.015
        else:
            vel[:, 8] = direction * 3.0
            vel[:, 9] = -direction * 3.0
        self.commands.set_position_index(value=pos)
        self.commands.set_velocity_index(value=vel)


@contextmanager
def lw_scene(physics, mode, num_envs, *, viz="none", fixed=False, usd_path=None, policy="none"):
    """Run one backend per process. Fixed-base checks are suspended in zero gravity."""
    torch.manual_seed(42)
    cfg = sim_utils.SimulationCfg(
        dt=DT, render_interval=DECIMATION, device="cuda:0", physics=getattr(RobotLabPhysicsCfg(), physics)
    )
    scene_cfg = LWSceneCfg(num_envs=num_envs, env_spacing=4.0)
    scene_cfg.robot = make_lw_cfg(mode).replace(prim_path="{ENV_REGEX_NS}/Robot")
    if usd_path is not None:
        configure_candidate(scene_cfg, usd_path, policy)
    elif policy != "none":
        raise ValueError("Diagnostic filters require an explicit USD")
    if fixed:
        scene_cfg.robot.spawn.fix_root_link = True
        scene_cfg.robot.init_state.pos = (0.0, 0.0, 2.0)
        cfg.gravity = (0.0, 0.0, 0.0)
    if viz != "none":
        configure_viewer(cfg, viz)
    # The launcher needs both configs to attach the standalone viewer's RTX camera.
    with (
        launch_simulation((cfg, scene_cfg), {"visualizer": [viz], "device": cfg.device}),
        sim_utils.build_simulation_context(sim_cfg=cfg) as sim,
    ):
        with closing(InteractiveScene(scene_cfg)) as scene:
            sim.reset()
            assert sim.get_physics_dt() == DT
            if physics == "newton_mjwarp":
                assert type(sim.backend_manager.backend.solver_ops).__name__ == "MJWarpSolver"
            else:
                assert type(sim.backend_manager).__name__ == "OvPhysxManager"
            assert len(sim.visualizers) == int(viz != "none")
            yield LWFixture(sim, scene, mode)


def record_frame(sim, args, step):
    import numpy as np

    sim.render()
    (viewer,) = sim.visualizers
    assert viewer.is_running() and viewer._viewer.renderer.window.visible
    assert bool(viewer.rtx_rendering) == (args.viz == "newton_rtx")
    frame = np.asarray(viewer.render_rgb_array())[:, :, :3]
    assert frame.std() > 2 and np.isfinite(frame).all()
    if args.capture_dir:
        from PIL import Image

        path = args.capture_dir / f"{args.physics}-{args.mode}-{args.viz}-{step}.png"
        with path.open("xb") as stream:
            Image.fromarray(frame).save(stream, format="PNG")
    return round(float(frame.std()), 3)


def close_viewer(sim):
    (viewer,) = sim.visualizers
    window = viewer._viewer.renderer.window
    viewer.request_close()
    deadline = time.monotonic() + 4.0
    while viewer.is_running() and time.monotonic() < deadline:
        time.sleep(1 / 30)
        sim.render()
    assert window.context is None and not viewer.is_running()


def exercise(fixture, args):
    sim, data = fixture.sim, fixture.data
    start = sim.get_physics_step_count()
    support = fixture.support_indices()
    peaks = torch.zeros((args.num_envs, 2), device=sim.device)
    valid = torch.ones((), device=sim.device, dtype=torch.bool)
    min_height = torch.full((), torch.inf, device=sim.device)
    peak_speed = torch.zeros(10, device=sim.device)
    peak_effort = torch.zeros_like(peak_speed)
    frames = {}
    for step in range(args.steps):
        # Bounded open-loop windows: a velocity target alone does not balance LW.
        if step % 25 == 0:
            if step:
                fixture.reset()
            fixture.drive(1 if (step // 25) % 2 == 0 else -1)
        for _ in range(DECIMATION):
            fixture.step()
            forces = fixture.sensor.data.net_forces_w.torch
            effort = fixture.robot.actuators.applied_effort.torch
            state = torch.cat(
                (data.root_link_pose_w.torch, data.root_link_vel_w.torch, data.joint_pos.torch, data.joint_vel.torch,
                 effort, forces.flatten(1)), dim=1
            )
            valid.logical_and_(torch.isfinite(state).all())
            min_height = torch.minimum(min_height, state[:, 2].amin())
            peak_speed = torch.maximum(peak_speed, data.joint_vel.torch.abs().amax(0))
            peak_effort = torch.maximum(peak_effort, effort.abs().amax(0))
            peaks = torch.maximum(peaks, forces[:, support, 2])
        if args.viz != "none":
            if step in (min(8, args.steps - 1), args.steps - 1):
                frames[step] = record_frame(sim, args, step)
            else:
                sim.render()
        if step % 100 == 0 or step + 1 == args.steps:
            assert sim.is_running() and valid.item() and min_height.item() > 0.0, step
    steps = sim.get_physics_step_count() - start
    assert steps == args.steps * DECIMATION
    if args.steps >= 12:
        assert peaks.amin().item() > 1.0, peaks
    if frames:
        close_viewer(sim)
    return dict(
        physics=args.physics, mode=args.mode, num_envs=args.num_envs, viz=args.viz,
        control_steps=args.steps, physics_steps=steps, resets=1 + (args.steps - 1) // 25,
        min_height=min_height.item(), min_peak_support_z=peaks.amin().item(),
        max_abs_velocity=peak_speed.tolist(), max_abs_effort=peak_effort.tolist(), frame_std=frames,
    )


def main():
    parser = parser_for_asset(__doc__)
    parser.add_argument("--num_envs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=1000, help="Number of 20 ms control steps.")
    parser.add_argument("--viz", choices=("none", "newton", "newton_rtx"), default="none")
    parser.add_argument("--capture_dir", type=Path, help="Existing directory for two RGB snapshots.")
    args = parser.parse_args()
    if min(args.num_envs, args.steps) < 1:
        parser.error("Both --steps and --num_envs must be positive.")
    if args.capture_dir and (args.viz == "none" or not args.capture_dir.is_dir()):
        parser.error("--capture_dir needs an existing directory and a visible viewer.")
    with torch.inference_mode(), lw_scene(args.physics, args.mode, args.num_envs, viz=args.viz) as fixture:
        result = exercise(fixture, args)
    print("PASS", json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
