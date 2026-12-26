# SPDX-License-Identifier: Apache-2.0

"""Bounded GPU integration test. Run once per backend in a fresh Python process."""

import argparse
import json
import os
import sys
import time
from collections.abc import Mapping
from pathlib import Path


def go2_config():
    """Apply Robot Lab presets after Go2 has configured its own upstream presets."""
    from isaaclab_tasks.core.velocity.config.go2.flat_env_cfg import UnitreeGo2FlatEnvCfg

    from robot_lab.sim import RobotLabPhysicsCfg

    cfg = UnitreeGo2FlatEnvCfg()
    cfg.sim.physics = RobotLabPhysicsCfg()
    cfg.seed = 42
    return cfg


def check_finite(data, batch_size):
    import torch

    if isinstance(data, Mapping):
        assert data, "Empty observation group"
        for item in data.values():
            check_finite(item, batch_size)
    else:
        tensor = getattr(data, "torch", data)
        assert tensor.is_cuda and tensor.shape[0] == batch_size, tensor.shape
        assert torch.isfinite(tensor).all(), "Non-finite GPU values"


def run(args):
    import warp as wp

    wp.config.enable_backward = False

    import gymnasium as gym
    import numpy as np
    import torch

    from isaaclab.app import launch_simulation
    from isaaclab.visualizers.visualizer_cfg import VisualizerCfg, WindowCfg
    from isaaclab_rl.entrypoints.common import close_env
    from isaaclab_rl.entrypoints.simple_agents import create_random_action_policy, create_zero_action_policy
    from isaaclab_tasks.utils import resolve_task_config

    # This fixture is local to this process and never aliases a project task.
    task = "Test-RobotLab-Go2-Physics-v0"
    gym.register(
        id=task,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        kwargs={"env_cfg_entry_point": go2_config},
        disable_env_checker=True,
    )
    overrides = [] if args.physics is None else [f"physics={args.physics}"]
    cfg, _ = resolve_task_config(task, None, overrides=overrides)
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = "cuda:0"
    if args.viz != "none":
        cfg.commands.base_velocity.debug_vis = False
        cfg.sim.visualizer_cfgs = [
            VisualizerCfg(
                window=WindowCfg(size=(1152, 648), fps=30.0),
                headless=False,
                eye=(0.95, -1.18, 0.76),
                lookat=(0.0, 0.0, 0.28),
                focal_length=18.0,
                enable_markers=False,
                enable_live_plots=False,
            )
        ]
        if args.viz == "newton_rtx":
            from isaaclab_ov.renderers import OVRTXRendererCfg
            from isaaclab_visualizers.newton.newton_visualizer_cfg import NewtonGLBackendCfg

            # Keep the test independent of remote HDR and terrain textures.
            cfg.scene.sky_light.spawn.texture_file = None
            cfg.scene.terrain.visual_material = None
            cfg.sim.visualizer_cfgs[0].backend = NewtonGLBackendCfg(
                rtx_renderer_cfg=OVRTXRendererCfg(
                    async_rendering=False,
                    log_file_path=str(Path.cwd() / f"ovrtx-{os.getpid()}.log"),
                )
            )

    result = vars(args).copy()
    with launch_simulation(cfg, {"visualizer": [args.viz], "device": cfg.sim.device}):
        env = gym.make(task, cfg=cfg)
        try:
            sim = env.unwrapped.sim
            assert env.unwrapped.step_dt == 0.02 and sim.get_physics_dt() == 0.005
            manager = sim.backend_manager
            result["manager"] = type(manager).__name__
            if args.physics == "newton_mjwarp":
                assert result["manager"] == "NewtonManager"
                result["solver"] = type(manager.backend.solver_ops).__name__
                assert result["solver"] == "MJWarpSolver"
            else:
                assert result["manager"] == "OvPhysxManager"
            # Kit's cached has_gui flag can stay false for a visible Newton Viewer.
            assert len(sim.visualizers) == int(args.viz != "none")
            policies = {"zero": create_zero_action_policy, "random": create_random_action_policy}
            with torch.inference_mode():
                for name, make_policy in policies.items():
                    obs, _ = env.reset()
                    check_finite(obs, args.num_envs)
                    policy = make_policy(env)
                    start = sim.get_physics_step_count()
                    for _ in range(args.steps):
                        assert sim.is_running(), "Simulation exited before the step budget"
                        action = policy()
                        check_finite(action, args.num_envs)
                        obs, reward, _, _, _ = env.step(action)
                        check_finite(obs, args.num_envs)
                        check_finite(reward, args.num_envs)
                    result[f"{name}_physics_steps"] = sim.get_physics_step_count() - start
                    assert result[f"{name}_physics_steps"] == args.steps * cfg.decimation
                    if args.viz != "none":
                        sim.render()
                        (viewer,) = sim.visualizers
                        assert viewer.is_running() and not viewer.cfg.headless
                        window = viewer._viewer.renderer.window
                        assert window.visible
                        assert bool(viewer.rtx_rendering) == (args.viz == "newton_rtx")
                        frame = np.asarray(viewer.render_rgb_array())
                        assert frame.ndim == 3 and frame[:, :, :3].std() > 2
                        result[f"{name}_rgb_std"] = round(float(frame[:, :, :3].std()), 3)
                if args.viz != "none":
                    viewer.request_close()
                    # A rate-limited viewer processes close requests at the end of its next frame.
                    deadline = time.monotonic() + 2.0
                    while viewer.is_running() and time.monotonic() < deadline:
                        time.sleep(1.0 / 30)
                        sim.render()
                    assert window.context is None and not viewer.is_running() and not sim.is_running()
                    result["viewer_closed"] = True
            assert "isaacsim" not in sys.modules and "omni.kit.app" not in sys.modules
        finally:
            close_env(env)
    print("PASS", json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physics", choices=("ovphysx", "newton_mjwarp"), help="Omit to test the project default.")
    parser.add_argument("--viz", choices=("none", "newton", "newton_rtx"), default="none")
    parser.add_argument("--num_envs", type=int, default=16)
    parser.add_argument("--steps", type=int, default=1000, help="Control steps per action policy.")
    args = parser.parse_args()
    if args.steps < 1 or args.num_envs < 1:
        parser.error("--steps and --num_envs must be positive")
    run(args)
