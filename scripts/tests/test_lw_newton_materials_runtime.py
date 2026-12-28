# SPDX-License-Identifier: Apache-2.0
"""Check LW Newton material bindings with and without visual meshes. No policy or training."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import warp as wp

wp.config.enable_backward = False

import gymnasium as gym
import torch
from isaaclab.app import launch_simulation
from isaaclab_rl.entrypoints.common import close_env
from isaaclab_tasks.utils import resolve_task_config
from newton import ShapeFlags

import robot_lab.tasks  # noqa: F401
from robot_lab.sim.lw_materials import RandomizeLWMaterial
from robot_lab.tasks.manager_based.locomotion.velocity.mdp.roa_materials import _newton_materials
from scripts.reinforcement_learning.rsl_rl.evaluation.native import launch_options

TASKS = (
    "RobotLab-Isaac-Velocity-Flat-LW-leg-Amp-Roa-v0",
    "RobotLab-Isaac-Velocity-Rough-LW-wheel-Roa-v0",
    "RobotLab-Isaac-Velocity-Rough-LW-leg-teacher-v0",
    "RobotLab-Isaac-Velocity-Rough-LW-wheel-student-v0",
    "RobotLab-Isaac-BeyondMimic-Flat-LW-leg-v0",
    "RobotLab-Isaac-BeyondMimic-Flat-LW-wheel-v0",
)


def check_materials(raw, visual):
    manager = raw.sim.backend_manager
    assert type(manager.backend.solver_ops).__name__ == "MJWarpSolver"
    robot = raw.scene["robot"]
    view, model = robot.root_view, manager.backend.model

    def read(name):
        return wp.to_torch(view.get_attribute(name, model))[:, 0]

    flags = read("shape_flags").cpu()
    assert torch.equal(flags, flags[:1].expand_as(flags))
    mu, bounce = read("shape_material_mu"), read("shape_material_restitution")
    columns, links = [], []
    for name in robot.body_names:
        # Use backend names and the shape flags directly as an independent reference.
        indices = view.body_shapes[robot.backend_body_names.index(name)]
        physical, = [i for i in indices if int(flags[0, i]) & int(ShapeFlags.COLLIDE_SHAPES)]
        meshes = [i for i in indices if i != physical and int(flags[0, i]) & int(ShapeFlags.VISIBLE)]
        assert bool(meshes) == visual, (name, indices, flags[0].tolist())
        columns.append(physical)
        links.append(dict(link=name, collision=physical, meshes=meshes))
    assert len(set(columns)) == len(links) == 11
    expected = torch.stack((mu[:, columns], mu[:, columns], bounce[:, columns]), dim=-1)
    actual = _newton_materials(robot, manager, list(range(11)))
    torch.testing.assert_close(actual, expected.flatten(1), rtol=0, atol=0)
    assert (expected[0] != expected[1]).any()
    term = "physics_material" if hasattr(raw.cfg.commands, "motion") else "randomize_rigid_body_material"
    event = raw.event_manager.get_term_cfg(term)
    assert isinstance(event.func, RandomizeLWMaterial)
    selected = event.func._impl._shape_indices.tolist()
    assert sorted(selected) == sorted(columns)
    for channel, key in ((0, "static_friction_range"), (2, "restitution_range")):
        low, high = event.params[key]
        assert low <= expected[..., channel].min() < expected[..., channel].max() <= high
    return dict(links=links, columns=selected, flags=flags[0].tolist(), materials=expected.tolist())


@torch.no_grad()
def exercise(raw, visual):
    before = check_materials(raw, visual)
    if visual:
        viewer, = raw.sim.visualizers
        assert not viewer.cfg.backend.show_collision and raw.sim.cfg.physics.load_visual_shapes
    else:
        assert not raw.sim.visualizers
    initial, _ = raw.reset(seed=42)
    result = dict(before, initial={k: v.tolist() for k, v in initial.items()},
                  rng=hashlib.sha256(torch.cuda.get_rng_state().numpy().tobytes()).hexdigest(), rollout=[])
    # Identical open-loop inputs isolate the renderer from inference and exploration.
    action = torch.zeros((raw.num_envs, 10), device=raw.device)
    for _ in range(4):
        obs, reward, terminated, truncated, _ = raw.step(action)
        result["rollout"].append(dict(policy=obs["policy"].tolist(), reward=reward.tolist(),
                                      terminated=terminated.tolist(), truncated=truncated.tolist()))
    assert check_materials(raw, visual) == before
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--visual", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not __debug__ or subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True
    ).strip():
        raise RuntimeError("An idle GPU and enabled assertions are required")
    args.out.mkdir(exist_ok=False)
    cfg, _ = resolve_task_config(args.task, "rsl_rl_cfg_entry_point", overrides=["physics=newton_mjwarp"])
    cfg.scene.num_envs = 2
    cfg.seed, cfg.sim.device = 42, "cuda:0"
    if hasattr(cfg, "amp_rsi"):
        cfg.amp_rsi = None
    if hasattr(cfg.commands, "motion"):
        cfg.commands.motion.sampling_diagnostics_dir = None
    with launch_simulation(cfg, launch_options(cfg, video=args.visual)):
        env = gym.make(args.task, cfg=cfg)
        try:
            result = exercise(env.unwrapped, args.visual)
        finally:
            close_env(env)
    result.update(task=args.task, visual=args.visual, seed=42, training=False)
    with (args.out / "bindings.json").open("x") as stream:
        json.dump(result, stream, allow_nan=False)
    print("PASS", args.task, "visual" if args.visual else "headless", len(result["flags"]), "shape columns")


if __name__ == "__main__":
    main()
