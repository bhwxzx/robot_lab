# SPDX-License-Identifier: BSD-3-Clause
"""Exercise LW scene contacts and ground rays in a single Newton process without a learning loop."""

import argparse
import hashlib
import json

import gymnasium as gym
import newton
import torch
import warp as wp
from isaaclab.app import launch_simulation
from isaaclab_rl.entrypoints.common import close_env
from isaaclab_tasks.utils import resolve_task_config

import robot_lab.tasks  # noqa: F401


@wp.kernel(enable_backward=False)
def _sample_collision(
    triangles: wp.array(dtype=wp.int32),
    candidates: wp.array(dtype=wp.int32),
    slots: wp.array(dtype=wp.int32),
    slot_capacity: int,
    dropped: wp.array(dtype=wp.int32),
    failed: wp.array(dtype=wp.int32),
    contacts: wp.array(dtype=wp.int32),
    stats: wp.array(dtype=wp.int32),
):
    # One thread, ordered after collision detection on each physics step, including graph replays.
    stats[0] += 1
    stats[1] = wp.max(stats[1], triangles[0])
    stats[2] = wp.max(stats[2], candidates[0])
    stats[3] = wp.max(stats[3], slots[slot_capacity])
    stats[4] += dropped[0]
    stats[5] += failed[0]
    stats[6] = wp.max(stats[6], contacts[0])


def monitor(manager):
    backend = manager.backend
    assert type(backend.solver_ops).__name__ == "MJWarpSolver"
    assert not backend.solver.mjw_model.opt.run_collision_detection
    assert backend.cfg.collision_decimation == 0
    narrow = backend.collision_pipeline.narrow_phase
    reducer = narrow.global_contact_reducer
    limits = {"contacts": backend.contacts.rigid_contact_max}
    if narrow.triangle_pairs_count is None:
        return limits, None  # Infinite plane without any triangle meshes.
    assert reducer is not None
    limits.update(triangles=narrow.max_triangle_pairs, candidates=reducer.capacity, slots=reducer.hashtable.capacity)
    stats = wp.zeros(7, dtype=wp.int32, device=backend.device)
    inputs = [
        narrow.triangle_pairs_count, reducer.contact_count, reducer.hashtable.active_slots,
        reducer.hashtable.capacity, reducer.buffer_overflows, reducer.ht_insert_failures,
        backend.contacts.rigid_contact_count, stats,
    ]

    def sample():
        wp.launch(_sample_collision, dim=1, inputs=inputs, device=backend.device)

    manager.register_pre_actuator_callback(sample)
    return limits, stats


def check_rays(env, model, ground):
    """Compare live scanner data with independently queried global shape IDs and heights."""
    counts = {}
    for name in ("height_scanner_base", "height_scanner"):
        if name not in env.scene.sensors:
            continue
        sensor = env.scene.sensors[name]
        assert sensor.cfg.global_world_only
        heights = sensor.data.ray_hits_w.torch[..., 2]
        origins = sensor.ray_starts_w.torch.reshape(-1, 3).contiguous()
        directions = sensor.ray_directions_w.torch.reshape(-1, 3).contiguous()
        n = len(origins)
        ids = wp.empty(n, dtype=wp.int32, device=env.device)
        dist = wp.empty(n, dtype=wp.float32, device=env.device)
        newton.intersect_ray(
            model, ray_origins=wp.from_torch(origins, dtype=wp.vec3),
            ray_directions=wp.from_torch(directions, dtype=wp.vec3),
            ray_worlds=wp.full(n, -1, dtype=wp.int32, device=env.device),
            enable_global_world=False, out_dist=dist, out_shape_id=ids,
        )
        assert (wp.to_torch(ids) == ground).all(), name
        expected = origins[:, 2] + directions[:, 2] * wp.to_torch(dist)
        assert torch.isfinite(heights).all()
        torch.testing.assert_close(heights.flatten(), expected, atol=1e-4, rtol=0)
        counts[name] = n
    assert "height_scanner_base" in counts
    return counts


def gpu_used_mib():
    free, total = torch.cuda.mem_get_info()
    return round((total - free) / 2**20, 1)


@torch.inference_mode()
def exercise(env, args):
    raw = env.unwrapped
    manager = raw.sim.backend_manager
    backend = manager.backend
    model = backend.model
    ground, = [i for i, world in enumerate(model.shape_world.numpy()) if world == -1]
    assert model.shape_label[ground].startswith("/World/ground/")
    limits, stats = monitor(manager)
    if raw.cfg.scene.terrain.terrain_type == "generator":
        assert stats is not None
    cap = raw.cfg.sim.physics.collision_cfg.max_triangle_pairs
    if stats is not None and cap is not None:
        assert cap == limits["triangles"]
    print("CAPACITY", json.dumps(limits), flush=True)
    env.reset()
    robot = raw.scene["robot"]
    state = hashlib.sha256()
    for x in (raw.scene.env_origins, robot.data.root_pos_w.torch, robot.data.root_quat_w.torch,
              robot.data.joint_pos.torch, robot.data.joint_vel.torch):
        state.update(x.cpu().contiguous().numpy().tobytes())
    if stats is not None:
        stats.zero_()
    rng = torch.Generator(device=raw.device).manual_seed(args.seed)
    action = torch.zeros((raw.num_envs, 10), device=raw.device)
    illegal = torch.zeros(raw.num_envs, dtype=torch.int32, device=raw.device)
    immediate = torch.zeros_like(illegal)
    streak = torch.zeros_like(illegal)
    longest = torch.zeros_like(illegal)
    rays = {}
    peak_mib = gpu_used_mib()
    support_steps = 0
    start = raw.sim.get_physics_step_count()
    for step in range(args.steps):
        if step >= args.zero_steps:
            action.normal_(generator=rng)
        at_start = raw.episode_length_buf == 0
        obs, reward, terminated, _, _ = env.step(action)
        assert torch.isfinite(reward).all() and all(torch.isfinite(x).all() for x in obs.values())
        flag = raw.termination_manager.get_term("illegal_contact")
        assert (terminated | ~flag).all()
        illegal += flag
        immediate += flag & at_start
        streak = (streak + 1) * flag
        longest = torch.maximum(streak, longest)
        if step in {0, args.steps // 2, args.steps - 1}:
            for name, count in check_rays(raw, model, ground).items():
                rays[name] = rays.get(name, 0) + count
        if step % 8 == 0 or step == args.steps - 1:
            peak_mib = max(peak_mib, gpu_used_mib())
        contacts = backend.contacts
        n = int(wp.to_torch(contacts.rigid_contact_count)[0])
        assert 0 <= n <= limits["contacts"]
        a = wp.to_torch(contacts.rigid_contact_shape0)[:n]
        b = wp.to_torch(contacts.rigid_contact_shape1)[:n]
        forces = wp.to_torch(backend.contact_observables.contact_f)[:n, :3]
        support_steps += int((((a == ground) | (b == ground)) & (forces.norm(dim=1) > 1.0)).any())
    steps = raw.sim.get_physics_step_count() - start
    assert steps == raw.cfg.decimation * args.steps
    assert support_steps > 0
    peaks = {}
    if stats is not None:
        keys = ("samples", "triangles", "candidates", "slots", "dropped", "failed", "contacts")
        peaks = dict(zip(keys, stats.numpy().tolist(), strict=True))
        print("PEAKS", json.dumps(peaks), flush=True)
        assert peaks["samples"] == steps
        assert peaks["dropped"] == peaks["failed"] == 0
        assert all(0 < peaks[name] <= limit for name, limit in limits.items())
    report = dict(
        initial_state=state.hexdigest(), requested=cap, capacity=limits, peaks=peaks, physics_steps=steps,
        gpu_used_mib=peak_mib, ground_contact_steps=support_steps, rays=rays, illegal=int(illegal.sum()),
        first_step_illegal=int(immediate.sum()), max_consecutive=int(longest.max()),
    )
    print("SCENE", json.dumps(report), flush=True)
    assert not immediate.any(), "Illegal contact on the first step after reset"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("leg", "wheel"), required=True)
    parser.add_argument("--terrain", choices=("Rough", "Flat"), default="Rough")
    parser.add_argument("--agent", choices=("Roa", "normal-ppo", "Dwaq"), default="Roa")
    parser.add_argument("--play", action="store_true")
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--zero-steps", type=int, default=24)
    parser.add_argument("--triangle-pairs", help="Use 'auto' or a positive integer to override the project value.")
    args = parser.parse_args()
    if not (args.num_envs > 0 and 0 <= args.zero_steps <= args.steps and args.steps >= 3):
        parser.error("Invalid environment or step counts")
    if args.mode == "wheel" and args.agent == "normal-ppo":
        parser.error("Normal PPO is only registered for LW Leg")
    task = f"RobotLab-Isaac-Velocity-{args.terrain}-LW-{args.mode}-{args.agent}{'-Play' if args.play else ''}-v0"
    overrides = ["physics=newton_mjwarp"]
    if args.triangle_pairs is not None:
        value = "null" if args.triangle_pairs == "auto" else str(int(args.triangle_pairs))
        if value != "null" and int(value) <= 0:
            parser.error("Triangle pair limit must be positive")
        overrides.append(f"env.sim.physics.collision_cfg.max_triangle_pairs={value}")
    cfg, _ = resolve_task_config(task, None, overrides=overrides, play_mode=args.play)
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.sim.device = "cuda:0"
    wp.config.enable_backward = False
    print("CASE", json.dumps(vars(args)), flush=True)
    with launch_simulation(cfg, {"device": cfg.sim.device, "visualizer": ["none"]}):
        env = gym.make(task, cfg=cfg)
        try:
            report = exercise(env, args)
        finally:
            close_env(env)
    print("PASS", json.dumps(dict(task=task, arguments=vars(args), **report), sort_keys=True))


if __name__ == "__main__":
    main()
