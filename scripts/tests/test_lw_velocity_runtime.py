"""Launch one short LW Velocity environment per process, without a runner or policy."""

import argparse
import json

import torch
import warp as wp

import gymnasium as gym
import robot_lab.tasks  # noqa: F401
from isaaclab.actuators.newton import read_group_parameter
from isaaclab.app import launch_simulation
from isaaclab_rl.entrypoints.common import close_env
from isaaclab_tasks.utils import resolve_task_config
from robot_lab.assets.LW import LW_BODY_NAMES, LW_JOINT_NAMES, LW_USD_PATH, lw_body_path

DELAY = "randomize_actuator_delays"
DT = 0.005
GROUPS = ("legs", "foots", "wheels")


def parameters(robot, component, name):
    return torch.cat([read_group_parameter(robot.actuators, g, component, name) for g in GROUPS], dim=1)


def response(env, mode):
    """Identify the live delay from pre-clipping PD effort in a moving, free-base robot."""
    robot = env.scene["robot"]
    event = env.event_manager.get_term_cfg(DELAY)
    event.params["strategy"] = "fixed"
    maximum = {"legs": 3 if mode == "leg" else 6, "foots": 3, "wheels": 3}
    for row, lag in enumerate((0, 1, 3, maximum["legs"])):
        event.params["fixed_steps"] = {k: min(lag, cap) for k, cap in maximum.items()}
        env.reset(env_ids=torch.tensor([row], device=env.device, dtype=torch.int32))
    lags = parameters(robot, "delay", "delay_steps")
    assert lags[:, 0].tolist() == [0, 1, 3, maximum["legs"]]
    assert lags[:, 6].tolist() == lags[:, 8].tolist() == [0, 1, 3, 3]
    q0 = robot.data.default_joint_pos.torch.clone()
    v0 = torch.zeros_like(q0)
    dq, dv = torch.zeros_like(q0), torch.zeros_like(v0)
    dq[:, :8] = 0.05
    dv[:, 8:] = 3.0
    commands = robot.actuators.target_command
    start = env.sim.get_physics_step_count()
    errors = []

    def step(pulse, expected):
        kp, kd = (parameters(robot, "drive", key) for key in ("kp", "kd"))
        reference = (q0 - robot.data.joint_pos.torch) * kp - robot.data.joint_vel.torch * kd
        reference += expected * (kp * dq + kd * dv)
        commands.set_position_index(value=q0 + pulse * dq)
        commands.set_velocity_index(value=v0 + pulse * dv)
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.scene.update(DT)
        actual = robot.actuators.computed_effort.torch
        errors.append((actual - reference).abs().amax().item())
        torch.testing.assert_close(actual, reference, atol=2e-4, rtol=2e-5)

    for _ in range(8):
        step(0, 0)
    for t in range(8):
        step(1, t >= lags)
    # Empty histories pass through the first sample. The other rows must retain the pulse.
    env.reset(env_ids=torch.tensor([0, 2], device=env.device, dtype=torch.int32))
    remaining = lags.clone()
    remaining[::2] = 0
    for t in range(8):
        step(0, t < remaining)
    event.params["strategy"] = "off"
    env.reset()
    assert not parameters(robot, "delay", "delay_steps").any()
    step(0, 0)
    step(1, 1)
    assert env.sim.get_physics_step_count() - start == len(errors)
    return {"delays": lags[:, [0, 6, 8]].tolist(), "steps": len(errors), "max_torque_error": max(errors)}


def read_delays(robot, strategy, fixed_steps, asset_cfg):
    assert asset_cfg.name == "robot"
    values = parameters(robot, "delay", "delay_steps")
    assert values.shape == (4, 10)
    for key, group in zip(GROUPS, values.split((6, 2, 2), dim=1)):
        cfg = robot.cfg.actuators[key]
        assert (group == group[:, :1]).all()
        if strategy == "random":
            assert ((group >= cfg.min_delay) & (group <= cfg.max_delay)).all()
        else:
            assert (group == (0 if strategy == "off" else fixed_steps[key])).all()
    return values[:, [0, 6, 8]]


def check_obs(obs, shapes, leg):
    assert {name: list(x.shape) for name, x in obs.items()} == shapes
    assert all(torch.isfinite(x).all() for x in obs.values())
    pos = obs["policy"][:, 90:190].reshape(4, 10, 10) if leg else obs["policy"].unflatten(1, (5, 39))[:, :, 9:19]
    assert not pos[:, :, 8:].any()


def check_env(wrapped, args):
    env = wrapped.unwrapped
    robot = env.scene["robot"]
    manager = env.sim.backend_manager
    assert env.sim.get_physics_dt() == DT and env.step_dt == DT * 4
    if args.physics == "ovphysx":
        assert type(manager).__name__ == "OvPhysxManager"
    else:
        assert type(manager.backend.solver_ops).__name__ == "MJWarpSolver"
    assert tuple(robot.joint_names) == LW_JOINT_NAMES
    assert env.action_manager.action_term_dim == [8, 2]
    assert env.action_manager.active_terms == ["joint_pos", "joint_vel"]
    assert env.event_manager.active_terms["reset"].count(DELAY) == 1
    leg = args.mode == "leg"
    shapes = {"policy": [4, 410], "critic": [4, 410]} if leg else {
        "policy": [4, 195], "critic": [4, 57 if args.terrain == "Flat" else 244]
    }
    event = env.event_manager.get_term_cfg(DELAY)
    assert event.params["strategy"] == ("off" if args.play else "random")
    calls = []
    original = event.func
    ids = torch.arange(4, device=env.device, dtype=torch.int32)

    def trace(target, env_ids, **kwargs):
        calls.append(ids[env_ids].tolist())
        original(target, env_ids, **kwargs)

    event.func = trace
    obs, _ = wrapped.reset()
    check_obs(obs, shapes, leg)
    assert calls == [[0, 1, 2, 3]]
    vel = robot.data.joint_vel.torch - robot.data.default_joint_vel.torch
    low, high = env.cfg.events.randomize_reset_joints.params["velocity_range"]
    assert ((vel >= low) & (vel <= high)).all()
    if low < high:
        assert vel.abs().max() > 0.0
    initial = read_delays(robot, **event.params)
    if not args.play:
        assert initial.unique(dim=0).shape[0] > 1
    report = dict(observations=shapes, backend=type(manager).__name__, reset_speed_max=vel.abs().max().item(),
                  soft_speed_limits=robot.data.soft_joint_vel_limits.torch[0].tolist(), delays=initial.tolist())

    assert robot.cfg.spawn.usd_path == LW_USD_PATH
    base = env.scene["base_contact_forces"]
    assert base.cfg.prim_path.endswith("/Robot/Geometry/base_link")
    assert base.cfg.history_length == env.cfg.decimation and base.cfg.update_period == env.physics_dt
    assert base.data.normal_force_matrix_w_history.torch.shape == (4, 4, 1, len(LW_BODY_NAMES), 3)
    sensor = env.scene["contact_forces"]
    assert sensor.cfg.history_length == 3
    part = "foot" if leg else "wheel"
    names = [f"{side}_{part}_link" for side in ("right", "left")]
    select = [sensor.body_names.index(name) for name in names]
    if leg:
        feet = env.reward_manager.get_term_cfg("feet_slide").func.contacts
        assert feet.link_paths == [lw_body_path(name, env.scene.env_prim_paths[0] + "/Robot") for name in names]
        for term in ("feet_landing_vel", "bipedal_gait_reward"):
            if term in env.reward_manager.active_terms:
                params = env.reward_manager.get_term_cfg(term).params
                assert list(map(int, params["sensor_cfg"].body_ids)) == select
                assert [robot.body_names[i] for i in params["asset_cfg"].body_ids] == names
    else:
        penalty = env.reward_manager.get_term_cfg("joint_vel_limits")
        assert penalty.weight == -2.0 and penalty.params["soft_ratio"] == 1.0

    generator = torch.Generator(device=env.device).manual_seed(42)
    actions = torch.zeros(4, 10, device=env.device)
    previous = initial
    peak_load = peak_error = max_cost = 0.0
    start = env.sim.get_physics_step_count()
    for i in range(64):
        if i == 12:
            env.episode_length_buf[::2] = env.max_episode_length - 1
        if i >= 16:
            actions.uniform_(-0.06, 0.06, generator=generator)
        count = len(calls)
        obs, reward, terminated, truncated, _ = wrapped.step(actions)
        check_obs(obs, shapes, leg)
        assert torch.isfinite(reward).all()
        assert torch.isfinite(robot.actuators.applied_effort.torch).all()
        assert torch.isfinite(robot.data.joint_vel.torch).all()
        done = terminated | truncated
        if i == 12:
            assert truncated[::2].all()
        assert calls[count:] == ([ids[done].tolist()] if done.any() else [])
        current = read_delays(robot, **event.params)
        assert torch.equal(current[~done], previous[~done])
        if leg and (~done).any():
            normal = sensor.data.net_normal_forces_w.torch[~done][:, select, 2].clamp_min(0)
            load = feet.load[~done]
            assert torch.isfinite(feet.speed).all()
            peak_load = max(peak_load, load.max().item())
            peak_error = max(peak_error, (normal - load).abs().max().item())
            torch.testing.assert_close(load, normal, atol=1e-3, rtol=1e-4)
        elif not leg:
            expected = (robot.data.joint_vel.torch[:, 8:].abs() - 33.0).clamp(0, 1).sum(dim=1)
            torch.testing.assert_close(penalty.func(env, **penalty.params), expected)
            max_cost = max(max_cost, expected.max().item())
        previous = current
        if i == 32:
            count = len(calls)
            before = env.action_manager.action.clone()
            env.reset(env_ids=ids[::2].contiguous())
            assert calls[count:] == [[0, 2]]
            assert torch.equal(env.action_manager.action[1::2], before[1::2])
            assert not env.action_manager.action[::2].any()
            assert not base.data.normal_force_matrix_w_history.torch[::2].any()
            assert not base.data.net_normal_forces_w_history.torch[::2].any()
            current = read_delays(robot, **event.params)
            assert torch.equal(current[1::2], previous[1::2])
            previous = current
    assert env.sim.get_physics_step_count() - start == 256
    report.update(control_steps=64, physics_steps=256, reset_calls=calls.copy())
    if leg:
        assert peak_load > 0
        report.update(peak_load=peak_load, peak_load_error=peak_error)
    else:
        report.update(max_wheel_speed_cost=max_cost)
    event.func = original
    if args.terrain == "Flat" and not args.play:
        # Newton ordinarily runs all four physics steps in one call. Sample individual steps here only.
        manager.set_decimation(1)
        try:
            report["step_response"] = response(env, args.mode)
        finally:
            manager.set_decimation(env.cfg.decimation)
    return report


def check_startup(wrapped, args):
    """Probe actual material and COM properties, then isolate the Wheel speed reward before stepping."""
    env = wrapped.unwrapped
    robot = env.scene["robot"]
    data = robot.data
    wrapped.reset()
    cfg = env.event_manager.get_term_cfg("randomize_rigid_body_material")
    term = env.event_manager.get_term_cfg("randomize_com_positions")
    assert cfg.mode == term.mode == "startup"

    def materials():
        if args.physics == "ovphysx":
            from isaaclab_ov.tensor_types import SHAPE_FRICTION_AND_RESTITUTION

            props = wp.to_torch(robot.root_view.get_attribute(SHAPE_FRICTION_AND_RESTITUTION))
            return dict(zip(("static_friction", "dynamic_friction", "restitution"), props.unbind(-1)))
        from newton import ShapeFlags

        view = robot.root_view
        model = env.sim.backend_manager.backend.model
        flags = wp.to_torch(view.get_attribute("shape_flags", model))[:, 0]
        collisions = (flags & int(ShapeFlags.COLLIDE_SHAPES)) != 0
        assert (collisions.sum(dim=1) == robot.num_bodies).all()
        return {name: wp.to_torch(view.get_attribute(attr, model))[:, 0][collisions].view(robot.num_instances, -1)
                for name, attr in (("static_friction", "shape_material_mu"), ("restitution", "shape_material_restitution"))}

    values = {k: x.clone() for k, x in materials().items()}
    ranges = {k: [x.min().item(), x.max().item()] for k, x in values.items()}
    for name, x in values.items():
        low, high = cfg.params[name + "_range"]
        assert x.shape[0] == 4 and x.shape[1] > 0
        assert low <= ranges[name][0] < ranges[name][1] <= high, (name, ranges)
    if "dynamic_friction" in values:
        assert (values["dynamic_friction"] <= values["static_friction"]).all()
    base = robot.body_names.index("base_link")
    before = data.body_com_pose_b.torch.clone()
    delta = before[:, :, :3] - term.func.default_com[:, :, :3]
    for i, axis in enumerate("xyz"):
        low, high = term.params["com_range"][axis]
        assert low <= delta[:, base, i].min() < delta[:, base, i].max() <= high, delta
    assert not delta[:, [i for i in range(robot.num_bodies) if i != base]].any()
    initial = parameters(robot, "delay", "delay_steps")
    env.event_manager.get_term_cfg(DELAY).params["strategy"] = "off"
    env.reset(env_ids=slice(0, 4, 2))
    for key, current in materials().items():
        torch.testing.assert_close(values[key], current)
    torch.testing.assert_close(before, data.body_com_pose_b.torch)
    current = parameters(robot, "delay", "delay_steps")
    assert not current[::2].any() and torch.equal(current[1::2], initial[1::2])

    q = data.default_joint_pos.torch
    offset = q - data.default_joint_pos_nominal
    assert 0 < offset[:, :8].abs().max() <= 0.010001 and not offset[:, 8:].any()
    env.action_manager.process_action(torch.zeros_like(q))
    torch.testing.assert_close(env.action_manager.get_term("joint_pos").processed_actions, q[:, :8])

    # Exercise the resolved reward on known states. No simulation step or action follows this write.
    limits = data.joint_vel_limits.torch[0].tolist()
    velocity = torch.zeros_like(data.joint_vel.torch)
    velocity[:, 8:] = velocity.new_tensor([[33., -33.], [33.5, 30.], [-33.25, 33.5], [35., -35.]])
    robot.write_joint_velocity_to_sim_index(velocity=velocity, env_ids=slice(None))
    env.sim.forward()
    actual = data.joint_vel.torch.clone()
    penalty = env.reward_manager.get_term_cfg("joint_vel_limits")
    cost = penalty.func(env, **penalty.params)
    torch.testing.assert_close(cost, (actual[:, 8:].abs() - 33).clamp(0, 1).sum(dim=1))
    torch.testing.assert_close(data.joint_vel.torch, actual)
    l2 = env.reward_manager.get_term_cfg("joint_vel_wheel_l2")
    torch.testing.assert_close(l2.func(env, **l2.params), actual[:, 8:].square().sum(dim=1))
    return dict(material_ranges=ranges, base_com_delta=delta[:, base].tolist(), joint_limits=limits,
                soft_limits=data.soft_joint_vel_limits.torch[0].tolist(), wheel_state=actual[:, 8:].tolist(),
                speed_cost=cost.tolist(), l2_weight=l2.weight, reward=(cost * penalty.weight * env.step_dt).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("leg", "wheel"))
    parser.add_argument("--terrain", required=True, choices=("Flat", "Rough"))
    parser.add_argument("--play", action="store_true")
    parser.add_argument("--startup-only", action="store_true", help="Inspect Wheel Flat properties without stepping")
    parser.add_argument("--physics", choices=("ovphysx", "newton_mjwarp"), default="ovphysx")
    args = parser.parse_args()
    if args.startup_only and (args.mode != "wheel" or args.terrain != "Flat" or args.play):
        parser.error("--startup-only requires --mode wheel --terrain Flat without --play")
    kind = "leg-normal-ppo" if args.mode == "leg" else "wheel-Dwaq"
    task = f"RobotLab-Isaac-Velocity-{args.terrain}-LW-{kind}{'-Play' if args.play else ''}-v0"
    overrides = [] if args.physics == "ovphysx" else ["physics=newton_mjwarp"]
    wp.config.enable_backward = False
    cfg, _ = resolve_task_config(task, None, overrides=overrides)
    cfg.scene.num_envs, cfg.seed, cfg.sim.device = 4, 42, "cuda:0"
    with launch_simulation(cfg, {"visualizer": ["none"], "device": cfg.sim.device}):
        wrapped = gym.make(task, cfg=cfg)
        try:
            with torch.inference_mode():
                report = check_startup(wrapped, args) if args.startup_only else check_env(wrapped, args)
        finally:
            close_env(wrapped)
    print("PASS", json.dumps(dict(task=task, physics=args.physics, **report), sort_keys=True))


if __name__ == "__main__":
    main()
