# SPDX-License-Identifier: Apache-2.0

"""Check LW dynamics, matched USD samples or actual velocity task resets without a policy."""

import hashlib
import json
import time
from collections import Counter
from contextlib import nullcontext
from itertools import combinations
from unittest.mock import patch

import torch

from scripts.tools.check_lw_asset import DECIMATION, DT, FILTERS, diagnostic_pairs, lw_scene, parser_for_asset
from robot_lab.assets.LW import LW_BODY_NAMES, LW_JOINT_NAMES, LW_USD_PATH, lw_rated_joint_speeds

HORIZONS = (1, 5, 10)


def check_colliders(f, policy="thighs"):
    """Count real collision shapes after cloning. The flat ground has one extra shape."""
    manager = f.sim.backend_manager
    n = f.scene.num_envs
    if type(manager).__name__ == "OvPhysxManager":
        from ovphysx.types import SimObjectType

        for kind, expected in (("SHAPE", 11 * n + 1), ("ARTICULATION_LINK", 11 * n), ("ARTICULATION_JOINT", 10 * n)):
            with manager.backend.physx.query(getattr(SimObjectType, kind)).wait() as result:
                assert result.metadata.total_prim_count == expected, kind
    else:
        from newton import ShapeFlags

        model = manager.backend.model
        shape_bodies = model.shape_body.numpy()
        colliders = model.shape_flags.numpy() & int(ShapeFlags.COLLIDE_SHAPES) != 0
        assert sorted(shape_bodies[colliders].tolist()) == [-1, *range(11 * n)]
        (builder,) = [b for path, b in manager.get_clone_source_builders().items() if path.endswith("/Robot")]
        bodies = [builder.body_label[b].split("/")[-1] for b in builder.shape_body]
        actual = {frozenset((bodies[a], bodies[b])) for a, b in builder.shape_collision_filter_pairs}
        expected = {frozenset(pair) for pair in diagnostic_pairs(policy)}
        for side in ("left", "right"):
            hip, thigh, shank, foot, wheel = (f"{side}_{part}_link" for part in ("hip", "thigh", "shank", "foot", "wheel"))
            expected.update(frozenset(pair) for pair in (
                ("base_link", hip), (hip, thigh), (thigh, shank), (shank, foot), (shank, wheel)
            ))
        assert actual == expected, actual ^ expected
    return 11 * n


def reset_batch(mode, usd_path, samples, seed):
    """Draw on CPU before launching a solver. Each reference start has the full observation window."""
    from pxr import Usd, UsdPhysics
    from isaaclab.utils.math import quat_from_euler_xyz, quat_mul
    from isaaclab_tasks.utils import resolve_task_config
    from robot_lab.tasks.manager_based.beyondmimic.mdp.motion_data import LWMotion

    def resolve(name):
        cfg = resolve_task_config(f"RobotLab-Isaac-{name}-v0", None, overrides=[])[0]
        assert cfg.sim.dt == DT and cfg.decimation == DECIMATION
        return cfg

    flat = resolve("Velocity-Flat-LW-leg-normal-ppo" if mode == "leg" else "Velocity-Flat-LW-wheel-Dwaq")
    teacher = resolve(f"Velocity-Rough-LW-{mode}-teacher")
    student = resolve(f"Velocity-Rough-LW-{mode}-student")
    for event in ("randomize_reset_joints", "randomize_reset_base"):
        assert getattr(teacher.events, event).params == getattr(student.events, event).params
    mimic = resolve(f"BeyondMimic-Flat-LW-{mode}")
    robot = flat.scene.robot
    default = robot.init_state
    assert all(cfg.scene.robot.init_state == default for cfg in (teacher, student))
    nominal = torch.tensor([[*default.pos, *default.rot, *default.lin_vel, *default.ang_vel,
                             *(default.joint_pos[j] for j in LW_JOINT_NAMES), *([0.0] * 10)]])
    stage = Usd.Stage.Open(usd_path)
    joints = {p.GetName(): UsdPhysics.RevoluteJoint(p) for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)}
    limits = torch.tensor([[joints[j].GetLowerLimitAttr().Get(), joints[j].GetUpperLimitAttr().Get()]
                           for j in LW_JOINT_NAMES]).deg2rad()
    # Wheel joints are continuous. Shrink the bounded intervals about their midpoints.
    assert torch.isinf(limits[8:]).all()
    limits[:8] = torch.lerp(limits[:8].mean(1, keepdim=True), limits[:8], robot.soft_joint_pos_limit_factor)
    speeds = torch.tensor(lw_rated_joint_speeds(robot))
    generator = torch.Generator().manual_seed(seed)

    def noise(ranges, columns):
        if isinstance(ranges, dict):
            ranges = [ranges.get(k, (0.0, 0.0)) for k in ("x", "y", "z", "roll", "pitch", "yaw")]
        lo, hi = torch.tensor(ranges).unbind(-1)
        return lo + (hi - lo) * torch.rand(samples, columns, generator=generator)

    def perturb(state, pose_range, velocity_range, joint_range):
        pose, twist, q, _ = state.split((7, 6, 10, 10), dim=1)
        offset = noise(pose_range, 6)
        pose[:, :3] += offset[:, :3]
        pose[:, 3:] = quat_mul(quat_from_euler_xyz(*offset[:, 3:].unbind(1)), pose[:, 3:])
        twist += noise(velocity_range, 6)
        q.add_(noise(joint_range, 10)).clamp_(limits[:, 0], limits[:, 1])
        return state

    states = [nominal]
    for cfg in (flat, teacher):
        params = cfg.events.randomize_reset_joints.params
        state = nominal.repeat(samples, 1)
        state[:, -10:] = noise(params["velocity_range"], 10).clamp(-speeds, speeds)
        states.append(perturb(state, **cfg.events.randomize_reset_base.params, joint_range=params["position_range"]))
    command = mimic.commands.motion
    assert tuple(command.joint_names) == LW_JOINT_NAMES and command.body_names[0] == "base_link"
    motion = LWMotion(command.motion_file, command.body_names)
    frames = torch.randint(motion.time_step_total - max(HORIZONS), (samples,), generator=generator)
    state = torch.cat((motion.body_pos_w[frames, 0], motion.body_quat_w[frames, 0], motion.body_lin_vel_w[frames, 0],
                       motion.body_ang_vel_w[frames, 0], motion.joint_pos[frames], motion.joint_vel[frames]), dim=1)
    states.append(perturb(state, command.pose_range, command.velocity_range, command.joint_position_range))
    return torch.cat(states), (flat, teacher, mimic), motion, frames


def observe_resets(f, initial, policy):
    """Hold reset joint targets without random delay. Never reset on a would-be termination."""
    check_colliders(f, policy)
    f.reset(initial=initial)
    measured = f.initial_state().cpu()
    # q and -q are the same orientation.
    measured[(measured[:, 3:7] * initial[:, 3:7]).sum(1) < 0, 3:7] *= -1
    torch.testing.assert_close(measured, initial, atol=2e-5, rtol=1e-5)
    net, pairs, states, heights = [], [], [], []
    order = [f.sensor_names.index(name) for name in LW_BODY_NAMES]
    for step in range(max(HORIZONS) * DECIMATION):
        f.step()
        normal, matrix = f.normal_forces()
        net.append(normal)
        pairs.append(matrix)
        states.append(f.initial_state())
        heights.append(f.data.body_link_pos_w.torch[:, :, 2] - f.scene.env_origins[:, 2:3])
        if step == DECIMATION - 1:
            history = f.sensor.data.net_normal_forces_w_history.torch[:, :, order]
            torch.testing.assert_close(history, torch.stack(net[::-1], dim=1))
    net, pairs, states, heights = (torch.stack(series).cpu() for series in (net, pairs, states, heights))
    assert all(x.isfinite().all() for x in (net, pairs, states, heights))
    # Each self-contact must appear as equal and opposite forces on two links.
    torch.testing.assert_close(pairs, -pairs.transpose(2, 3), atol=0.05, rtol=1e-5)
    for a, b in diagnostic_pairs(policy):
        assert not pairs[:, :, LW_BODY_NAMES.index(a), LW_BODY_NAMES.index(b)].any(), (a, b)
    # The only external collider is a horizontal plane. Check the residual before using it.
    ground = net - pairs.sum(3)
    assert ground[..., :2].abs().max() < 0.1 and ground[..., 2].min() > -0.1, (
        ground[..., :2].abs().max(), ground[..., 2].min()
    )
    return measured, net, pairs, ground, states, heights


def control_peaks(force, history):
    """The manager reads the most recent history frames at the end of each control step."""
    assert 0 < history <= DECIMATION
    return force.norm(dim=-1).unflatten(0, (-1, DECIMATION))[:, -history:].amax(1)


def termination_report(cfg, net, pairs, ground, states, heights, reference=None):
    """Replay termination criteria without changing the trajectory or running the training environment."""
    terms = cfg.terminations
    reasons = {}
    if reference is None:
        sensor = cfg.scene.base_contact_forces
        term = terms.illegal_contact
        bodies = [0]
        excluded = [LW_BODY_NAMES.index(path.split("/")[-1]) for path in sensor.filter_prim_paths_expr]
        observed = net[:, :, bodies] - pairs[:, :, bodies][:, :, :, excluded].sum(3)
    else:
        sensor = cfg.scene.contact_forces
        term = getattr(terms, "thigh_shank_ground_contact", None)
        bodies = [3, 4, 5, 6]
        observed = net[:, :, bodies] - pairs[:, :, bodies].sum(3)
        motion, starts = reference
        # Terminations precede command advancement. Relative targets rotate only about z.
        frame = starts + torch.arange(max(HORIZONS))[:, None]
        command = cfg.commands.motion
        assert frame.max() < motion.time_step_total - 1
        ends = slice(DECIMATION - 1, None, DECIMATION)
        z = heights[ends]
        ref_z = motion.body_pos_w[frame, :, 2]
        reasons["anchor_pos"] = (z[..., 0] - ref_z[..., 0]).abs() > terms.anchor_pos.params["threshold"]
        xy = states[ends, :, 3:5]
        ref_xy = motion.body_quat_w[frame, 0, :2]
        tilt_error = 2 * (xy.square().sum(-1) - ref_xy.square().sum(-1)).abs()
        reasons["anchor_ori"] = tilt_error > terms.anchor_ori.params["threshold"]
        for name in terms.ee_body_pos.params["body_names"]:
            error = z[..., LW_BODY_NAMES.index(name)] - ref_z[..., command.body_names.index(name)]
            reasons[f"ee_body_pos/{name}"] = error.abs() > terms.ee_body_pos.params["threshold"]

    assert sensor.update_period <= DT
    history = sensor.history_length
    threshold = term.params["threshold"] if term is not None else 1.0
    selected = control_peaks(observed, history) > threshold
    full = control_peaks(observed, DECIMATION) > threshold
    terrain = control_peaks(ground[:, :, bodies], DECIMATION) > threshold
    missed = full.any(-1) & ~selected.any(-1)
    other = torch.zeros_like(missed)
    for event in reasons.values():
        other |= event
    if term is not None:
        for col, body in enumerate(bodies):
            reasons[f"{term.func.__name__}/{LW_BODY_NAMES[body]}"] = selected[..., col]
    done = torch.stack(list(reasons.values()), dim=-1).any(-1)
    first = done & (done.int().cumsum(0) == 1)
    false_contact = first & selected.any(-1) & ~terrain.any(-1)
    if term is None:
        false_contact.zero_()
    first_reasons = Counter()
    first_partners = Counter()
    for t, env in first.nonzero().tolist():
        names = [key for key, mask in reasons.items() if mask[t, env]]
        first_reasons["+".join(names)] += 1
        if false_contact[t, env]:
            stop = (t + 1) * DECIMATION
            block = pairs[stop - history:stop, env].norm(dim=-1).amax(0)
            for body in bodies:
                for partner in (block[body] > 0).nonzero().flatten().tolist():
                    first_partners[f"{LW_BODY_NAMES[body]}/{LW_BODY_NAMES[partner]}"] += 1
    full_done = (other | full.any(-1)) if term else other
    corrected = (other | terrain.any(-1)) if term else other

    def survivors(terminated):
        return [int((~terminated[:step].any(0)).sum()) for step in HORIZONS]

    return dict(
        history=history, contact_term=term.func.__name__ if term else None,
        threshold_N=threshold if term else None, survivors=survivors(done),
        survivors_full_history=survivors(full_done), survivors_ground_only=survivors(corrected),
        missed_contact_windows=int(missed.sum()) if term else 0,
        false_resets=int((false_contact & ~other).sum()), first_reasons=dict(first_reasons),
        false_contact_pairs=dict(first_partners),
        first_control_step=((first * torch.arange(1, len(first) + 1)[:, None]).sum(0)).tolist(),
    )


def trajectory_report(initial, net, pairs, ground, states, heights, cfg, reference=None):
    """Compute peaks over the full open-loop trace, including frames after hypothetical resets."""
    strengths = pairs.norm(dim=-1)
    delta = (states[..., 3:7] * initial[:, 3:7]).sum(-1).abs().clamp_max(1.0)
    windows = {}
    for steps in HORIZONS:
        stop = steps * DECIMATION
        peak = strengths[:stop].max().item()
        windows[steps] = dict(
            self_peak_N=peak, self_peak_Ns=peak * DT,
            self_over_1N=int((strengths[:stop].amax((0, 2, 3)) > 1).sum()),
            ground_peak_N=ground[:stop].norm(dim=-1).amax((0, 1)).tolist(),
            root_speed_m_s=states[:stop, :, 7:10].norm(dim=-1).max().item(),
            root_spin_rad_s=states[:stop, :, 10:13].norm(dim=-1).max().item(),
            rotation_rad=(2 * delta[:stop].acos()).max().item(),
            joint_speed_rad_s=states[:stop, :, 23:].abs().max().item(),
        )
    by_pair = {}
    for a, b in combinations(range(len(LW_BODY_NAMES)), 2):
        force = strengths[:, :, a, b]
        if force.max() > 0:
            frame, row = divmod(force.argmax().item(), len(initial))
            by_pair[f"{LW_BODY_NAMES[a]}/{LW_BODY_NAMES[b]}"] = dict(
                rows_over_1N=int((force.amax(0) > 1).sum()), peak_N=force.max().item(),
                peak_physics_step=frame + 1, peak_row=row, first_frame_peak_N=force[0].max().item(),
            )
    return dict(
        count=len(initial), windows=windows, pairs=by_pair,
        first_frame_ground_peak_N=ground[0].norm(dim=-1).max().item(),
        terminations=termination_report(cfg, net, pairs, ground, states, heights, reference),
    )


def check_resets(args):
    initial, (flat, teacher, mimic), motion, frames = reset_batch(args.mode, args.usd, args.samples, args.seed)
    with lw_scene(args.physics, args.mode, len(initial), usd_path=args.usd, policy=args.filter) as f:
        measured, *traces = observe_resets(f, initial, args.filter)
    groups = {}
    start = 0
    for name, cfg in (("nominal", flat), ("flat", flat), ("teacher_student", teacher), ("beyondmimic", mimic)):
        rows = slice(start, start + (1 if name == "nominal" else args.samples))
        reference = (motion, frames) if cfg is mimic else None
        groups[name] = trajectory_report(initial[rows], *(x[:, rows] for x in traces), cfg, reference)
        start = rows.stop
    return dict(
        groups=groups, bodies=LW_BODY_NAMES, dt=DT, decimation=DECIMATION, horizons=HORIZONS,
        nominal=measured[0].tolist(), max_reset_error=(measured - initial).abs().amax(0).tolist(),
        initial_sha256=hashlib.sha256(initial.numpy().tobytes()).hexdigest(),
        motion_sha256=motion.sha256, motion_frames=frames.tolist(),
    )


def check_dynamics(f):
    count = check_colliders(f)
    d = f.data
    device = f.sim.device
    mass = d.body_mass.torch
    assert mass.shape == (4, 11) and (mass > 0).all()
    torch.testing.assert_close(mass.sum(1), mass.new_full((4,), 27.109386), atol=2e-5, rtol=0)
    inertia = d.body_inertia.torch.reshape(4, 11, 3, 3)
    torch.testing.assert_close(inertia, inertia.transpose(-1, -2), atol=1e-6, rtol=1e-5)
    assert (torch.linalg.eigvalsh(inertia) > 0).all()
    xyz = d.body_link_pos_w.torch - f.scene.env_origins[:, None, :]
    # Link origins from the LW kinematic chain at the two unrandomized poses.
    foot, wheel = (
        ((-0.047483, 0.095125), (-0.106541, 0.615938))
        if f.mode == "leg" else ((-0.065717, 0.676427), (0.038477, 0.162737))
    )
    for index, (x, z), offset in ((7, foot, 0.210), (9, wheel, 0.258)):
        expected = xyz.new_tensor([[x, -offset, z], [x, offset, z]])
        torch.testing.assert_close(xyz[:, index:index + 2], expected.expand(4, 2, 3), atol=2e-5, rtol=0)
    torch.testing.assert_close(d.joint_pos.torch, d.default_joint_pos.torch, atol=1e-5, rtol=0)
    for _ in range(3):
        f.step()
    vz = d.root_link_vel_w.torch[:, 2]
    torch.testing.assert_close(vz, torch.full_like(vz, -9.81 * DT * 3), rtol=0.02, atol=0.001)
    assert f.sensor.data.net_forces_w.torch.abs().max() < 1.0
    f.drive(1)
    for _ in range(43):
        f.step()
    before = d.root_link_pose_w.torch.clone()
    previous_q = d.joint_pos.torch.clone()
    reset = torch.tensor([0, 2], device=device)
    keep = torch.tensor([1, 3], device=device)
    f.reset(reset)
    torch.testing.assert_close(d.root_link_pose_w.torch[keep], before[keep], atol=2e-5, rtol=0)
    torch.testing.assert_close(d.joint_pos.torch[keep], previous_q[keep], atol=2e-5, rtol=0)
    torch.testing.assert_close(d.joint_pos.torch[reset], d.default_joint_pos.torch[reset], atol=2e-5, rtol=0)
    assert (d.root_link_pos_w.torch[reset, 2] - before[reset, 2]).min() > 0.01
    for _ in range(7):
        f.step()
        assert f.robot.actuators.applied_effort.torch[reset].abs().max() < 0.01
    assert torch.isfinite(d.body_link_pose_w.torch).all()
    return dict(mass_kg=mass[0].sum().item(), fk=xyz[0].tolist(), reset_ids=reset.tolist(), colliders=count)


def first_episode_report(terms, internal, external, used_rsi):
    """Count each row up to and including its first end. More than one cause can fire on that step."""
    done = torch.stack(list(terms.values())).any(0)
    assert done.shape == internal.shape == external.shape == (max(HORIZONS), len(used_rsi))
    assert torch.isfinite(internal).all() and torch.isfinite(external).all()
    assert torch.equal(terms["illegal_contact"], external > 1.0)
    active = (done.long().cumsum(0) - done.long()) == 0
    first = active & done
    internal = internal.masked_fill(~active, 0)
    external = external.masked_fill(~active, 0)
    return dict(
        rows=len(used_rsi),
        running={h: int((~done[:h].any(0)).sum()) for h in HORIZONS},
        first_causes={k: int((flags & first).sum()) for k, flags in terms.items()},
        rsi_rows=int(used_rsi.sum()),
        rsi_first_ends=int((first & used_rsi).sum()),
        default_first_ends=int((first & ~used_rsi).sum()),
        self_over_1N_rows=int((internal > 1.0).any(0).sum()),
        first_step_self_over_1N_rows=int((internal[0] > 1.0).sum()),
        peak_self_pair_N=float(internal.max()),
        peak_external_N=float(external.max()),
    )


def check_partial_reset(before, after, ids):
    """The selected rows must be cleared without disturbing either history on the other rows."""
    for original, current in zip(before, after, strict=True):
        expected = original.clone()
        expected[ids] = 0
        torch.testing.assert_close(current, expected, rtol=0, atol=0)


def check_initial_offsets(robot, used_rsi):
    """Check the regular reset against each robot's randomized default, before the first action."""
    data = robot.data
    ordinary = ~used_rsi
    pos = data.joint_pos.torch[ordinary]
    vel = data.joint_vel.torch[ordinary]
    limits = data.soft_joint_pos_limits.torch[ordinary]
    center = data.default_joint_pos.torch[ordinary]
    lo, hi = limits.unbind(-1)
    assert (pos >= (center - 0.2).clamp(lo, hi) - 1e-5).all()
    assert (pos <= (center + 0.2).clamp(lo, hi) + 1e-5).all()
    dv = vel - data.default_joint_vel.torch[ordinary]
    assert (dv.abs() <= 0.30001).all()
    if not len(pos):
        return None
    return dict(position_max_rad=float((pos - center).abs().max()), velocity_max_rad_s=float(dv.abs().max()))


def base_histories(sensor):
    data = sensor.data
    return data.net_normal_forces_w_history.torch, data.normal_force_matrix_w_history.torch


def wheel_reset_report(raw, ids):
    """Check the pose read back before stepping, including a non-contiguous partial reset."""
    term = raw.event_manager.get_term_cfg("randomize_reset_joints")
    if not term.params.get("avoid_self_collision"):
        return None
    reset = term.func
    pos = raw.scene["robot"].data.joint_pos.torch[ids]
    margin = term.params["min_clearance"]
    attempts = reset.last_attempts
    assert len(pos) == len(attempts)
    assert torch.equal(reset.first_clearance >= margin, attempts == 1)
    gap = reset.clearance(pos)
    assert torch.isfinite(gap).all() and (gap >= margin).all()
    return dict(rows=len(pos), minimum_projected_gap_m=gap.min().item(),
                first_rejected=int((attempts != 1).sum()), fallback=int((attempts == 0).sum()),
                attempts_histogram=attempts.bincount(minlength=term.params["max_sampling_attempts"] + 1).tolist())


def velocity_reset_batch(env, audit):
    """Use the task's reset, delays, terrain and autoreset. Record contact before buffers are cleared."""
    raw = env.unwrapped
    counts = audit.counts() if audit else {}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start_time = time.perf_counter()
    obs, _ = env.reset()
    torch.cuda.synchronize()
    reset_ms = 1000 * (time.perf_counter() - start_time)
    peak_bytes = torch.cuda.max_memory_allocated()
    wheel = wheel_reset_report(raw, slice(None))
    assert all(v.isfinite().all() for v in obs.values())
    used_rsi = torch.zeros(raw.num_envs, device=raw.device, dtype=torch.bool)
    if audit:
        audit.check(raw)
        used_rsi = raw.amp_rsi.stats.used_rsi.clone()
        counts = {k: v - counts[k] for k, v in audit.counts().items()}
        assert counts["resets"] == raw.num_envs and counts["accepted"] == int(used_rsi.sum())
    robot = raw.scene["robot"]
    offsets = check_initial_offsets(robot, used_rsi)
    manager = raw.termination_manager
    sensor = raw.scene["base_contact_forces"]
    term = manager.get_term_cfg("illegal_contact")
    original = term.func
    assert term.params["threshold"] == 1.0
    internal, external = [], []

    def trace(target, **kwargs):
        flag = original(target, **kwargs)
        net, pairs = base_histories(sensor)
        assert net.shape == (raw.num_envs, DECIMATION, 1, 3)
        assert pairs.shape == (*net.shape[:-1], len(LW_BODY_NAMES), 3)
        if wheel is not None and not internal:
            # Newest sample is first. The last frame of control step one is physics step one.
            first = pairs[:, -1].norm(dim=-1).amax((1, 2))
            wheel.update(first_physics_over_1N=int((first > 1).sum()), first_physics_peak_N=float(first.max()))
        internal.append(pairs.norm(dim=-1).amax((1, 2, 3)))
        external.append((net - pairs.sum(-2)).norm(dim=-1).amax((1, 2)))
        return flag

    actions = torch.zeros(raw.num_envs, 10, device=raw.device)
    flags = {name: [] for name in manager.active_terms}
    start = raw.sim.get_physics_step_count()
    with patch.object(term, "func", trace):
        for _ in range(max(HORIZONS)):
            obs, reward, terminated, timeout, _ = env.step(actions)
            if audit:
                audit.check(raw)
            assert reward.isfinite().all() and all(v.isfinite().all() for v in obs.values())
            assert robot.data.joint_vel.torch.isfinite().all()
            for name, values in flags.items():
                values.append(manager.get_term(name).clone())
            assert torch.equal(terminated | timeout, torch.stack([v[-1] for v in flags.values()]).any(0))
            assert torch.equal(flags["illegal_contact"][-1], external[-1] > 1.0)
    assert raw.sim.get_physics_step_count() - start == max(HORIZONS) * DECIMATION
    report = first_episode_report({k: torch.stack(v) for k, v in flags.items()},
                                  torch.stack(internal), torch.stack(external), used_rsi)
    return dict(**report, regular_offsets=offsets, reference_resets=counts, wheel_reset=wheel,
                reset_ms=reset_ms, peak_torch_allocated_bytes=peak_bytes)


def check_velocity_resets(args):
    """Run an LW velocity training configuration headlessly, with no policy or runner."""
    import gymnasium as gym
    import robot_lab.tasks  # noqa: F401
    from isaaclab.app import launch_simulation
    from isaaclab_rl.entrypoints.backends.runner_rsl_rl import configure_rsl_rl_env_cfg
    from isaaclab_rl.entrypoints.common import close_env
    from isaaclab_tasks.utils import resolve_task_config

    from scripts.reinforcement_learning.rsl_rl.cli_args import amp_train_argv
    from scripts.tests.test_lw_amp_rsi_runtime import ResetAudit

    argv = amp_train_argv(args.task, [f"--task={args.task}", "--viz=none", f"physics={args.physics}"])
    cfg, agent = resolve_task_config(args.task, "rsl_rl_cfg_entry_point",
                                     overrides=[item for item in argv if not item.startswith("--")])
    if hasattr(agent, "resolve_amp_policy"):
        agent.resolve_amp_policy()
    agent.validate()
    cfg.scene.num_envs = args.samples
    cfg.seed = agent.seed = args.seed
    cfg.sim.device = agent.device = "cuda:0"
    cfg.log_dir = None
    configure_rsl_rl_env_cfg(cfg, agent)
    assert cfg.scene.robot.spawn.usd_path == LW_USD_PATH
    assert cfg.decimation == DECIMATION and cfg.sim.dt == DT
    assert cfg.events.randomize_actuator_delays.params["strategy"] == "random"
    assert cfg.events.randomize_reset_joints.params["position_range"] == (-0.2, 0.2)
    assert cfg.events.randomize_reset_joints.params["velocity_range"] == (-0.3, 0.3)
    wheel = "-wheel-" in args.task
    assert cfg.events.randomize_reset_joints.params.get("avoid_self_collision", False) == wheel
    with launch_simulation(cfg, {"device": cfg.sim.device, "visualizer": ["none"]}):
        env = gym.make(args.task, cfg=cfg)
        try:
            raw = env.unwrapped
            manager = raw.sim.backend_manager
            if args.physics == "ovphysx":
                assert type(manager).__name__ == "OvPhysxManager"
            else:
                assert type(manager.backend.solver_ops).__name__ == "MJWarpSolver"
            assert raw.action_manager.action_term_dim == [8, 2]
            assert tuple(raw.scene["robot"].joint_names) == LW_JOINT_NAMES
            reset = getattr(raw, "amp_rsi", None)
            assert (reset is not None) == ("Amp" in args.task)
            audit = ResetAudit(raw) if reset is not None else None
            if audit:
                assert cfg.amp_rsi["probability"] == agent.amp_rsi_probability == 0.5
            with patch.object(reset, "apply", audit.capture) if audit else nullcontext():
                batches = [velocity_reset_batch(env, audit) for _ in range(4)]
                ids = torch.arange(0, raw.num_envs, 2, device=raw.device, dtype=torch.int32)
                sensor = raw.scene["base_contact_forces"]
                before = [x.clone() for x in base_histories(sensor)]
                robot = raw.scene["robot"]
                untouched = robot.data.joint_pos.torch[1::2].clone()
                raw.reset(env_ids=ids)
                partial = wheel_reset_report(raw, ids)
                if wheel:
                    torch.testing.assert_close(robot.data.joint_pos.torch[1::2], untouched, atol=1e-5, rtol=0)
                if audit:
                    audit.check(raw)
                check_partial_reset(before, base_histories(sensor), ids)
            return dict(backend=type(manager).__name__, batches=batches, partial_reset_rows=len(ids),
                        partial_wheel_reset=partial,
                        rsi_all_resets=audit.report() if audit else None)
        finally:
            close_env(env)


if __name__ == "__main__":
    parser = parser_for_asset(__doc__)
    parser.set_defaults(mode=None)
    parser.add_argument("--task", help="LW velocity training task ID for four batches of actual resets.")
    parser.add_argument("--usd", help="Converted LW USD for a 10-control-step open-loop reset diagnostic.")
    parser.add_argument("--filter", choices=FILTERS, help="Additional in-memory pair exclusions.")
    parser.add_argument("--samples", type=int, default=128, help="Reset count per randomized group.")
    parser.add_argument("--seed", type=int, default=20261229)
    args = parser.parse_args()
    if args.task is not None:
        from scripts.tests.test_task_registry import expected_lw_tasks

        if args.task not in expected_lw_tasks() or "-Velocity-" not in args.task or "-Play-" in args.task:
            parser.error("--task requires a registered LW velocity training ID.")
        if args.samples < 2 or any(v is not None for v in (args.usd, args.filter, args.mode)):
            parser.error("--task requires at least two samples and cannot use --usd, --filter or --mode.")
    else:
        args.filter = args.filter or "none"
        args.mode = args.mode or "leg"
    if args.samples < 1 or (args.filter not in (None, "none") and not args.usd):
        parser.error("Use a positive sample count and provide --usd for diagnostic filters.")
    with torch.inference_mode():
        if args.task:
            result = check_velocity_resets(args)
        elif args.usd:
            result = check_resets(args)
        else:
            with lw_scene(args.physics, args.mode, 4) as fixture:
                result = check_dynamics(fixture)
    print("PASS", json.dumps({**vars(args), **result}, allow_nan=False))
