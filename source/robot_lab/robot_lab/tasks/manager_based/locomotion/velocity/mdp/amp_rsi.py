# SPDX-License-Identifier: BSD-3-Clause
"""Place sampled AMP states on the current terrain at the end of native resets."""

import torch
from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_conjugate, quat_mul, yaw_quat

from robot_lab.rl.amp_rsi_data import AmpReferenceStates


def _foot_gap(points, terrain_height, step_threshold):
    """Check hull clearance and nearby height jumps, including the interior of the projected foot.

    The small stencil covers the whole XY bounding rectangle. Conservatively reject a stair
    crossing even if the tread only clips the toe or passes between sparse hull vertices.
    """
    lower, upper = points.amin(1), points.amax(1)
    axis = torch.linspace(0, 1, 5, device=points.device, dtype=points.dtype)
    xy = torch.cartesian_prod(axis, axis)
    samples = lower[:, None, :2] + xy * (upper - lower)[:, None, :2]
    probes = torch.cat((samples, upper[:, None, 2:].expand(-1, len(xy), -1)), dim=2)
    heights = terrain_height(torch.cat((points, probes), dim=1))
    hull, grid = heights.split((points.shape[1], len(xy)), dim=1)
    grid = grid.view(-1, len(axis), len(axis))
    jump = torch.maximum(grid.diff(dim=1).abs().amax((1, 2)), grid.diff(dim=2).abs().amax((1, 2)))
    # Round-off from casting rays a metre above the terrain must not hide a 30 mm riser.
    valid = heights.isfinite().all(dim=1) & (jump < step_threshold - 1e-6)
    return (points[..., 2] - hull).amin(dim=1), valid


def place_reference(state, spawn_pose, origin_z, soles, terrain_height, clearance, max_support_gap, step_threshold):
    """Preserve the sampled pose, using only a common vertical shift after spawn XY/yaw alignment."""
    reference_q = state["root_quat"]
    delta = quat_mul(yaw_quat(spawn_pose[:, 3:]), quat_conjugate(yaw_quat(reference_q)))
    position = spawn_pose[:, :3].clone()
    position[:, 2] = origin_z + state["root_pos"][:, 2]
    gaps = []
    valid = state["foot_contact"].any(dim=1)
    for i, sole in enumerate(soles):
        xyz = position + quat_apply(delta, state["foot_pos"][:, i] - state["root_pos"])
        rotation = matrix_from_quat(quat_mul(delta, state["foot_quat"][:, i]))
        points = xyz[:, None, :] + sole.vertices @ rotation.transpose(1, 2)
        gap, usable = _foot_gap(points, terrain_height, step_threshold)
        valid &= usable
        gaps.append(gap)
    gaps = torch.stack(gaps, dim=1)
    # Both feet constrain penetration. Only planned supports constrain the upper limit.
    correction = clearance - gaps.amin(dim=1)
    support = (gaps + correction[:, None]).masked_fill(~state["foot_contact"], 0)
    # A subtraction at the 10 mm boundary can round upwards in FP32.
    valid &= support.amax(dim=1) <= max_support_gap + torch.finfo(gaps.dtype).eps
    position[:, 2] += correction
    root = torch.cat((position, quat_mul(delta, reference_q), quat_apply(delta, state["root_lin_vel"]),
                      quat_apply(delta, state["root_ang_vel"])), dim=1)
    return root, correction, valid


def restore_controls(robot, manager, ids, positions, action_ids):
    """Set calibrated leg position and zero wheel speed without advancing any native delay queues."""
    zeros = torch.zeros_like(positions)
    robot.set_joint_position_target_index(target=positions, env_ids=ids)
    robot.set_joint_velocity_target_index(target=zeros, env_ids=ids)
    robot.set_joint_effort_target_index(target=zeros, env_ids=ids)
    offset = 0
    for name in manager.active_terms:
        term = manager.get_term(name)
        joints = action_ids[name]
        if name == "joint_pos":
            target = positions[:, joints]
            bias = robot.data.default_joint_pos.torch[ids][:, joints]
        else:
            target = zeros[:, joints]
            bias = robot.data.default_joint_vel.torch[ids][:, joints]
        raw = (target - bias) / term.cfg.scale
        term.raw_actions[ids] = raw
        term.processed_actions[ids] = target
        columns = slice(offset, offset + term.action_dim)
        manager.action[ids, columns] = raw
        manager.prev_action[ids, columns] = raw
        offset += term.action_dim


class ResetStatistics:
    """Cumulative rates per worker. Measure elapsed steps independently of randomized episode counters."""

    def __init__(self, env):
        self.started = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
        self.used_rsi = torch.zeros_like(self.started, dtype=torch.bool)
        self.first_second = round(1.0 / env.step_dt)
        self.totals = torch.zeros(10, device=env.device, dtype=torch.float64)

    def update(self, env, ids, requests, accepted, contact, correction):
        elapsed = env.common_step_counter - self.started[ids]
        failures = env.termination_manager.terminated[ids]
        # Exclude initial and explicit resets, and timeouts truncated before the first second.
        done = (self.started[ids] >= 0) & (elapsed > 0) & (
            failures | (env.termination_manager.time_outs[ids] & (elapsed >= self.first_second))
        )
        early = failures & (elapsed <= self.first_second)
        previous = self.used_rsi[ids]
        rsi, default = done & previous, done & ~previous
        self.totals[:3] += self.totals.new_tensor([len(ids), requests, len(accepted)])
        left, right = contact.unbind(1)
        self.totals[3:] += torch.stack([
            (left & ~right).sum(), (right & ~left).sum(), correction.abs().sum(),
            rsi.sum(), (rsi & early).sum(), default.sum(), (default & early).sum(),
        ])
        self.started[ids] = env.common_step_counter
        self.used_rsi[ids] = False
        self.used_rsi[accepted] = True
        total, requested, passed, left, right, height, n_rsi, bad_rsi, n_default, bad_default = self.totals
        env.extras["log"].update({
            "RSI/request_fraction": requested / total.clamp_min(1),
            "RSI/reset_fraction": passed / total.clamp_min(1),
            "RSI/fallback_fraction": (requested - passed) / requested.clamp_min(1),
            "RSI/left_support_fraction": left / passed.clamp_min(1),
            "RSI/right_support_fraction": right / passed.clamp_min(1),
            "RSI/double_support_fraction": (passed - left - right) / passed.clamp_min(1),
            "RSI/height_correction": height / passed.clamp_min(1),
            "RSI/early_failure_rate": bad_rsi / n_rsi.clamp_min(1),
            "RSI/default_early_failure_rate": bad_default / n_default.clamp_min(1),
        })


class AmpRsi:
    """Replace only selected rows of the ordinary reset, after the new command is known."""

    def __init__(self, env, cfg):
        from pxr import UsdGeom
        from .foot_rewards import _Sole, foot_link_paths, terrain_height_below

        self.cfg = cfg
        self.data = AmpReferenceStates(cfg, env.step_dt, env.device)
        self.robot = env.scene["robot"]
        self.leg_ids, _ = self.robot.find_joints(self.data.joint_names, preserve_order=True)
        body_ids, _ = self.robot.find_bodies(self.data.foot_names, preserve_order=True)
        if set(env.action_manager.active_terms) != {"joint_pos", "joint_vel"}:
            raise ValueError("LW RSI requires the leg position and wheel velocity actions")
        self.action_ids = {}
        for name in env.action_manager.active_terms:
            action = env.action_manager.get_term(name).cfg
            if not action.use_default_offset or not isinstance(action.scale, (float, int)) or not action.scale:
                raise ValueError("LW RSI requires calibrated joint actions with nonzero scalar scales")
            joints, _ = self.robot.find_joints(action.joint_names, preserve_order=action.preserve_order)
            self.action_ids[name] = joints
        if set(self.action_ids["joint_pos"]) != set(self.leg_ids):
            raise ValueError("LW RSI and position control must reference the same eight joints")
        self.command = env.command_manager.get_term("base_velocity")
        if self.command.cfg.heading_command:
            raise ValueError("LW RSI expects direct yaw-rate commands")
        paths = foot_link_paths(env, self.robot, body_ids)
        cache = UsdGeom.XformCache()
        self.soles = [_Sole(env.sim.stage.GetPrimAtPath(path), cache, env.device) for path in paths]
        if any(sole.vertices is None or sole.round_shapes for sole in self.soles):
            raise ValueError("LW RSI requires the convex collision meshes of both feet")
        self.terrain_height = lambda points: terrain_height_below(env, points)
        self.stats = ResetStatistics(env)

    def apply(self, env, ids):
        # On the initial explicit reset UniformVelocityCommand has sampled the standing flag
        # but compute() has not applied it yet. Never resample or advance command timers here.
        standing = self.command.is_standing_env[ids]
        self.command.command[ids[standing]] = 0.0
        commands = self.command.command[ids][:, (0, 2)]
        moving = torch.linalg.vector_norm(commands, dim=1) > self.data.grid.stand_threshold
        pending = (moving & (torch.rand(len(ids), device=ids.device) < self.cfg["probability"])).nonzero().flatten()
        requests = len(pending)
        selected = []
        for _ in range(self.cfg["max_resample_attempts"]):
            if not len(pending):
                break
            batch = ids[pending]
            state = self.data.sample(commands[pending])
            # Limit temporary ray tensors when many environments reset at once.
            results = []
            for rows in range(0, len(batch), 256):
                part = slice(rows, rows + 256)
                targets = batch[part]
                results.append(place_reference(
                    {k: v[part] for k, v in state.items()},
                    self.robot.data.root_link_pose_w.torch[targets], env.scene.env_origins[targets, 2],
                    self.soles, self.terrain_height, self.cfg["ground_clearance"], self.cfg["max_support_gap"],
                    self.cfg["terrain_step_threshold"],
                ))
            root, correction, valid = (torch.cat(columns) for columns in zip(*results))
            selected.append((batch[valid], root[valid], state["joint_pos"][valid], state["joint_vel"][valid],
                             state["foot_contact"][valid], correction[valid]))
            pending = pending[~valid]

        # Keep the ordinary reset untouched for rejected rows. Write accepted rows in one batch.
        if selected:
            accepted, root, leg_pos, leg_vel, contact, correction = (torch.cat(t) for t in zip(*selected))
            if len(accepted):
                pos = self.robot.data.default_joint_pos.torch[accepted].clone()
                vel = torch.zeros_like(pos)
                pos[:, self.leg_ids] = leg_pos
                vel[:, self.leg_ids] = leg_vel
                self.robot.write_root_link_pose_to_sim_index(root_pose=root[:, :7].contiguous(), env_ids=accepted)
                self.robot.write_root_link_velocity_to_sim_index(root_velocity=root[:, 7:].contiguous(), env_ids=accepted)
                self.robot.write_joint_position_to_sim_index(position=pos, env_ids=accepted)
                self.robot.write_joint_velocity_to_sim_index(velocity=vel, env_ids=accepted)
                restore_controls(self.robot, env.action_manager, accepted, pos, self.action_ids)
        else:
            accepted = ids[:0]
            contact = torch.empty((0, 2), dtype=torch.bool, device=ids.device)
            correction = commands.new_empty(0)
        self.stats.update(env, ids, requests, accepted, contact, correction)
