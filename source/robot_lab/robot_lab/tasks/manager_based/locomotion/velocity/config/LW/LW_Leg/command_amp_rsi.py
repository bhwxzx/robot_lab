"""Command-matched LW reference states for training-time resets."""

from collections import defaultdict
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import torch

from isaaclab.utils.math import matrix_from_quat, quat_apply, quat_conjugate, quat_mul, yaw_quat
from rsl_rl.utils.command_amp_loader import CommandGridSampler
from rsl_rl.utils.motion_loader import resolve_motion_files


_STATE_SHAPES = {
    "root_pos": (3,), "root_quat": (4,), "root_lin_vel": (3,), "root_ang_vel": (3,),
    "joint_pos": (8,), "joint_vel": (8,), "foot_pos": (2, 3), "foot_quat": (2, 4),
    "foot_contact": (2,),
}


def _checked_bytes(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"CommandAMP RSI checksum mismatch: {path}")
    return data


class ReferenceStates(CommandGridSampler):
    """Preload matching NPZ states once. Frame indices here are independent of discriminator window starts."""

    def __init__(self, cfg, step_dt, device):
        package = Path(cfg["package"])
        if not (package / "manifest.json").is_file():
            raise FileNotFoundError(
                f"Missing CommandAMP RSI package at {package}. Set agent.amp_rsi_path or agent.amp_rsi_probability=0."
            )
        sums = {name: digest for digest, name in (
            line.split(maxsplit=1) for line in (package / "SHA256SUMS").read_text().splitlines()
        )}
        manifest = json.loads(_checked_bytes(package / "manifest.json", sums["manifest.json"]))
        if manifest["format_version"] != "lw_rsi_v1" or manifest["source_release"] != cfg["dataset_version"]:
            raise ValueError("RSI package does not match the CommandAMP dataset version")
        if not math.isclose(step_dt, manifest["frame_duration"]):
            raise ValueError("RSI requires the same control timestep as the paired AMP frames")
        self.joint_names = manifest["joint_names"]
        self.foot_names = manifest["foot_names"]
        if len(set(self.joint_names)) != 8 or self.foot_names != ["left_foot_link", "right_foot_link"]:
            raise ValueError("Unexpected LW RSI joint or foot layout")

        files = [Path(f) for f in dict.fromkeys(resolve_motion_files(cfg["motion_files"]))]
        records = {c["amp_file"]: c for c in manifest["trajectories"]}
        if (len(records) != manifest["clips"] or len(files) != len(records)
                or {f.name for f in files} != records.keys()):
            raise ValueError("Expected one RSI recording per active AMP clip")
        _checked_bytes(files[0].parent.parent / "SHA256SUMS", manifest["source_sha256sums"])
        groups = defaultdict(list)
        states = defaultdict(list)
        lengths, phases = [], []
        for i, path in enumerate(files):
            record = records[path.name]
            # Check the actual files used by the discriminator, including the standing clip.
            _checked_bytes(path, record["amp_sha256"])
            name = record["file"]
            if name != f"motion_rsi/{path.stem}.npz" or record["sha256"] != sums[name]:
                raise ValueError(f"Invalid RSI file pairing for {path.name}")
            data = _checked_bytes(package / name, record["sha256"])
            with np.load(io.BytesIO(data), allow_pickle=False) as clip:
                vx, vy, wz = record["command"]
                stand = vx == wz == 0
                weight = float(clip["MotionWeight"])
                if vy != 0 or not all(map(math.isfinite, (vx, wz, weight))) or weight <= 0:
                    raise ValueError(f"Invalid RSI command or weight for {path.name}")
                expected = {
                    "FormatVersion": manifest["format_version"], "SourceAMPFile": path.name,
                    "SourceAMPSHA256": record["amp_sha256"], "SourceRelease": manifest["source_release"],
                    "SourceURDFSHA256": manifest["urdf_sha256"], "Command": record["command"],
                    "ClipType": "stand" if stand else "episode", "FrameDuration": manifest["frame_duration"],
                    "RootVelocityFrame": "world", "RootVelocityPoint": "base_link", "QuaternionOrder": "wxyz",
                    "RotationConvention": "link_to_world", "JointNames": self.joint_names, "FootNames": self.foot_names,
                }
                for key, value in expected.items():
                    if clip[key].tolist() != value:
                        raise ValueError(f"Unexpected RSI {key} for {path.name}")

                n = record["frames"]
                time = clip["time"]
                if time.shape != (n,) or not np.allclose(time, np.arange(n) * step_dt, rtol=0, atol=1e-8):
                    raise ValueError(f"Invalid RSI frame times for {path.name}")
                start, end, stride = 0, n, 1
                if not stand:
                    if cfg["cruise_only"]:
                        start = math.ceil(float(clip["CruiseStart"]) / step_dt - 1e-8)
                        end = math.ceil(float(clip["BrakeStart"]) / step_dt - 1e-8)
                    period = float(clip["StridePeriod"]) / step_dt
                    stride = round(period)
                    if not (0 <= start < end <= n and 0 < stride <= end - start and math.isclose(period, stride)):
                        raise ValueError(f"Invalid RSI cruise interval or stride for {path.name}")
                groups[vx, wz].append((i, weight))
                lengths.append(end - start)
                phases.append(stride)
                for key, shape in _STATE_SHAPES.items():
                    array = clip[key]
                    if array.shape != (n, *shape) or not np.isfinite(array).all():
                        raise ValueError(f"Invalid {key} for {path.name}")
                    if key.endswith("_quat") and not np.allclose(np.linalg.norm(array, axis=-1), 1, atol=1e-6):
                        raise ValueError(f"Invalid quaternion for {path.name}")
                    if key == "foot_contact" and (array.dtype != np.bool_ or not array.any(axis=1).all()):
                        raise ValueError(f"Invalid planned support for {path.name}")
                    states[key].append(array[start:end])

        super().__init__(groups, device, cfg["stand_threshold"])
        self.lengths = torch.tensor(lengths, device=device)
        self.starts = self.lengths.cumsum(0) - self.lengths
        self.phases = torch.tensor(phases, device=device) if cfg["phase_balanced_sampling"] else None
        self.states = {
            key: torch.as_tensor(np.concatenate(parts), device=device,
                                 dtype=torch.bool if key == "foot_contact" else torch.float32)
            for key, parts in states.items()
        }
        print(f"[CommandAMP] RSI {package} ({len(files)} clips, {sum(lengths)} frames, manifest {sums['manifest.json']})")

    def sample(self, commands):
        clips = self.sample_clip_ids(commands)
        phases = self.phases[clips] if self.phases is not None else None
        indices = self.starts[clips] + self.sample_offsets(self.lengths[clips], phases)
        return {key: data[indices] for key, data in self.states.items()}


def place_reference(state, spawn_pose, origin_z, soles, terrain_height, clearance, max_support_gap):
    """Rigidly move the reference to the randomized spawn XY/yaw and align both soles to the terrain."""
    reference_q = state["root_quat"]
    delta = quat_mul(yaw_quat(spawn_pose[:, 3:]), quat_conjugate(yaw_quat(reference_q)))
    position = spawn_pose[:, :3].clone()
    position[:, 2] = origin_z + state["root_pos"][:, 2]
    feet = []
    for i, sole in enumerate(soles):
        xyz = position + quat_apply(delta, state["foot_pos"][:, i] - state["root_pos"])
        q = quat_mul(delta, state["foot_quat"][:, i])
        rotation = matrix_from_quat(q)
        # A different corner can be lowest relative to a non-planar patch.
        if sole.vertices is not None and not sole.round_shapes:
            points = xyz[:, None, :] + sole.vertices @ rotation.transpose(1, 2)
        else:
            points = sole.lowest(torch.cat((xyz, q), dim=1), rotation[:, 2, :])[:, None, :]
        heights = terrain_height(points)
        feet.append((points[..., 2] - heights).amin(dim=1).masked_fill(~heights.isfinite().all(dim=1), torch.inf))
    gaps = torch.stack(feet, dim=1)
    correction = clearance - gaps.amin(dim=1)
    support = (gaps + correction[:, None]).masked_fill(~state["foot_contact"], 0)
    valid = gaps.isfinite().all(dim=1) & (support.amax(dim=1) <= max_support_gap)
    position[:, 2] += correction
    root = torch.cat((position, quat_mul(delta, reference_q), quat_apply(delta, state["root_lin_vel"]),
                      quat_apply(delta, state["root_ang_vel"])), dim=1)
    return root, correction, valid


def _prime_position_delays(robot, ids, targets):
    # Isaac Lab 2.3.2 resets each row independently, but DelayBuffer.compute advances *all* rows.
    # Prime only the reset rows. On the first reset scene.write_data_to_sim initializes fresh rings.
    for actuator in robot.actuators.values():
        ring = actuator.positions_delay_buffer._circular_buffer
        if ring._buffer is not None:
            ring._buffer[:, ids] = targets[:, actuator.joint_indices]
            ring._num_pushes[ids] = ring.max_length


def restore_controls(robot, manager, ids, positions):
    """Set zero wheel speed and a position target consistent with this environment's encoder calibration."""
    zeros = torch.zeros_like(positions)
    robot.set_joint_position_target(positions, env_ids=ids)
    robot.set_joint_velocity_target(zeros, env_ids=ids)
    robot.set_joint_effort_target(zeros, env_ids=ids)
    _prime_position_delays(robot, ids, positions)
    offset = 0
    for name in manager.active_terms:
        term = manager.get_term(name)
        target = (positions if name == "joint_pos" else zeros)[:, term._joint_ids]
        bias = term._offset[ids] if isinstance(term._offset, torch.Tensor) else term._offset
        scale = term._scale[ids] if isinstance(term._scale, torch.Tensor) else term._scale
        raw = (target - bias) / scale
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
            "RSI/reset_fraction": passed / total.clamp_min(1),
            "RSI/fallback_fraction": (requested - passed) / requested.clamp_min(1),
            "RSI/left_support_fraction": left / passed.clamp_min(1),
            "RSI/right_support_fraction": right / passed.clamp_min(1),
            "RSI/height_correction": height / passed.clamp_min(1),
            "RSI/early_failure_rate": bad_rsi / n_rsi.clamp_min(1),
            "RSI/default_early_failure_rate": bad_default / n_default.clamp_min(1),
        })


class CommandAmpRsi:
    """Replace only selected rows of the ordinary reset, after the new command is known."""

    def __init__(self, env, cfg):
        from pxr import UsdGeom
        from robot_lab.tasks.manager_based.locomotion.velocity.mdp.foot_rewards import _Sole, terrain_height_below

        self.probability = cfg["probability"]
        self.clearance = cfg["ground_clearance"]
        self.max_gap = cfg["max_support_gap"]
        self.attempts = cfg["max_resample_attempts"]
        if not 0 < self.probability <= 1:
            raise ValueError("amp_rsi_probability must be between 0 and 1")
        if not 0 <= self.clearance <= self.max_gap < math.inf:
            raise ValueError("RSI requires 0 <= ground_clearance <= max_support_gap")
        if type(self.attempts) is not int or self.attempts < 1:
            raise ValueError("amp_rsi_max_resample_attempts must be a positive integer")
        self.data = ReferenceStates(cfg, env.step_dt, env.device)
        self.robot = env.scene["robot"]
        self.leg_ids, _ = self.robot.find_joints(self.data.joint_names, preserve_order=True)
        body_ids, _ = self.robot.find_bodies(self.data.foot_names, preserve_order=True)
        if set(env.action_manager.active_terms) != {"joint_pos", "joint_vel"}:
            raise ValueError("LW RSI requires the leg position and wheel velocity actions")
        self.command = env.command_manager.get_term("base_velocity")
        if self.command.cfg.heading_command:
            raise ValueError("LW RSI expects direct yaw-rate commands")
        paths = self.robot.root_physx_view.link_paths[0]
        cache = UsdGeom.XformCache()
        self.soles = [_Sole(env.sim.stage.GetPrimAtPath(paths[i]), cache, env.device) for i in body_ids]
        self.terrain_height = lambda points: terrain_height_below(env, points)
        self.stats = ResetStatistics(env)

    def apply(self, env, ids):
        # On the initial explicit reset UniformVelocityCommand has sampled the standing flag
        # but compute() has not applied it yet. Never resample or advance command timers here.
        standing = self.command.is_standing_env[ids]
        self.command.command[ids[standing]] = 0.0
        commands = self.command.command[ids][:, (0, 2)]
        moving = torch.linalg.vector_norm(commands, dim=1) > self.data.stand_threshold
        pending = (moving & (torch.rand(len(ids), device=ids.device) < self.probability)).nonzero().flatten()
        requests = len(pending)
        selected = []
        for _ in range(self.attempts):
            if not len(pending):
                break
            batch = ids[pending]
            state = self.data.sample(commands[pending])
            root, correction, valid = place_reference(
                state, self.robot.data.root_link_pose_w[batch], env.scene.env_origins[batch, 2],
                self.soles, self.terrain_height, self.clearance, self.max_gap,
            )
            selected.append((batch[valid], root[valid], state["joint_pos"][valid], state["joint_vel"][valid],
                             state["foot_contact"][valid], correction[valid]))
            pending = pending[~valid]

        # Keep the ordinary reset untouched for rejected rows. Write accepted rows in one batch.
        if selected:
            accepted, root, leg_pos, leg_vel, contact, correction = (torch.cat(t) for t in zip(*selected))
            if len(accepted):
                pos = self.robot.data.default_joint_pos[accepted].clone()
                vel = torch.zeros_like(pos)
                pos[:, self.leg_ids] = leg_pos
                vel[:, self.leg_ids] = leg_vel
                self.robot.write_root_link_state_to_sim(root, env_ids=accepted)
                self.robot.write_joint_state_to_sim(pos, vel, env_ids=accepted)
                restore_controls(self.robot, env.action_manager, accepted, pos)
                # Auto-reset in step() has no sim.forward() before the first critic and AMP foot observations.
                env.sim.physics_sim_view.update_articulations_kinematic()
        else:
            accepted = ids[:0]
            contact = torch.empty((0, 2), dtype=torch.bool, device=ids.device)
            correction = commands.new_empty(0)
        self.stats.update(env, ids, requests, accepted, contact, correction)
