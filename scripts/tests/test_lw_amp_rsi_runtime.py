# SPDX-License-Identifier: BSD-3-Clause
"""Verify native AMP reset results against the selected NPZ frames, without running a learning loop."""

from unittest.mock import patch

import torch
from isaaclab.actuators.newton import read_group_parameter
from isaaclab.utils.math import quat_apply, quat_conjugate, quat_mul, yaw_quat

from robot_lab.tasks.manager_based.locomotion.velocity.mdp import amp_rsi


class ResetAudit:
    """Observe candidate selection and verify actual simulator state after the native forward pass."""

    def __init__(self, env):
        self.reset = env.amp_rsi
        self.apply = self.reset.apply
        self.rows = self.partial = self.rejected = self.calls = self.first = 0
        self.pending = None
        self.errors = {}
        self.lags = set()

    def _close(self, name, actual, expected, atol=2e-5):
        error = (actual - expected).abs().max().item()
        self.errors[name] = max(error, self.errors.get(name, 0.0))
        torch.testing.assert_close(actual, expected, rtol=0, atol=atol, msg=lambda s: f"{name}: {s}")

    def capture(self, env, ids):
        assert self.pending is None
        self.calls += 1
        self.partial += int(len(ids) < env.num_envs)
        reset = self.reset
        data = reset.robot.data
        state = lambda: torch.cat((data.root_link_pose_w.torch, data.joint_pos.torch, data.joint_vel.torch,
                                   env.action_manager.action, env.action_manager.prev_action), dim=1)
        before = state().clone()
        commands = reset.command
        timer = commands.time_left.clone()
        counter = commands.command_counter.clone()
        lags = {
            name: read_group_parameter(reset.robot.actuators, name, "delay", "delay_steps").clone()
            for name in reset.robot.cfg.actuators
        }
        candidates = []
        place = amp_rsi.place_reference

        def record(frame, pose, *args):
            root, correction, valid = place(frame, pose, *args)
            self.rejected += int((~valid).sum())
            if valid.any():
                candidates.append((root[valid], frame["joint_pos"][valid], frame["joint_vel"][valid],
                                   frame["root_quat"][valid], frame["foot_pos"][valid] - frame["root_pos"][valid, None],
                                   pose[valid]))
            return root, correction, valid

        with patch.object(amp_rsi, "place_reference", record), patch.object(
            amp_rsi, "restore_controls", wraps=amp_rsi.restore_controls
        ) as write:
            self.apply(env, ids)
        torch.testing.assert_close(commands.time_left, timer)
        torch.testing.assert_close(commands.command_counter, counter)
        for name, lag in lags.items():
            torch.testing.assert_close(read_group_parameter(reset.robot.actuators, name, "delay", "delay_steps"), lag)
            self.lags.update(lag.unique().tolist())
        unchanged = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        if candidates:
            write.assert_called_once()
            accepted = write.call_args.args[2]
            target_ids = ids[reset.stats.used_rsi[ids]]
            torch.testing.assert_close(accepted.sort().values, target_ids.sort().values)
            unchanged[accepted] = False
            self.pending = (accepted, *(torch.cat(group) for group in zip(*candidates)))
            self.rows += len(accepted)
            if self.calls == 1:
                self.first = len(accepted)
        else:
            write.assert_not_called()
        torch.testing.assert_close(state()[unchanged], before[unchanged], rtol=0, atol=0)

    def check(self, env):
        if self.pending is None:
            return
        ids, root, q, dq, orientation, feet, spawn = self.pending
        self.pending = None
        robot = self.reset.robot
        data = robot.data
        legs = self.reset.leg_ids
        wheels = self.reset.action_ids["joint_vel"]
        self._close("xy", root[:, :2], spawn[:, :2])
        self._close("position", data.root_link_pos_w.torch[ids], root[:, :3])
        rotation = data.root_link_quat_w.torch[ids]
        sign = (rotation * root[:, 3:7]).sum(-1, keepdim=True).sign()
        self._close("orientation", rotation * sign, root[:, 3:7])
        base = robot.body_names.index("base_link")
        self._close("linear", data.body_link_lin_vel_w.torch[ids, base], root[:, 7:10])
        lever = quat_apply(root[:, 3:7], data.body_com_pos_b.torch[ids, base])
        com = root[:, 7:10] + torch.cross(root[:, 10:], lever, dim=-1)
        self._close("com_velocity", data.root_com_lin_vel_w.torch[ids], com)
        self._close("angular", data.root_link_ang_vel_w.torch[ids], root[:, 10:])
        self._close("joint_pos", data.joint_pos.torch[ids][:, legs], q)
        self._close("joint_vel", data.joint_vel.torch[ids][:, legs], dq)
        self._close("leg_target", data.joint_pos_target.torch[ids][:, legs], q)
        zero = dq.new_zeros(len(ids), 2)
        self._close("wheel_velocity", data.joint_vel.torch[ids][:, wheels], zero)
        self._close("wheel_target", data.joint_vel_target.torch[ids][:, wheels], zero)
        actions = env.action_manager
        self._close("previous_action", actions.prev_action[ids], actions.action[ids])
        for name in actions.active_terms:
            term = actions.get_term(name)
            columns = self.reset.action_ids[name]
            default = data.default_joint_pos if name == "joint_pos" else data.default_joint_vel
            restored = term.raw_actions[ids] * term.cfg.scale + default.torch[ids][:, columns]
            self._close(name + "_controls", restored, term.processed_actions[ids])
        # The published support points are link origins in the reference world frame.
        bodies = [robot.body_names.index(name) for name in self.reset.data.foot_names]
        delta = quat_mul(yaw_quat(spawn[:, 3:]), quat_conjugate(yaw_quat(orientation)))
        predicted = root[:, None, :3] + quat_apply(delta[:, None], feet)
        self._close("foot_fk", data.body_link_pos_w.torch[ids][:, bodies], predicted, atol=2e-4)

    def counts(self):
        """Snapshot reset rows. A requested row may reject several candidates before succeeding."""
        total, requested, accepted = map(int, self.reset.stats.totals[:3].tolist())
        assert 0 <= accepted <= requested <= total
        return dict(resets=total, requests=requested, accepted=accepted, fallback=requested - accepted)

    def report(self):
        counts = self.counts()
        assert self.rows == counts["accepted"] > 0 and self.partial > 0 and self.pending is None
        assert min(self.lags) >= 0 and max(self.lags) <= 3
        return dict(**counts, first=self.first,
                    partial_batches=self.partial, rejected_candidates=self.rejected, max_abs=self.errors,
                    delay_steps=sorted(self.lags), manifest=self.reset.data.identity["manifest"])
