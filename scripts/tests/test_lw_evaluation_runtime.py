# SPDX-License-Identifier: BSD-3-Clause
"""Synthetic Native acceptance only. Never emit training or policy-tuning records."""

import argparse
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys

import warp as wp

wp.config.enable_backward = False

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reinforcement_learning/rsl_rl"))
from policy_evaluation_evidence import validate_lw_transition_data, validate_scenario_contract, scenario_sha256
from evaluation.native import resolve_config, open_environment
from evaluation.policy import load_policy, policy_key
from evaluation.velocity import prepare, rollout
from scripts.tests.test_lw_evaluation_commands import schedule


def check_step(step, env, obs, command, log):
    raw = env.unwrapped
    expected = command.new_tensor(schedule()[step // 24]["command"])
    torch.testing.assert_close(command, expected.expand_as(command), rtol=0, atol=0)
    if "amp_command" in obs:
        torch.testing.assert_close(obs["amp_command"], command)
    if step in (12, 47):
        raw.episode_length_buf[::2] = env.max_episode_length - 1
    if step in (13, 48):
        assert log.previous_done[::2].all()
        assert (raw.episode_length_buf[::2] == 0).all()
        assert log.samples[-1]["done"] and "reset_root_position_w" in log.samples[-1]
        if raw.cfg.observations.policy.history_length:
            group = raw.cfg.observations.policy
            chunks = [obs["policy"]]
            if group.history_order == "term":
                sizes = [dim[0] for dim in raw.observation_manager.group_obs_term_dim["policy"]]
                chunks = obs["policy"].split(sizes, dim=1)
            for chunk in chunks:
                frames = chunk[::2].reshape(2, group.history_length, -1)
                torch.testing.assert_close(frames, frames[:, -1:].expand_as(frames))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--physics", required=True, choices=["ovphysx", "newton_mjwarp"])
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    task = args.task
    options = {}
    if "-Roa-" in task:
        options.update({"evaluation.roa_mode": "student", "evaluation.roa_sensor_delay_steps": 1})
    if "-Dwaq-" in task:
        options["evaluation.dwaq_mode"] = "estimated_velocity"
    scenario = validate_scenario_contract(dict(scenario_id="synthetic", duration_steps=96, seed=42, num_envs=4,
                                               command_schedule=schedule(), scenario_overrides=options))
    cfg, agent = resolve_config(task, scenario, physics=args.physics)
    prepare(cfg, task, scenario)
    with open_environment(task, cfg, agent) as (env, runner):
        assert getattr(env.unwrapped, "amp_rsi", None) is None
        assert getattr(runner.alg, "expert", None) is None
        policy = runner.get_inference_policy()
        key = policy_key(runner)
        state = {key + "_state_dict": policy.state_dict()}
        if hasattr(runner.alg, "contract"):
            state["amp_contract"] = runner.alg.contract
        if hasattr(policy, "use_velocity_estimation"):
            state["use_velocity_estimation"] = policy.use_velocity_estimation
        buf = io.BytesIO()
        torch.save(state, buf)
        payload = buf.getvalue()
        digest = hashlib.sha256(payload).hexdigest()
        initial = {k: v.clone() for k, v in policy.state_dict().items()}
        with torch.no_grad():
            next(policy.parameters()).zero_()
        policy = load_policy(runner, payload, digest, env.device)
        assert all(torch.equal(v, initial[k]) for k, v in policy.state_dict().items())
        result, telemetry = rollout(env, runner, policy, scenario, before_step=check_step)
        assert all(torch.equal(v, initial[k]) for k, v in policy.state_dict().items())
        assert all(p.grad is None for p in policy.parameters()) and not runner.alg.optimizer.state
        assert runner.current_learning_iteration == 0 and result["physics"] == args.physics
        assert result["physics_steps"] == 384 and result["timeouts"] >= 2
        assert getattr(runner.alg, "expert", None) is None
        binding = dict(task=task, synthetic=True, training=False, updates=0, checkpoint_sha256=digest,
                       policy_key=key, scenario_sha256=scenario_sha256(scenario), resource_mode={"telemetry_stride": 1})
        result["inputs"] = telemetry["inputs"] = binding
        validate_lw_transition_data(result, telemetry, scenario)
        receipt = dict(scenario=scenario, result=result, telemetry=telemetry)
        encoded = json.dumps(receipt, allow_nan=False, sort_keys=True).encode()
    with args.receipt.open("xb") as stream:
        stream.write(gzip.compress(encoded, mtime=0))
    saved = json.loads(gzip.decompress(args.receipt.read_bytes()))
    assert saved["result"]["inputs"] == saved["telemetry"]["inputs"] == binding
    validate_lw_transition_data(saved["result"], saved["telemetry"], saved["scenario"])
    print("PASS", json.dumps(dict(**binding, **{k: result[k] for k in (
        "runner", "algorithm", "physics", "physics_steps", "control_steps", "endings", "timeouts", "telemetry_status"
    )}), sort_keys=True))


if __name__ == "__main__":
    main()
