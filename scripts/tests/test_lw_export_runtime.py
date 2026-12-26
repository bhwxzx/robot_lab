# SPDX-License-Identifier: BSD-3-Clause
"""Synthetic artifact-driven LW trials. No model or training provenance is published."""

import argparse
import gzip
import io
import json
from pathlib import Path
import sys

import warp as wp

wp.config.enable_backward = False

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reinforcement_learning/rsl_rl"))
from policy_evaluation_evidence import scenario_sha256, validate_lw_transition_data, validate_scenario_contract
from algorithm_profiles import lw_classes, require_lw_runtime
from evaluation.artifacts import digest
from evaluation.contracts import live_contract
from evaluation.export import encode_pair, load_pair
from evaluation.native import open_environment, resolve_config
from evaluation.parity import Corpus
from evaluation.policy import load_policy, policy_key
from evaluation.velocity import prepare, rollout
from onnx_export_contract import get_onnx_export_contract, STATIC_BATCH_1_OPSET18
from scripts.tests.test_lw_evaluation_commands import schedule


def check_step(step, env, obs, command, log):
    raw = env.unwrapped
    expected = command.new_tensor(schedule()[step // 24]["command"])
    torch.testing.assert_close(command, expected.expand_as(command), rtol=0, atol=0)
    if "amp_command" in obs:
        torch.testing.assert_close(obs["amp_command"], command)
    if step in (15, 47):
        raw.episode_length_buf[::2] = env.max_episode_length - 1
    if step in (16, 48):
        assert log.previous_done[::2].all() and (raw.episode_length_buf[::2] == 0).all()
        assert log.samples[-1]["done"] and "reset_root_position_w" in log.samples[-1]
        group = raw.cfg.observations.policy
        if group.history_length:
            chunks = [obs["policy"]]
            if group.history_order == "term":
                sizes = [d[0] for d in raw.observation_manager.group_obs_term_dim["policy"]]
                chunks = obs["policy"].split(sizes, dim=1)
            for chunk in chunks:
                frames = chunk[::2].reshape(2, group.history_length, -1)
                torch.testing.assert_close(frames, frames[:, -1:].expand_as(frames))


# Fixed synthetic embedded normalization for unscaled privileged channels.
# The training checkpoint loader and both exporters see exactly the same buffers.
TEACHER_STD = dict(robot_joint_torque=100, robot_joint_acc=1000, robot_joint_stiffness=100,
                   robot_joint_damping=10, feet_contact_force=500, robot_pos=10, robot_vel=10)


def snapshot(runner, contract):
    model = runner.get_inference_policy()
    weights = model.state_dict()
    if contract["requires_privileged_observations"]:
        values = [TEACHER_STD.get(t["name"], 1) for t in contract["observation_terms"] for _ in range(t["width"])]
        std = weights["obs_normalizer._std"].new_tensor([values])
        weights["obs_normalizer._std"] = std
        weights["obs_normalizer._var"] = std.square()
    state = {policy_key(runner) + "_state_dict": weights}
    if hasattr(runner.alg, "contract"):
        state["amp_contract"] = runner.alg.contract
    if hasattr(model, "use_velocity_estimation"):
        state["use_velocity_estimation"] = model.use_velocity_estimation
    data = io.BytesIO()
    torch.save(state, data)
    return data.getvalue()


@torch.inference_mode()
def teacher_diagnostic(policy, corpus, contract):
    """Measure the unit-variance initialization on the same frames without driving physics."""
    from copy import deepcopy
    from tensordict import TensorDict

    unit = deepcopy(policy)
    unit.obs_normalizer._std.fill_(1)
    unit.obs_normalizer._var.fill_(1)
    host = deepcopy(unit).cpu()
    jit = torch.jit.script(host.as_jit().eval())
    device = next(unit.parameters()).device
    peaks = {"device_cpu": 0., "cpu_jit": 0.}
    for x, _ in corpus.rows:
        data = TensorDict({"policy": x}, batch_size=[len(x)])
        gpu, cpu = unit(data.to(device)).cpu(), host(data)
        peaks["device_cpu"] = max(peaks["device_cpu"], float((gpu - cpu).abs().max()))
        peaks["cpu_jit"] = max(peaks["cpu_jit"], float((cpu - jit(x)).abs().max()))
    terms = contract["observation_terms"]
    chunks = torch.cat([x for x, _ in corpus.rows]).split([t["width"] for t in terms], dim=1)
    return dict(unit_std_max_error=peaks, sample_count=corpus.steps*corpus.num_envs,
                input_peaks={t["name"]: float(v.abs().max()) for t, v in zip(terms, chunks, strict=True)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--physics", required=True, choices=["ovphysx", "newton_mjwarp"])
    parser.add_argument("--jit", type=Path)
    parser.add_argument("--onnx", type=Path)
    args = parser.parse_args()
    paths = {kind: getattr(args, kind) for kind in ("jit", "onnx") if getattr(args, kind)}
    if not paths or len(set(paths.values())) != len(paths) or any(p.exists() for p in paths.values()):
        parser.error("provide fresh, distinct synthetic receipt paths")
    require_lw_runtime()
    scenario = validate_scenario_contract(dict(scenario_id="synthetic", duration_steps=96, seed=42, num_envs=4,
                                               command_schedule=schedule(), scenario_overrides={}))
    profile = get_onnx_export_contract(STATIC_BATCH_1_OPSET18)
    checkpoint = None
    for kind, path in paths.items():
        cfg, agent = resolve_config(args.task, scenario, physics=args.physics)
        contract = live_contract(args.task, cfg, agent)
        prepare(cfg, args.task, scenario)
        with open_environment(args.task, cfg, agent) as (env, runner):
            assert (type(runner).__name__, type(runner.alg).__name__) == lw_classes(args.task)
            assert getattr(env.unwrapped, "amp_rsi", None) is None and getattr(runner.alg, "expert", None) is None
            if checkpoint is None:
                checkpoint = snapshot(runner, contract)
                policy = load_policy(runner, checkpoint, digest(checkpoint), env.device)
                payloads, graph = encode_pair(policy, contract, profile)
            policy = load_policy(runner, checkpoint, digest(checkpoint), env.device)
            initial = {k: t.clone() for k, t in policy.state_dict().items()}
            artifacts = load_pair(payloads, contract, profile)
            corpus = Corpus(32, 16, 4)
            result, telemetry = rollout(env, runner, policy, scenario, artifact=artifacts[kind],
                                        corpus=corpus, before_step=check_step)
            parity = corpus.compare(policy, artifacts)
            assert all(torch.equal(v, initial[k]) for k, v in policy.state_dict().items())
            assert all(p.grad is None for p in policy.parameters()) and not runner.alg.optimizer.state
            assert runner.current_learning_iteration == 0 and result["physics"] == args.physics
            assert result["physics_steps"] == 384 and result["termination_counts"]["time_out"] == 4
            binding = dict(task=args.task, synthetic=True, training=False, updates=0, policy_key=policy_key(runner),
                           checkpoint_sha256=digest(checkpoint), scenario_sha256=scenario_sha256(scenario),
                           artifact=dict(kind=kind, sha256=artifacts[kind].sha256), resource_mode={"telemetry_stride": 1})
            if contract["requires_privileged_observations"]:
                binding["synthetic_normalizer_std"] = TEACHER_STD
            result["inputs"] = telemetry["inputs"] = binding
            result["artifact"] = kind
            validate_lw_transition_data(result, telemetry, scenario)
            receipt = dict(result=result, telemetry=telemetry, scenario=scenario, parity=parity,
                           tensor_contract=contract, onnx_export=graph)
            if contract["requires_privileged_observations"]:
                receipt["teacher_diagnostic"] = teacher_diagnostic(policy, corpus, contract)
            encoded = json.dumps(receipt, sort_keys=True, allow_nan=False).encode()
        with path.open("xb") as stream:
            stream.write(gzip.compress(encoded, mtime=0))
        saved = json.loads(gzip.decompress(path.read_bytes()))
        assert receipt == saved
        validate_lw_transition_data(saved["result"], saved["telemetry"], saved["scenario"])
        print("PASS", json.dumps(dict(**binding, physics=args.physics, control_steps=result["control_steps"],
                                     physics_steps=result["physics_steps"], timeouts=result["timeouts"],
                                     max_error=result["metrics"]["max_abs_action_error"])), flush=True)


if __name__ == "__main__":
    main()
