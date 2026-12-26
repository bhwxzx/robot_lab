# SPDX-License-Identifier: BSD-3-Clause
"""Run one synthetic LW camera trial. No training, saved policy or training-history records."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

TASKS = ("RobotLab-Isaac-Velocity-Flat-LW-leg-Amp-Roa-v0", "RobotLab-Isaac-Velocity-Rough-LW-wheel-Roa-v0")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--physics", required=True, choices=("ovphysx", "newton_mjwarp"))
    parser.add_argument("--kind", required=True, choices=("native", "jit", "onnx"))
    parser.add_argument("--control", action="store_true", help="Matched Native trial without rendering")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.control and args.kind != "native":
        parser.error("use Native for video-off controls")
    if subprocess.check_output(["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader"],
                               text=True).strip():
        raise RuntimeError("GPU is busy")
    args.out.mkdir(exist_ok=False)
    movie = (args.out / "video.mp4").resolve()

    from scripts.tests.test_lw_export_runtime import schedule, snapshot
    import torch
    from algorithm_profiles import lw_classes, require_lw_runtime
    from evaluation.artifacts import Artifact, digest
    from evaluation.contracts import live_contract
    from evaluation.export import encode_pair
    from evaluation.native import open_environment, resolve_config
    from evaluation.policy import load_policy, policy_key
    from evaluation.velocity import prepare, record_rollout, rollout
    from evaluation.video import parse_offset
    from onnx_export_contract import get_onnx_export_contract, STATIC_BATCH_1_OPSET18
    from policy_evaluation_evidence import (
        scenario_sha256, validate_lw_transition_data, validate_lw_video, validate_scenario_contract,
    )

    require_lw_runtime()
    scenario = validate_scenario_contract(dict(scenario_id="synthetic-video", duration_steps=96, seed=42, num_envs=1,
                                               command_schedule=schedule(), scenario_overrides={}))
    cfg, agent = resolve_config(args.task, scenario, physics=args.physics)
    contract = live_contract(args.task, cfg, agent)
    prepare(cfg, args.task, scenario)
    observations = []
    targets = []

    def check_step(step, env, obs, command, log):
        raw = env.unwrapped
        expected = command.new_tensor(schedule()[step // 24]["command"])
        torch.testing.assert_close(command, expected.expand_as(command), rtol=0, atol=0)
        observations.append(obs["policy"][0].tolist())
        if not args.control and step:
            targets.append(list(raw.sim.visualizers[0].cfg.lookat))
        if step == 47:
            # Force a single time limit in the fixture, without adding a step or reset.
            raw.episode_length_buf[:] = env.max_episode_length - 1
        if step == 48:
            assert log.previous_done.all() and (raw.episode_length_buf == 0).all()
            assert log.samples[-1]["timeout"] and "reset_root_position_w" in log.samples[-1]

    offset = parse_offset(None)
    with open_environment(args.task, cfg, agent, video=not args.control) as (env, runner):
        assert (type(runner).__name__, type(runner.alg).__name__) == lw_classes(args.task)
        assert getattr(env.unwrapped, "amp_rsi", None) is None and getattr(runner.alg, "expert", None) is None
        checkpoint = snapshot(runner, contract)
        policy = load_policy(runner, checkpoint, digest(checkpoint), env.device)
        initial = {k: t.clone() for k, t in policy.state_dict().items()}
        fingerprint = hashlib.sha256()
        for key, value in sorted(initial.items()):
            fingerprint.update(key.encode())
            fingerprint.update(value.cpu().numpy().tobytes())
        kwargs = dict(before_step=check_step)
        artifact_sha = digest(checkpoint)
        if args.kind != "native":
            profile = get_onnx_export_contract(STATIC_BATCH_1_OPSET18)
            payloads, _ = encode_pair(policy, contract, profile)
            artifact_sha = digest(payloads[args.kind])
            kwargs["artifact"] = Artifact(args.kind, payloads[args.kind], artifact_sha, contract, profile)
        if args.control:
            assert not env.unwrapped.sim.visualizers
            result, data = rollout(env, runner, policy, scenario, **kwargs)
        else:
            result, data = record_rollout(env, runner, policy, scenario, movie, offset, **kwargs)
            targets.append(list(env.unwrapped.sim.visualizers[0].cfg.lookat))
            assert targets == [row["root_position_w"] for row in data["samples"]]
        assert all(torch.equal(v, initial[k]) for k, v in policy.state_dict().items())
        assert all(p.grad is None for p in policy.parameters()) and not runner.alg.optimizer.state
        assert runner.current_learning_iteration == 0 and result["physics"] == args.physics
        assert result["physics_steps"] == 384 and result["termination_counts"]["time_out"] == 1
        assert "omni.kit.app" not in sys.modules
        mode = dict(training_overlap=False, idle_gpu_required=True, device=str(env.device), num_envs=1,
                    video_requested=not args.control, follow_robot_camera=not args.control, telemetry_requested=True,
                    telemetry_env_index=0, telemetry_stride=1)
        if not args.control:
            mode["camera_offset_m"] = offset
        inputs = dict(task=args.task, synthetic=True, training=False, updates=0, policy_key=policy_key(runner),
                      checkpoint_sha256=digest(checkpoint), state_sha256=fingerprint.hexdigest(),
                      scenario_sha256=scenario_sha256(scenario), artifact=dict(kind=args.kind, sha256=artifact_sha),
                      resource_mode=mode)
    data.update(inputs=inputs, policy_inputs=observations, camera_targets=targets)
    encoded = gzip.compress(json.dumps(data, sort_keys=True, allow_nan=False).encode(), mtime=0)
    path = args.out / "telemetry.json.gz"
    with path.open("xb") as stream:
        stream.write(encoded)
    assert movie.exists() != args.control
    video_ref = None if args.control else dict(path=str(movie), sha256=digest(movie.read_bytes()))
    result.update(inputs=inputs, artifact=args.kind, scenario=scenario, video_path="" if args.control else str(movie),
                  outputs=dict(video=video_ref, telemetry=dict(path=str(path.resolve()), sha256=digest(encoded))))
    restored = json.loads(gzip.decompress(path.read_bytes()))
    assert restored == data
    validate_lw_transition_data(result, restored, scenario)
    validate_lw_video(result, restored, scenario)
    with (args.out / "result.json").open("x") as stream:
        json.dump(result, stream, sort_keys=True, allow_nan=False, indent=2)
    print("PASS", args.task, args.physics, args.kind, "control" if args.control else result["video"],
          result["metrics"].get("max_abs_action_error"), flush=True)


if __name__ == "__main__":
    main()
