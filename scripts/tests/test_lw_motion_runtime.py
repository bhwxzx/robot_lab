# SPDX-License-Identifier: Apache-2.0
"""Single bounded, synthetic LW export, artifact rollout or video in migration evidence only."""

import argparse
import gzip
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


def write_json(path, data):
    with path.open("x") as stream:
        json.dump(data, stream, allow_nan=False, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--physics", required=True, choices=("ovphysx", "newton_mjwarp"))
    parser.add_argument("--kind", required=True, choices=("export", "native", "jit", "onnx"))
    parser.add_argument("--mode", choices=("nominal_start", "randomized_start", "randomized_phase"),
                        default="nominal_start")
    parser.add_argument("--pair", type=Path)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export = args.kind == "export"
    deploy = args.kind in ("jit", "onnx")
    if (not __debug__ or deploy != bool(args.pair) or (args.kind == "native" and not args.video)
            or (export and args.video) or ((export or args.video) and args.mode != "nominal_start")):
        parser.error("expected one inference-only migration case")
    out = args.output.resolve()
    if not out.is_relative_to(Path("logs/isaac_migration").resolve()) or not out.parent.name.startswith("phase8-3-"):
        parser.error("expected a phase 8.3 evidence path")
    if subprocess.check_output(["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader"],
                               text=True).strip():
        raise RuntimeError("GPU is busy")

    from scripts.tests.test_lw_motion_evaluation_runtime import reference
    from algorithm_profiles import require_lw_runtime

    require_lw_runtime()
    import torch
    from evaluation.artifacts import Artifact, digest
    from evaluation.contracts import live_contract, saved_contract
    from evaluation.export import encode_pair, sample_window
    from evaluation.motion import prepare, record_rollout, rollout
    from evaluation.motion_contracts import export_scenario
    from evaluation.native import open_environment, replay_config
    from evaluation.policy import check_configuration, load_policy
    from evaluation.velocity import backend_name
    from evaluation.video import parse_offset
    from onnx_export_contract import get_onnx_export_contract
    from policy_evaluation_evidence import scenario_sha256, validate_lw_video, validate_motion_telemetry

    out.mkdir(exist_ok=False)
    folder = args.fixture.resolve(strict=True)
    original = folder / "fixture.json"
    fixture = json.loads(original.read_bytes())
    task = fixture["task"]
    checkpoint = reference(folder / "model_0.pt")
    params = folder / "params"
    files = [checkpoint, *[reference(p) for p in sorted(params.iterdir())]]
    assert fixture == dict(synthetic=True, task=task, files=files)
    config = dict(log_directory=str(folder), resolved_identity=dict(runner_class="OnPolicyRunner", algorithm_class="PPO"),
                  source_files={part: dict(content_utf8=(params / f"{name}.yaml").read_text())
                                for part, name in (("environment", "env"), ("agent", "agent"))})
    identity = dict(task=task, runner="OnPolicyRunner", algorithm="PPO", backend="rsl_rl",
                    training=dict(command=["synthetic"], hydra_overrides=["physics=" + args.physics]))
    tensor = saved_contract(identity, config)
    window = dict(num_envs=1, seed=42, parity_steps=32, reset_step=16, max_abs_action_error=1e-5)
    profile = get_onnx_export_contract("static_batch_1_opset18")
    scenario = export_scenario(tensor, window)
    scenario["scenario_id"] = out.name
    if not export:
        scenario["duration_steps"] = 96 if args.video else 192
        scenario["scenario_overrides"].update({"evaluation.motion_mode": args.mode,
                                               "evaluation.motion_physics_window": [0, 169]})
    video = out / "video.mp4" if args.video else None
    plan = SimpleNamespace(task=task, checkpoint=checkpoint, scenario_contract=scenario, video_path=video)
    launch = SimpleNamespace(task=task, physics=args.physics, agent=None, device="cuda:0")
    cfg, agent, physics = replay_config(launch, [], scenario, identity, config)
    assert physics == args.physics
    check_configuration(cfg, agent, identity, config, plan)
    assert tensor == live_contract(task, cfg, agent)
    prepare(cfg, scenario, record=not export)
    scope = dict(synthetic=True, task=task, physics=physics, fixture=reference(original),
                 checkpoint=checkpoint, tensor_contract=tensor, onnx_export_contract=profile)
    deployment = {}
    artifact = checkpoint
    if deploy:
        pair = args.pair.resolve(strict=True)
        assert pair.parent.parent == out.parent and pair.name == "pair.json"
        data = json.loads(pair.read_bytes())
        assert data["scope"] == scope and data["optimizer_steps"] == 0 and data["window"] == window
        artifact = data["outputs"][args.kind]
        path = Path(artifact["path"])
        assert path.parent == pair.parent and reference(path) == artifact
        assert data["parity"][args.kind]["artifact_sha256"] == artifact["sha256"]
        deployment["artifact"] = Artifact(args.kind, path.read_bytes(), artifact["sha256"], tensor, profile)
        deployment["limit"] = window["max_abs_action_error"]
    torch.manual_seed(42)
    with open_environment(task, cfg, agent, video=args.video) as (env, runner):
        assert backend_name(env.unwrapped) == physics
        assert (type(runner).__name__, type(runner.alg).__name__) == ("OnPolicyRunner", "PPO")
        actor = load_policy(runner, Path(checkpoint["path"]).read_bytes(), checkpoint["sha256"], env.device)
        weights = {k: v.detach().clone() for k, v in actor.state_dict().items()}
        start = env.unwrapped.sim.get_physics_step_count()
        if export:
            corpus = sample_window(env, actor, tensor, window)
            assert env.unwrapped.sim.get_physics_step_count() - start == 4 * (window["parity_steps"] - 2)
            payloads, graph = encode_pair(actor, tensor, profile)
            outputs, models = {}, {}
            for kind, payload in payloads.items():
                path = out / ("policy.pt" if kind == "jit" else "policy.onnx")
                with path.open("xb") as stream:
                    stream.write(payload)
                outputs[kind] = reference(path)
                models[kind] = Artifact(kind, path.read_bytes(), digest(payload), tensor, profile)
            parity = corpus.compare(actor, models)
            assert [r["step"] for r in parity["boundaries"]] == [0, 15, 16, 31]
            assert graph["input_shape"] == [1, 590] and graph["output_shape"] == [1, 10]
        else:
            call = (env, runner, actor, scenario, checkpoint["sha256"])
            if args.video:
                result, telemetry = record_rollout(*call, video, parse_offset(None), **deployment)
            else:
                result, telemetry = rollout(*call, **deployment)
            assert result["physics"] == physics and result["physics_steps"] == 4 * scenario["duration_steps"]
            assert len(telemetry["physics_samples"]) == result["physics_steps"]
            assert len(telemetry["samples"]) == scenario["duration_steps"]
        assert not runner.alg.optimizer.state and "omni.kit.app" not in sys.modules
        assert all(torch.equal(weights[k], v) for k, v in actor.state_dict().items())
        assert all(p.grad is None for p in actor.parameters())
    if export:
        write_json(out / "pair.json", dict(scope=scope, window=window, scenario=scenario, parity=parity,
                                           onnx_export=graph, outputs=outputs, optimizer_steps=0))
        print("PAIR", task, physics, parity["jit"]["max_abs_action_error"], parity["onnx"]["max_abs_action_error"])
        return
    binding = dict(synthetic=True, task=task, scenario_sha256=scenario_sha256(scenario))
    resources = dict(training_overlap=False, idle_gpu_required=True, device=launch.device, video_requested=args.video,
                     follow_robot_camera=args.video, telemetry_requested=True, telemetry_stride=1,
                     telemetry_env_index=0, num_envs=1)
    inputs = dict(checkpoint=checkpoint, artifact=dict(kind=args.kind, **artifact), fixture=reference(original),
                  scenario=dict(contract=scenario, sha256=scenario_sha256(scenario)), resource_mode=resources)
    if deploy:
        inputs["synthetic_pair"] = reference(pair)
    if args.video:
        resources["camera_offset_m"] = parse_offset(None)
    result.update(**binding, artifact=args.kind, inputs=inputs, optimizer_steps=0, video_path=str(video or ""))
    telemetry.update(**binding, inputs=inputs)
    path = out / "telemetry.json.gz"
    with gzip.open(path, "xt") as stream:
        json.dump(telemetry, stream, allow_nan=False, separators=(",", ":"))
    result["outputs"] = dict(telemetry=reference(path), video=reference(video) if args.video else None)
    with gzip.open(path, "rt") as stream:
        data = json.load(stream)
    validate_motion_telemetry(result, data, scenario)
    validate_lw_video(result, data, scenario)
    write_json(out / "result.json", result)
    print("RESULT", out.name, result["physics_steps"], result["telemetry_status"],
          result["metrics"].get("max_abs_action_error"), [r["step"] for r in data["samples"] if r["done"]])


if __name__ == "__main__":
    main()
