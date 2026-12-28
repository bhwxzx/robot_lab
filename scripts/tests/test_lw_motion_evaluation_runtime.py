# SPDX-License-Identifier: Apache-2.0
"""Synthetic Native replay in a new migration evidence directory, without training records."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import warp as wp

wp.config.enable_backward = False

import torch
import yaml
from tensordict import TensorDict
from rsl_rl.models import MLPModel
from isaaclab.utils import to_dict
from isaaclab.utils.io.yaml import _Dumper

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reinforcement_learning/rsl_rl"))
from policy_evaluation_evidence import scenario_sha256, validate_motion_telemetry
from policy_evaluation_telemetry import MOTION_MODES
from evaluation.native import open_environment, replay_config
from evaluation.motion import prepare, rollout
from evaluation.policy import check_configuration, load_policy
from scripts.tests.test_lw_beyondmimic_cfg import BACKENDS, TASKS, resolve


def reference(path):
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def make_models(agent):
    torch.manual_seed(42)
    obs = TensorDict({"policy": torch.zeros(1, 590), "critic": torch.zeros(1, 146)}, batch_size=[1])
    state = {"iter": 0, "synthetic": True}
    for role, size in (("actor", 10), ("critic", 1)):
        cfg = getattr(agent, role).to_dict()
        assert cfg.pop("class_name") == "MLPModel"
        model = MLPModel(obs, agent.obs_groups, role, size, **cfg)
        state[role + "_state_dict"] = model.state_dict()
    return state


def fixture(folder, task, cfg, agent):
    path = folder / "model_0.pt"
    params = folder / "params"
    if not folder.exists():
        params.mkdir(parents=True, exist_ok=False)
        for name, part in (("env", cfg), ("agent", agent)):
            with (params / f"{name}.yaml").open("x") as out:
                yaml.dump(to_dict(part), out, Dumper=_Dumper, sort_keys=False)
        with path.open("xb") as out:
            torch.save(make_models(agent), out)
        with (folder / "fixture.json").open("x") as out:
            json.dump(dict(synthetic=True, task=task, files=[reference(p) for p in (path, *sorted(params.iterdir()))]), out)
    record = json.loads((folder / "fixture.json").read_text())
    assert record == dict(synthetic=True, task=task, files=[reference(p) for p in (path, *sorted(params.iterdir()))])
    config = dict(log_directory=str(folder), resolved_identity=dict(runner_class="OnPolicyRunner", algorithm_class="PPO"),
                  source_files={part: dict(content_utf8=(params / f"{name}.yaml").read_text())
                                for part, name in (("environment", "env"), ("agent", "agent"))})
    return reference(path), config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", required=True, choices=TASKS)
    parser.add_argument("--physics", required=True, choices=BACKENDS)
    parser.add_argument("--mode", required=True, choices=MOTION_MODES)
    parser.add_argument("--action", required=True, choices=("mean", "sample"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    output = args.output.resolve()
    output.mkdir(exist_ok=False)
    task, cfg, agent = resolve(args.kind, args.physics)
    checkpoint, config = fixture(output.parent / f"fixture-{args.kind}-{args.physics}", task, cfg, agent)
    opts = {"evaluation.motion_mode": args.mode, "evaluation.motion_action_mode": args.action,
            "evaluation.motion_physics_window": [0, 169],
            "evaluation.motion_sha256": reference(Path(cfg.commands.motion.motion_file))["sha256"]}
    scenario = dict(scenario_id=output.name, scenario_overrides=opts, command_schedule=[],
                    duration_steps=192, num_envs=1, seed=42)
    identity = dict(task=task, runner="OnPolicyRunner", algorithm="PPO", backend="rsl_rl",
                    training=dict(command=["synthetic"], hydra_overrides=["physics=" + args.physics]))
    plan = SimpleNamespace(task=task, checkpoint=checkpoint, scenario_contract=scenario)
    launch = SimpleNamespace(task=task, physics=args.physics, agent=None, device="cuda:0")
    cfg, agent, physics = replay_config(launch, [], scenario, identity, config)
    check_configuration(cfg, agent, identity, config, plan)
    prepare(cfg, scenario)
    torch.manual_seed(42)
    with open_environment(task, cfg, agent) as (env, runner):
        actor = load_policy(runner, Path(checkpoint["path"]).read_bytes(), checkpoint["sha256"], env.device)
        weights = {k: v.detach().clone() for k, v in actor.state_dict().items()}
        result, telemetry = rollout(env, runner, actor, scenario, checkpoint["sha256"])
        assert not runner.alg.optimizer.state and "omni.kit.app" not in sys.modules
        assert all(torch.equal(weights[k], v) for k, v in actor.state_dict().items())
        assert all(p.grad is None for p in actor.parameters())
    assert result["physics"] == physics and result["physics_steps"] == 768
    assert len(telemetry["physics_samples"]) == 768 and len(telemetry["samples"]) == 192
    binding = dict(synthetic=True, task=task, scenario_sha256=scenario_sha256(scenario))
    inputs = dict(checkpoint=checkpoint, scenario=dict(contract=scenario, sha256=scenario_sha256(scenario)),
                  resource_mode=dict(training_overlap=False, idle_gpu_required=True, video_requested=False,
                                     telemetry_stride=1, telemetry_env_index=0, num_envs=1))
    result.update(**binding, artifact="native", inputs=inputs, optimizer_steps=0)
    telemetry.update(**binding, inputs=inputs)
    with gzip.open(output / "telemetry.json.gz", "xt") as out:
        json.dump(telemetry, out, allow_nan=False, separators=(",", ":"))
    with gzip.open(output / "telemetry.json.gz", "rt") as source:
        validate_motion_telemetry(result, json.load(source), scenario)
    result["telemetry_file"] = reference(output / "telemetry.json.gz")
    with (output / "result.json").open("x") as out:
        json.dump(result, out, allow_nan=False, indent=2)
    print("RESULT", output.name, result["physics_steps"], result["telemetry_status"])


if __name__ == "__main__":
    main()
