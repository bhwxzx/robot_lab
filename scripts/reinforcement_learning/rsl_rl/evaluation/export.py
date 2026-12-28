# SPDX-License-Identifier: BSD-3-Clause
"""Kit-free export using the actual RSL-RL inference modules."""

import io

import torch

from .artifacts import Artifact, digest
from .contracts import check_runtime


def encode_pair(policy, contract, profile):
    from onnx_export_contract import export_onnx_bytes

    if policy.training or getattr(policy, "is_recurrent", False):
        raise ValueError("LW export requires a stateless evaluation policy")
    buffer = io.BytesIO()
    torch.jit.save(torch.jit.script(policy.as_jit().cpu().eval()), buffer)
    model = policy.as_onnx().cpu().eval()
    x, = model.get_dummy_inputs()
    if x.shape != (1, contract["input_width"]):
        raise ValueError("exporter input disagrees with observation contract")
    data, graph = export_onnx_bytes(model, x, contract=profile)
    return {"jit": buffer.getvalue(), "onnx": data}, graph


def load_pair(payloads, contract, profile):
    return {kind: Artifact(kind, data, digest(data), contract, profile) for kind, data in payloads.items()}


@torch.inference_mode()
def sample_window(env, policy, contract, window):
    from .parity import Corpus

    corpus = Corpus(window["parity_steps"], window["reset_step"], env.num_envs, window["max_abs_action_error"])
    obs = env.get_observations()
    check_runtime(contract, env, obs)
    tracking = "motion_file" in contract
    if tracking:
        from .motion_telemetry import check_history, history_contract

        cmd = env.unwrapped.command_manager.get_term("motion")
        if cmd.motion.sha256 != contract["motion_file"]["sha256"]:
            raise ValueError("export reference changed")
        history = history_contract(env.unwrapped, obs)
        reset = True
    for step in range(corpus.steps):
        if step == corpus.reset_step:
            obs, _ = env.reset()
            policy.reset(torch.ones(env.num_envs, device=env.device, dtype=torch.bool))
        if tracking:
            check_history(obs, cmd, history, step - 1, reset or step == corpus.reset_step)
        action = policy(obs)
        corpus.add(obs, action)
        if step + 1 not in (corpus.reset_step, corpus.steps):
            obs, _, dones, _ = env.step(action)
            policy.reset(dones)
            if tracking:
                reset = bool(dones[0])
    return corpus


def export_selected(args, overrides, plan, publisher):
    from pathlib import Path

    from algorithm_profiles import check_lw_identity, lw_motion_task
    from evidence_provenance import (capture_evaluator_source, evaluator_paths, read_reference,
                                     run_root, validate_evaluator_source)
    from .contracts import live_contract
    from .native import open_environment, replay_config
    from .policy import check_configuration, load_policy
    from .velocity import backend_name

    selection = plan.selection_receipt
    identity = selection["run_identity"]["document"]
    config = read_reference({k: selection["effective_config"][k] for k in ("path", "sha256")})
    window = plan.parity_contract
    scenario = dict(seed=window["seed"], num_envs=window["num_envs"], scenario_overrides={})
    motion = lw_motion_task(plan.task)
    if motion:
        from .motion_contracts import export_scenario

        scenario = export_scenario(plan.tensor_contract, window)
    cfg, agent, physics = replay_config(args, overrides, scenario, identity, config)
    check_configuration(cfg, agent, identity, config, plan)
    tensor = live_contract(plan.task, cfg, agent)
    if tensor != plan.tensor_contract:
        raise ValueError("live deployment contract differs from the selected checkpoint")
    paths = evaluator_paths(native_lw=True, deployment=True, motion=motion)
    source = capture_evaluator_source(run_root(identity), plan.repo_root, [plan.repo_root / p for p in paths])
    profile = plan.onnx_export_contract
    if motion:
        from .motion import prepare

        prepare(cfg, scenario, record=False)
    with open_environment(plan.task, cfg, agent) as (env, runner):
        if ((type(runner).__name__, type(runner.alg).__name__) != check_lw_identity(identity)
                or backend_name(env.unwrapped) != physics):
            raise ValueError("unexpected export runner, algorithm or physics")
        policy = load_policy(runner, Path(plan.checkpoint["path"]).read_bytes(), plan.checkpoint["sha256"], env.device)
        corpus = sample_window(env, policy, tensor, window)
        payloads, graph = encode_pair(policy, tensor, profile)
        artifacts = {}
        for kind, path in (("jit", publisher.jit_work_path), ("onnx", publisher.onnx_work_path)):
            with path.open("xb") as stream:
                stream.write(payloads[kind])
            artifacts[kind] = Artifact(kind, path.read_bytes(), digest(payloads[kind]), tensor, profile)
        parity = corpus.compare(policy, artifacts)
    validate_evaluator_source(identity, source, live=True, deployment=True)
    inputs = dict(checkpoint=plan.checkpoint, run_identity=selection["run_identity"],
                  effective_config=selection["effective_config"], tensor_contract=tensor,
                  checkpoint_selection={k: plan.selection_reference[k] for k in ("path", "sha256", "selection_id")},
                  export_source=source, onnx_export_contract=profile, parity_contract=window)
    export = dict(task=plan.task, run_id=plan.run_id, export_id=plan.export_id, physics=physics,
                  checkpoint_id=plan.checkpoint["checkpoint_id"], runner=identity["runner"],
                  algorithm=identity["algorithm"])
    return publisher.publish(dict(version=6 if motion else 5, status="completed", export=export, inputs=inputs,
                                  onnx_export=graph, parity=parity))
