# SPDX-License-Identifier: BSD-3-Clause
"""Closed-loop velocity evaluation shared by the CLI and synthetic acceptance tests."""

import time
from pathlib import Path

import torch

from .commands import current_command, install_schedule
from .diagnostics import Diagnostics
from .native import open_environment
from .policy import load_policy
from .telemetry import Telemetry, finite, install_recorder, signals


def prepare(cfg, task, scenario):
    install_schedule(cfg, scenario["command_schedule"])
    install_recorder(cfg, task, scenario["scenario_overrides"])


def backend_name(raw):
    manager = raw.sim.backend_manager
    if type(manager).__name__ == "OvPhysxManager":
        return "ovphysx"
    if type(manager.backend.solver_ops).__name__ == "MJWarpSolver":
        return "newton_mjwarp"
    raise ValueError("unsupported physics backend")


@torch.inference_mode()
def rollout(env, runner, policy, scenario, index=0, *, before_step=None, artifact=None, corpus=None, limit=1e-5):
    raw = env.unwrapped
    physics = backend_name(raw)
    options = scenario["scenario_overrides"]
    diag = Diagnostics(env, runner, options)
    delay = None
    if signals.ROA_SENSOR_DELAY_OPTION in options:
        names = ["base_ang_vel", "projected_gravity", "velocity_commands", "joint_pos", "joint_vel", "actions"]
        if policy.frame_dim == 41:
            names.append("gait_phase")
        manager = raw.observation_manager
        if (manager.active_terms["policy"] != names or policy.history_length != 10
                or [d[0] for d in manager.group_obs_term_dim["policy"]] != [30, 30, 30, 100, 100, 100] + (
                    [20] if policy.frame_dim == 41 else [])):
            raise ValueError("unexpected ROA sensor layout")
        delay = signals.RoaSensorDelay(options[signals.ROA_SENSOR_DELAY_OPTION], raw.step_dt)
        diag.metadata["roa_diagnostics"]["frame_dim"] = policy.frame_dim
    log = Telemetry(raw, scenario, index)
    obs = env.get_observations()
    if artifact is not None:
        from .contracts import check_runtime
        from .parity import max_error

        if diag.mode and diag.mode not in {"estimated_velocity", "student"}:
            raise ValueError("privileged or intervention controllers require Native")
        check_runtime(artifact.contract, env, obs)
        diag.metadata["deployment"] = dict(kind=artifact.kind, artifact_sha256=artifact.sha256,
                                           device="cpu", reference_device=str(env.device), limit=limit,
                                           sample_count=scenario["duration_steps"] * raw.num_envs)
    start = raw.sim.get_physics_step_count()
    clock = time.monotonic()
    for step in range(scenario["duration_steps"]):
        finite(obs)
        command = raw.command_manager.get_command("base_velocity").clone()
        if not torch.equal(current_command(raw, obs), command):
            raise ValueError(f"stale policy command at step {step}")
        if before_step is not None:
            before_step(step, env, obs, command, log)
        inputs, snapshot = delay.advance(obs, step) if delay else (obs, {})
        action, values = diag.action(raw, policy, inputs)
        if action.shape != (raw.num_envs, env.num_actions) or not torch.isfinite(action).all():
            raise ValueError("invalid policy output")
        if corpus is not None and step < corpus.steps:
            corpus.add(inputs, action)
        if artifact is not None:
            reference = action
            action = artifact(inputs["policy"])
            error = max_error(reference, action, limit)
            values.update(native_action=reference, action_error=action - reference,
                          max_abs_action_error_all_envs=action.new_full((raw.num_envs,), error))
        obs, reward, dones, extras = env.step(action)
        done = dones.bool()
        log.add(step, command, action, {**values, **snapshot}, reward, done, extras,
                raw.scene["robot"].data.root_link_pos_w.torch)
        policy.reset(dones)
        if delay:
            delay.reset(done)
    finite(obs)
    steps = raw.sim.get_physics_step_count() - start
    if steps != raw.cfg.decimation * scenario["duration_steps"]:
        raise ValueError("physical step count mismatch")
    result, telemetry = log.report(type(runner).__name__, diag.metadata, time.monotonic() - clock)
    result.update(physics=physics, physics_steps=steps, physics_dt_s=raw.sim.get_physics_dt(),
                  control_steps=len(log.samples), runner=type(runner).__name__, algorithm=type(runner.alg).__name__)
    return result, telemetry


def record_rollout(env, runner, policy, scenario, path, offset, **kwargs):
    from .video import FollowVideo

    raw = env.unwrapped
    with FollowVideo(raw, path, offset, scenario["duration_steps"]) as video:
        result, telemetry = rollout(env, runner, policy, scenario, **kwargs)
    result["video"] = telemetry["video"] = video.metadata
    return result, telemetry


def evaluate(args, cfg, agent, plan, publisher, argv, identity, config):
    from algorithm_profiles import check_lw_identity
    from policy_evaluation_evidence import validate_lw_transition_data
    from .policy import check_configuration

    check_configuration(cfg, agent, identity, config, plan)
    deployment = {}
    if plan.export_inputs:
        from .artifacts import Artifact
        from .contracts import live_contract

        contract = live_contract(plan.task, cfg, agent)
        if contract != plan.export_inputs["tensor_contract"]:
            raise ValueError("scenario altered the selected deployment interface")
        artifact = Artifact(plan.artifact_kind, Path(plan.artifact["path"]).read_bytes(), plan.artifact["sha256"],
                            contract, plan.export_inputs["onnx_export_contract"])
        deployment = dict(artifact=artifact, limit=plan.export_inputs["parity_contract"]["max_abs_action_error"])
    prepare(cfg, args.task, plan.scenario_contract)
    video = plan.video_path is not None
    source = publisher.video_work_path if video else None
    with open_environment(args.task, cfg, agent, video=video) as (env, runner):
        if (type(runner).__name__, type(runner.alg).__name__) != check_lw_identity(identity):
            raise ValueError("constructed runner or algorithm mismatch")
        policy = load_policy(runner, Path(plan.checkpoint["path"]).read_bytes(), plan.checkpoint["sha256"], env.device)
        if video:
            result, telemetry = record_rollout(env, runner, policy, plan.scenario_contract, source,
                                               args.camera_offset, **deployment)
        else:
            result, telemetry = rollout(env, runner, policy, plan.scenario_contract, args.telemetry_env_index, **deployment)
    binding = dict(task=plan.task, run_id=plan.run_id, evaluation_id=plan.evaluation_id,
                   candidate_id=args.candidate_id, runner=identity["runner"])
    inputs = dict(checkpoint=plan.checkpoint, artifact=dict(kind=plan.artifact_kind, **plan.artifact),
                  run_identity=plan.run_identity, scenario=dict(contract=plan.scenario_contract, sha256=plan.scenario_sha256),
                  resource_mode=dict(training_overlap=args.allow_training_overlap, idle_gpu_required=args.require_idle_gpu,
                                     device=args.device, num_envs=args.num_envs, video_requested=video,
                                     telemetry_requested=True, telemetry_env_index=args.telemetry_env_index,
                                     telemetry_stride=1, follow_robot_camera=video))
    if video:
        inputs["resource_mode"]["camera_offset_m"] = args.camera_offset
    if plan.export_receipt:
        inputs["export_receipt"] = plan.export_receipt
    if plan.batch_id:
        binding["batch_id"] = plan.batch_id
        inputs.update(effective_config=plan.effective_config, scenario_evidence=plan.scenario_evidence)
    result.update(version=3 if plan.batch_id else 2, layout_version=2 if plan.batch_id else 1, status="completed",
                  run_id=plan.run_id, candidate_id=args.candidate_id, evaluation=binding, inputs=inputs,
                  artifact=plan.artifact_kind, scenario_id=args.scenario_id, duration_steps=args.duration_steps, seed=args.seed,
                  checkpoint_path=plan.checkpoint["path"], checkpoint_sha256=plan.checkpoint["sha256"],
                  artifact_path=plan.artifact["path"], artifact_sha256=plan.artifact["sha256"],
                  training_overlap=args.allow_training_overlap, scenario_sha256=plan.scenario_sha256,
                  run_identity_sha256=plan.run_identity["identity_sha256"], video_path=str(plan.video_path or ""),
                  telemetry_path=str(plan.telemetry_path), evaluator_argv=list(argv))
    telemetry.update(version=4 if plan.batch_id else 3, evaluation=binding, inputs=inputs)
    validate_lw_transition_data(result, telemetry, plan.scenario_contract)
    publisher.publish(result, telemetry=telemetry, video_source=source)
