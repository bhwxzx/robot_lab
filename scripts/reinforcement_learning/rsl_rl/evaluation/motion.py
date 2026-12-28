# SPDX-License-Identifier: Apache-2.0
"""One-env LW BeyondMimic policy evaluation using RSL-RL 6 and native Isaac Lab."""

from contextlib import contextmanager
import hashlib
from pathlib import Path
import time

import torch

from .motion_telemetry import CONTACTS, check_history, history_contract, install, signals, summarize, vector
from .native import open_environment
from .policy import check_configuration, load_policy, motion_distribution
from .telemetry import finite
from .velocity import backend_name

check_motion_scenario = signals.check_motion_scenario


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(cfg, scenario, *, record=True):
    check_motion_scenario(scenario)
    opts = scenario["scenario_overrides"]
    mode = opts["evaluation.motion_mode"]
    motion = cfg.commands.motion
    if (not motion.lw_motion or not motion.initialize_reset_targets or cfg.decimation != 4
            or cfg.sim.dt != 0.005 or cfg.scene.num_envs != 1):
        raise ValueError("expected a 50 Hz native LW tracking task")
    path = Path(motion.motion_file).resolve(strict=True)
    if digest(path) != opts["evaluation.motion_sha256"]:
        raise ValueError("reference motion hash mismatch")
    motion.fixed_start = mode != "randomized_phase"
    motion.sampling_diagnostics_dir = None
    if mode == "nominal_start":
        cfg.observations.policy.enable_corruption = False
        motion.pose_range = {}
        motion.velocity_range = {}
        motion.joint_position_range = (0.0, 0.0)
        for name in ("physics_material", "add_joint_default_pos", "base_com", "push_robot",
                     "randomize_rigid_body_mass_base", "randomize_rigid_body_mass_others", "randomize_actuator_gains"):
            setattr(cfg.events, name, None)
        cfg.events.randomize_actuator_delays.params["strategy"] = "off"
    if record:
        install(cfg, opts.get("evaluation.motion_physics_window"))
    cfg.validate()


def action(actor, obs, mode):
    if mode == "mean":
        mean = selected = actor(obs)
    elif mode == "sample":
        selected = actor(obs, stochastic_output=True)
        mean = actor.output_mean
    else:
        raise ValueError("unsupported Gaussian action mode")
    if selected.shape != (1, 10) or not torch.isfinite(selected).all() or not torch.isfinite(mean).all():
        raise ValueError("invalid LW policy output")
    return selected, mean


@contextmanager
def individual_physics_steps(raw, window):
    """Keep 4 x 5 ms but expose each tick to the native recorder and scene sensors."""
    manager = raw.sim.backend_manager
    if window is None or not manager.handles_decimation():
        yield
        return
    # In 3.1 the Newton actuator-only path can fuse all four ticks even when
    # records_physics_steps prevents capture of the action manager. Resolve the
    # env's once-only dispatch before temporarily handing the loop back to it.
    if raw._physics_handles_actions is None:
        raw._handle_physics_actions()
    if raw._physics_handles_actions or backend_name(raw) != "newton_mjwarp":
        raise RuntimeError("unsupported fused motion recorder backend")
    fused = raw._physics_handles_decimation
    manager.set_decimation(1)
    try:
        raw._physics_handles_decimation = False
        yield
    finally:
        manager.set_decimation(raw.cfg.decimation)
        raw._physics_handles_decimation = fused


@torch.inference_mode()
def rollout(env, runner, actor, scenario, checkpoint_sha256, *, artifact=None, limit=1e-5):
    with individual_physics_steps(env.unwrapped, scenario["scenario_overrides"].get("evaluation.motion_physics_window")):
        return _rollout(env, runner, actor, scenario, checkpoint_sha256, artifact, limit)


def _rollout(env, runner, actor, scenario, checkpoint_sha256, artifact, limit):
    raw = env.unwrapped
    opts = scenario["scenario_overrides"]
    window = opts.get("evaluation.motion_physics_window")
    mode = opts.get("evaluation.motion_action_mode", "mean")
    recorder = raw.recorder_manager.get_term("tracking")
    recorder.bind(window)
    cmd = recorder.motion
    path = Path(cmd.cfg.motion_file).resolve(strict=True)
    manifest = path.with_name("conversion_manifest.json")
    if (cmd.motion.sha256 != opts["evaluation.motion_sha256"] or cmd.motion.time_step_total != 170
            or cmd.motion.fps != 50 or raw.step_dt != 0.02 or actor.training):
        raise ValueError("invalid LW reference or inference state")
    obs = env.get_observations()
    history = history_contract(raw, obs)
    check_history(obs, cmd, history, -1, True)
    sampling = dict(mode=mode, distribution="Normal", std_source="checkpoint",
                    checkpoint_sha256=checkpoint_sha256, **motion_distribution(actor))
    diagnostic = dict(
        native_format=1, mode=opts["evaluation.motion_mode"], sampling_phase="post_physics_pre_reset",
        motion_file=dict(path=str(path), sha256=cmd.motion.sha256),
        conversion_manifest=dict(path=str(manifest), sha256=digest(manifest)),
        frame_count=cmd.motion.time_step_total, fps=float(cmd.motion.fps), body_names=list(cmd.cfg.body_names),
        contact_body_names=CONTACTS, contact_force_semantics="net normal force in world coordinates, N",
        environment_origin=vector(raw.scene.env_origins[0]), action_sampling=sampling, observation_history=history,
        action_clip=env.clip_actions, joint_position_scale=0.25, wheel_velocity_scale=1.0,
    )
    if window is not None:
        diagnostic["physics_window"] = dict(
            frame_range_inclusive=window, physics_dt_seconds=raw.physics_dt, decimation=raw.cfg.decimation,
            sampling_phase="after_scene_update_before_reset", wheel_body_names=CONTACTS[-2:],
            velocity_semantics="wheel link origin in world coordinates, m/s",
        )
    if artifact is not None:
        from .contracts import check_runtime
        from .parity import max_error

        check_runtime(artifact.contract, env, obs)
        if (mode != "mean" or any(artifact.contract[k] != diagnostic[k]
                                  for k in ("motion_file", "conversion_manifest", "body_names", "fps", "frame_count"))):
            raise ValueError("motion deployment requires the selected reference and mean actions")
    samples, physics = [], []
    start_frame, episode = int(cmd.time_steps[0]), 0
    start = raw.sim.get_physics_step_count()
    clock = time.monotonic()
    for step in range(scenario["duration_steps"]):
        finite(obs)
        actor_input = vector(obs["policy"])
        selected, mean = action(actor, obs, mode)
        if mode == "sample" and vector(actor.output_std) != sampling["action_std"]:
            raise RuntimeError("effective policy standard deviation changed")
        if artifact is not None:
            selected = artifact(obs["policy"])
            peak = max_error(mean, selected, limit)
        recorder.begin(step, episode, start_frame)
        obs, reward, dones, extras = env.step(selected)
        actor.reset(dones)
        if raw.sim.get_physics_step_count() - start != 4 * (step + 1):
            raise RuntimeError("unexpected physics steps per control transition")
        row = recorder.row
        if (not row or row["step"] != step or row["done"] != bool(dones[0])
                or row["reward"] != float(reward[0])
                or bool(extras["time_outs"][0]) != (row["timeout"] and not bool(raw.reset_terminated[0]))):
            raise RuntimeError("missing or inconsistent pre-reset transition")
        row.update(actor_input=actor_input, mean_action=vector(mean), policy_action=vector(selected),
                   action_std=sampling["action_std"])
        if artifact is not None:
            row.update(native_action=vector(mean), action_error=vector(selected - mean),
                       max_abs_action_error_all_envs=peak)
        samples.append(row)
        physics.extend(recorder.substeps)
        check_history(obs, cmd, history, step, row["done"])
        if row["done"]:
            episode += 1
            start_frame = int(cmd.time_steps[0])
    finite(obs)
    steps = raw.sim.get_physics_step_count() - start
    if steps != len(samples) * 4 or digest(path) != cmd.motion.sha256 or digest(manifest) != diagnostic["conversion_manifest"]["sha256"]:
        raise ValueError("physical step count mismatch or reference changed during evaluation")
    result, telemetry = summarize(samples, physics, diagnostic, recorder.limits, time.monotonic() - clock)
    result.update(physics=backend_name(raw), physics_steps=steps, physics_dt_s=raw.physics_dt,
                  control_steps=len(samples), runner=type(runner).__name__, algorithm=type(runner.alg).__name__)
    if artifact is not None:
        result["deployment"] = telemetry["deployment"] = dict(
            kind=artifact.kind, artifact_sha256=artifact.sha256, limit=limit, device="cpu",
            reference_device=str(env.device), sample_count=len(samples))
    return result, telemetry


def record_rollout(env, runner, actor, scenario, checkpoint_sha256, path, offset, **kwargs):
    from .video import FollowVideo

    with FollowVideo(env.unwrapped, path, offset, scenario["duration_steps"], recorder="tracking") as video:
        result, telemetry = rollout(env, runner, actor, scenario, checkpoint_sha256, **kwargs)
    result["video"] = telemetry["video"] = video.metadata
    return result, telemetry


def evaluate(args, cfg, agent, plan, publisher, argv, identity, config):
    from algorithm_profiles import check_lw_identity
    from policy_evaluation_evidence import validate_motion_telemetry

    check_configuration(cfg, agent, identity, config, plan)
    deployment = {}
    if plan.export_inputs:
        from .artifacts import Artifact
        from .contracts import live_contract

        contract = live_contract(plan.task, cfg, agent)
        if contract != plan.export_inputs["tensor_contract"]:
            raise ValueError("motion deployment contract differs from selection")
        artifact = Artifact(plan.artifact_kind, Path(plan.artifact["path"]).read_bytes(), plan.artifact["sha256"],
                            contract, plan.export_inputs["onnx_export_contract"])
        deployment = dict(artifact=artifact, limit=plan.export_inputs["parity_contract"]["max_abs_action_error"])
    prepare(cfg, plan.scenario_contract)
    video = plan.video_path is not None
    source = publisher.video_work_path if video else None
    with open_environment(args.task, cfg, agent, video=video) as (env, runner):
        if (type(runner).__name__, type(runner.alg).__name__) != check_lw_identity(identity):
            raise ValueError("constructed runner or algorithm mismatch")
        actor = load_policy(runner, Path(plan.checkpoint["path"]).read_bytes(), plan.checkpoint["sha256"], env.device)
        params = (env, runner, actor, plan.scenario_contract, plan.checkpoint["sha256"])
        if video:
            result, telemetry = record_rollout(*params, source, args.camera_offset, **deployment)
        else:
            result, telemetry = rollout(*params, **deployment)
    binding = dict(task=plan.task, run_id=plan.run_id, evaluation_id=plan.evaluation_id,
                   candidate_id=args.candidate_id, runner=identity["runner"], batch_id=plan.batch_id)
    inputs = dict(checkpoint=plan.checkpoint, artifact=dict(kind=plan.artifact_kind, **plan.artifact),
                  run_identity=plan.run_identity, scenario=dict(contract=plan.scenario_contract, sha256=plan.scenario_sha256),
                  effective_config=plan.effective_config, scenario_evidence=plan.scenario_evidence,
                  resource_mode=dict(training_overlap=args.allow_training_overlap, idle_gpu_required=args.require_idle_gpu,
                                     device=args.device, num_envs=1, video_requested=video, telemetry_requested=True,
                                     telemetry_env_index=0, telemetry_stride=1, follow_robot_camera=video))
    if video:
        inputs["resource_mode"]["camera_offset_m"] = args.camera_offset
    if plan.export_receipt:
        inputs["export_receipt"] = plan.export_receipt
    result.update(version=3, layout_version=2, status="completed", run_id=plan.run_id, candidate_id=args.candidate_id,
                  evaluation=binding, inputs=inputs, artifact=plan.artifact_kind, scenario_id=args.scenario_id,
                  duration_steps=args.duration_steps, seed=args.seed, checkpoint_path=plan.checkpoint["path"],
                  checkpoint_sha256=plan.checkpoint["sha256"], artifact_path=plan.artifact["path"],
                  artifact_sha256=plan.artifact["sha256"], training_overlap=args.allow_training_overlap,
                  scenario_sha256=plan.scenario_sha256, run_identity_sha256=plan.run_identity["identity_sha256"],
                  video_path=str(plan.video_path or ""), telemetry_path=str(plan.telemetry_path), evaluator_argv=list(argv))
    telemetry.update(version=4, evaluation=binding, inputs=inputs)
    validate_motion_telemetry(result, telemetry, plan.scenario_contract)
    publisher.publish(result, telemetry=telemetry, video_source=source)
