#!/usr/bin/env python3
"""Validate and exclusively publish source-bound policy-evaluation evidence."""

from __future__ import annotations

import gzip
import hashlib
import sys
import json
import math
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SKILL_SCRIPTS = Path(__file__).resolve().parents[3] / ".agents/skills/monitor-tune-isaaclab-training/scripts"
sys.path.insert(0, str(SKILL_SCRIPTS))
from algorithm_profiles import check_lw_identity, class_name, lw_motion_task, lw_task
from evidence_provenance import read_reference, require_source_path, validate_provenance


SAFE_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
SCENARIO_FIELDS = {
    "scenario_id",
    "scenario_overrides",
    "command_schedule",
    "duration_steps",
    "num_envs",
    "seed",
}
MOTION_GROUND_CONTACT_BODIES = (
    "right_thigh_link", "left_thigh_link", "right_shank_link", "left_shank_link",
)


class EvaluationEvidenceError(ValueError):
    """Raised when evaluation evidence is unsafe, conflicting, or incomplete."""


def validate_roa_velocity_mode(diagnostic: dict, config_ref: dict | None) -> bool:
    """Bind optional velocity signals to the hash-verified training configuration.

    Legacy evidence omitted the flag and always had an explicit velocity head.
    Disabled-mode evidence must supply the effective configuration, whose full
    provenance is validated by validate_evaluation_bundle before this check.
    """
    enabled = diagnostic.get("use_velocity_estimation", True)
    if type(enabled) is not bool:
        raise EvaluationEvidenceError("ROA velocity estimation flag must be boolean")
    if config_ref is None:
        if not enabled:
            raise EvaluationEvidenceError("disabled ROA velocity estimation requires effective-config evidence")
        return enabled
    from capture_effective_training_config import _parse_yaml, velocity_switch
    try:
        reference = _validate_reference(config_ref, label="ROA effective config")
        config = _load_json_object(Path(reference["path"]), label="ROA effective config")
        root, _ = _parse_yaml(config["source_files"]["agent"]["content_utf8"], label="ROA agent config")
        configured = velocity_switch(root, label="ROA agent config")
        configured = True if configured is None else configured
        if type(configured) is not bool or configured != enabled:
            raise EvaluationEvidenceError("ROA velocity estimation mode differs from effective training config")
    except (KeyError, TypeError, ValueError) as exc:
        raise EvaluationEvidenceError(str(exc)) from exc
    return enabled


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_identifier(name: str, value: Any) -> str:
    if not isinstance(value, str) or not SAFE_IDENTIFIER_RE.fullmatch(value):
        raise EvaluationEvidenceError(
            f"{name} must be a safe ASCII identifier (letters, digits, '.', '_', '-')"
        )
    return value


def _validate_sha256(name: str, value: Any) -> str:
    if not isinstance(value, str) or not SHA256_RE.fullmatch(value):
        raise EvaluationEvidenceError(f"{name} must be a lowercase SHA-256")
    return value


def _reject_unsafe_path(path: Path, *, label: str) -> None:
    if not path.is_absolute() or ".." in path.parts:
        raise EvaluationEvidenceError(
            f"{label} must be an absolute path without traversal"
        )
    current = Path(path.anchor)
    for component in path.parts[1:]:
        current /= component
        if current.is_symlink():
            raise EvaluationEvidenceError(
                f"{label} contains a symlinked path component: {current}"
            )


def _require_regular_file(
    path: Path,
    *,
    label: str,
    expected_sha256: str | None = None,
) -> dict[str, str]:
    _reject_unsafe_path(path, label=label)
    if not path.is_file():
        raise EvaluationEvidenceError(f"{label} is not an existing regular file")
    actual_sha256 = sha256_file(path)
    if expected_sha256 is not None:
        _validate_sha256(f"{label} SHA-256", expected_sha256)
        if actual_sha256 != expected_sha256:
            raise EvaluationEvidenceError(f"{label} SHA-256 mismatch")
    return {"path": str(path), "sha256": actual_sha256}


def _load_json_object(path: Path, *, label: str) -> dict[str, Any]:
    try:
        data = gzip.decompress(path.read_bytes()) if path.suffix == ".gz" else path.read_bytes()
        value = json.loads(data.decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EvaluationEvidenceError(f"cannot read {label}: {exc}") from exc
    if not isinstance(value, dict):
        raise EvaluationEvidenceError(f"{label} must be a JSON object")
    return value


def validate_roa_sensor_delay(telemetry: dict, delay_steps: int) -> None:
    """Recheck the recorded temporal contract from lossless frames, including resets."""
    from policy_evaluation_telemetry import ROA_SENSOR_COLUMNS, ROA_CURRENT_COLUMNS
    dt = telemetry.get("step_dt_seconds")
    if (type(delay_steps) is not int or delay_steps not in (0, 1)
            or isinstance(dt, bool) or not isinstance(dt, (int, float))
            or not math.isclose(dt, 0.02, rel_tol=0, abs_tol=1e-9)
            or telemetry.get("stride") != 1
            or telemetry.get("inputs", {}).get("resource_mode", {}).get("telemetry_stride") != 1):
        raise EvaluationEvidenceError("invalid ROA sensor delay period or telemetry stride")
    samples = telemetry.get("samples", [])
    if not samples:
        raise EvaluationEvidenceError("ROA sensor delay requires samples")
    width = telemetry.get("roa_diagnostics", {}).get("frame_dim", 39)
    if width not in (39, 41):
        raise EvaluationEvidenceError("invalid ROA frame width")
    reset_step = 0
    for step, sample in enumerate(samples):
        if sample.get("step") != step or type(sample.get("done")) is not bool:
            raise EvaluationEvidenceError("ROA sensor delay requires consecutive steps and reset flags")
        source = max(reset_step, step - delay_steps)
        source_values = sample.get("roa_sensor_source_step")
        ages = sample.get("roa_sensor_age_s")
        if (not isinstance(source_values, list) or len(source_values) != 1
                or isinstance(source_values[0], bool) or source_values[0] != source
                or not isinstance(ages, list) or len(ages) != 1
                or isinstance(ages[0], bool) or not isinstance(ages[0], (int, float))
                or not math.isclose(ages[0], (step - source) * dt, rel_tol=0, abs_tol=1e-9)):
            raise EvaluationEvidenceError("ROA sensor source step/age mismatch")
        for name in ("roa_fresh_policy_frame", "roa_delayed_policy_frame"):
            values = sample.get(name)
            if (not isinstance(values, list) or len(values) != width
                    or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in values)):
                raise EvaluationEvidenceError("invalid ROA sensor frame")
        fresh = sample["roa_fresh_policy_frame"]
        delayed = sample["roa_delayed_policy_frame"]
        source_frame = samples[source]["roa_fresh_policy_frame"]
        if (any(delayed[i] != source_frame[i] for i in ROA_SENSOR_COLUMNS)
                or any(delayed[i] != fresh[i] for i in (*ROA_CURRENT_COLUMNS, *range(39, width)))):
            raise EvaluationEvidenceError("ROA sensor frame does not match source/current channels")
        if sample["done"]:
            reset_step = step + 1


def validate_scenario_contract(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != SCENARIO_FIELDS:
        raise EvaluationEvidenceError(
            "scenario contract must contain exactly scenario_id, scenario_overrides, "
            "command_schedule, duration_steps, num_envs, and seed"
        )
    _validate_identifier("scenario_id", value["scenario_id"])
    if not isinstance(value["scenario_overrides"], dict):
        raise EvaluationEvidenceError("scenario_overrides must be an object")
    for key, setting in value["scenario_overrides"].items():
        if key.startswith("evaluation."):
            from policy_evaluation_telemetry import (
                ROA_CONTROL_MODES, DWAQ_CONTROL_MODES, ROA_SENSOR_DELAY_OPTION, MOTION_MODES, ROA_FOOT_OPTION,
            )
            if key == ROA_FOOT_OPTION:
                overrides = value["scenario_overrides"]
                if (setting is not True or overrides.get("evaluation.roa_mode") != "student"
                        or overrides.get("scene.terrain.terrain_type") != "plane" or value["num_envs"] != 1):
                    raise EvaluationEvidenceError("foot ground probe requires one ROA student on a plane")
                continue
            if key == ROA_SENSOR_DELAY_OPTION:
                if (type(setting) is not int or setting not in (0, 1)
                        or value["scenario_overrides"].get("evaluation.roa_mode") != "student"):
                    raise EvaluationEvidenceError("ROA sensor delay requires student control and zero or one step")
                continue
            if key == "evaluation.motion_sha256":
                if not isinstance(setting, str) or not re.fullmatch(r"[0-9a-f]{64}", setting):
                    raise EvaluationEvidenceError("invalid reference motion SHA-256")
                continue
            if key == "evaluation.motion_physics_window":
                if (not isinstance(setting, list) or len(setting) != 2
                        or any(type(v) is not int for v in setting) or not 0 <= setting[0] <= setting[1]):
                    raise EvaluationEvidenceError("invalid motion physics frame window")
                continue
            if key == "evaluation.motion_ground_contacts":
                if setting is not True:
                    raise EvaluationEvidenceError("motion ground contacts must be explicitly enabled")
                continue
            if key == "evaluation.landing_pull":
                validate_landing_pull_config(setting)
                continue
            modes = {"evaluation.roa_mode": ROA_CONTROL_MODES,
                     "evaluation.dwaq_mode": DWAQ_CONTROL_MODES,
                     "evaluation.motion_mode": MOTION_MODES,
                     "evaluation.motion_action_mode": ("mean", "sample")}
            if key not in modes or setting not in modes[key]:
                raise EvaluationEvidenceError("invalid evaluation controller or unknown evaluation option")
    overrides = value["scenario_overrides"]
    if "evaluation.motion_action_mode" in overrides and "evaluation.motion_mode" not in overrides:
        raise EvaluationEvidenceError("motion action sampling requires motion diagnostics")
    if "evaluation.motion_ground_contacts" in overrides and "evaluation.motion_physics_window" not in overrides:
        raise EvaluationEvidenceError("motion ground contacts require physics capture")
    if "evaluation.landing_pull" in overrides and (
            overrides.get("evaluation.motion_mode") != "nominal_start"
            or "evaluation.motion_physics_window" not in overrides):
        raise EvaluationEvidenceError("landing pull requires nominal motion and full physics capture")
    if "evaluation.motion_physics_window" in overrides and "evaluation.motion_mode" not in overrides:
        raise EvaluationEvidenceError("physics window requires motion diagnostics")
    if ("evaluation.motion_mode" in overrides) != ("evaluation.motion_sha256" in overrides):
        raise EvaluationEvidenceError("motion mode and reference SHA-256 must be supplied together")
    if "evaluation.motion_mode" in overrides and any(
        key in overrides for key in ("evaluation.roa_mode", "evaluation.dwaq_mode")
    ):
        raise EvaluationEvidenceError("motion and velocity diagnostic modes are mutually exclusive")
    if all(key in value["scenario_overrides"] for key in ("evaluation.roa_mode", "evaluation.dwaq_mode")):
        raise EvaluationEvidenceError("ROA and DWAQ diagnostic modes are mutually exclusive")
    if not isinstance(value["command_schedule"], list):
        raise EvaluationEvidenceError("command_schedule must be an array")
    for field in ("duration_steps", "num_envs"):
        field_value = value[field]
        if (
            isinstance(field_value, bool)
            or not isinstance(field_value, int)
            or field_value <= 0
        ):
            raise EvaluationEvidenceError(f"{field} must be a positive integer")
    if isinstance(value["seed"], bool) or not isinstance(value["seed"], int):
        raise EvaluationEvidenceError("seed must be an integer")

    previous_end = -1
    for index, segment in enumerate(value["command_schedule"]):
        if not isinstance(segment, dict) or set(segment) != {
            "start_step",
            "end_step",
            "command",
        }:
            raise EvaluationEvidenceError(
                f"command schedule segment {index} is invalid"
            )
        start = segment["start_step"]
        end = segment["end_step"]
        command = segment["command"]
        if (
            isinstance(start, bool)
            or not isinstance(start, int)
            or isinstance(end, bool)
            or not isinstance(end, int)
            or start != previous_end + 1
            or end < start
            or end >= value["duration_steps"]
        ):
            raise EvaluationEvidenceError(
                "command schedule must be ordered, contiguous, and within duration"
            )
        if (
            not isinstance(command, list)
            or len(command) != 3
            or any(
                isinstance(item, bool)
                or not isinstance(item, (int, float))
                or not math.isfinite(float(item))
                for item in command
            )
        ):
            raise EvaluationEvidenceError(
                "command schedule values must be finite [vx, vy, yaw_rate]"
            )
        previous_end = end
    if value["command_schedule"] and previous_end != value["duration_steps"] - 1:
        raise EvaluationEvidenceError(
            "command schedule must cover every evaluation step"
        )
    try:
        canonical_json(value)
    except (TypeError, ValueError) as exc:
        raise EvaluationEvidenceError(f"scenario contract is not finite JSON: {exc}") from exc
    return value


def build_scenario_contract(
    *,
    scenario_id: str,
    scenario_overrides_json: str,
    command_schedule_json: str,
    duration_steps: int,
    num_envs: int,
    seed: int,
) -> dict[str, Any]:
    try:
        scenario_overrides = json.loads(scenario_overrides_json)
    except json.JSONDecodeError as exc:
        raise EvaluationEvidenceError(
            f"invalid scenario_overrides_json at column {exc.colno}: {exc.msg}"
        ) from exc
    try:
        command_schedule = json.loads(command_schedule_json)
    except json.JSONDecodeError as exc:
        raise EvaluationEvidenceError(
            f"invalid command_schedule_json at column {exc.colno}: {exc.msg}"
        ) from exc
    return validate_scenario_contract(
        {
            "scenario_id": scenario_id,
            "scenario_overrides": scenario_overrides,
            "command_schedule": command_schedule,
            "duration_steps": duration_steps,
            "num_envs": num_envs,
            "seed": seed,
        }
    )


def scenario_sha256(contract: dict[str, Any]) -> str:
    validate_scenario_contract(contract)
    return sha256_bytes(canonical_json(contract).encode("utf-8"))


def expected_evaluation_paths(
    repo_root: Path,
    *,
    task: str,
    run_id: str,
    evaluation_id: str,
    batch_id: str | None = None,
) -> dict[str, Path]:
    _reject_unsafe_path(repo_root, label="repository root")
    _validate_identifier("task", task)
    _validate_identifier("run_id", run_id)
    _validate_identifier("evaluation_id", evaluation_id)
    evaluation_dir = (
        repo_root
        / "learnings"
        / "policy_tuning"
        / task
        / run_id
        / "evidence"
        / "play"
        / evaluation_id
    )
    if batch_id is not None:
        _validate_identifier("batch_id", batch_id)
        evaluation_dir = repo_root / "learnings" / "policy_tuning" / task / run_id / "evaluations" / batch_id / "raw" / evaluation_id
    return {
        "evaluation_dir": evaluation_dir,
        "result": evaluation_dir / "result.json",
        "telemetry": evaluation_dir / ("telemetry.json.gz" if batch_id else "telemetry.json"),
        "video": evaluation_dir / "video.mp4",
    }


def _require_exact_path(actual: Path, expected: Path, *, label: str) -> None:
    _reject_unsafe_path(actual, label=label)
    if actual != expected:
        raise EvaluationEvidenceError(
            f"{label} is outside the current run/evaluation evidence layout"
        )


def _require_new_targets(paths: dict[str, Path]) -> None:
    for label in ("result", "telemetry", "video"):
        path = paths[label]
        _reject_unsafe_path(path, label=f"{label} target")
        if path.exists() or path.is_symlink():
            raise EvaluationEvidenceError(f"{label} target already exists: {path}")


def _load_bound_run_identity(
    path: Path,
    *,
    expected_file_sha256: str,
    repo_root: Path,
    task: str,
    run_id: str,
    seed: int,
    scenario_contract: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, str]]:
    reference = _require_regular_file(
        path,
        label="run identity",
        expected_sha256=expected_file_sha256,
    )
    identity = _load_json_object(path, label="run identity")
    try:
        require_source_path(path, repo_root / "learnings" / "policy_tuning" / task / run_id, "context")
        if identity.get("version") == 2:
            from capture_run_identity import validate_run_identity
            validate_run_identity(identity)
    except ValueError as exc:
        raise EvaluationEvidenceError(str(exc)) from exc
    payload = {key: value for key, value in identity.items() if key != "identity_sha256"}
    internal_sha256 = sha256_bytes(canonical_json(payload).encode("utf-8"))
    if identity.get("identity_sha256") != internal_sha256:
        raise EvaluationEvidenceError("run identity internal SHA-256 mismatch")
    for field, expected in (("task", task), ("run_id", run_id), ("seed", seed)):
        if identity.get(field) != expected:
            raise EvaluationEvidenceError(f"run identity {field} mismatch")
    source = identity.get("source")
    if not isinstance(source, dict) or source.get("repository_root") != str(repo_root):
        raise EvaluationEvidenceError("run identity repository root mismatch")
    if identity["version"] == 1:
        evaluation = identity.get("evaluation_scenario")
        if not isinstance(evaluation, dict):
            raise EvaluationEvidenceError("run identity evaluation_scenario is missing")
        identity_contract = validate_scenario_contract(evaluation.get("contract"))
        expected_scenario_sha256 = scenario_sha256(identity_contract)
        if evaluation.get("sha256") != expected_scenario_sha256:
            raise EvaluationEvidenceError("run identity scenario SHA-256 mismatch")
        if identity_contract != scenario_contract:
            raise EvaluationEvidenceError("run identity scenario contract mismatch")
    return identity, {
        "path": reference["path"],
        "file_sha256": reference["sha256"],
        "identity_sha256": internal_sha256,
    }


@dataclass(frozen=True)
class EvaluationPlan:
    repo_root: Path
    task: str
    run_id: str
    evaluation_id: str
    result_path: Path
    telemetry_path: Path | None
    video_path: Path | None
    canonical_paths: dict[str, Path]
    checkpoint: dict[str, str]
    artifact: dict[str, str]
    artifact_kind: str
    run_identity: dict[str, str]
    scenario_contract: dict[str, Any]
    scenario_sha256: str
    batch_id: str | None = None
    effective_config: dict | None = None
    scenario_evidence: dict | None = None
    export_receipt: dict | None = None
    export_inputs: dict | None = None


def _lw_deployment(kind, receipt, checkpoint, artifact, run_identity, config, scenario_ref, scenario):
    from policy_export_evidence import bound_artifact

    try:
        options = scenario["scenario_overrides"]
        motion = "evaluation.motion_mode" in options
        versions = (6,) if motion else (3, 4)
        if not scenario_ref or read_reference(read_reference(scenario_ref)["evaluator_source"])["version"] not in versions:
            expected = "6" if motion else "3 or 4"
            raise ValueError(f"LW deployment requires evaluator source version {expected}")
        from algorithm_profiles import check_deployment_controller
        check_deployment_controller(scenario["scenario_overrides"])
        context = dict(path=run_identity["path"], sha256=run_identity["file_sha256"])
        expected, inputs = bound_artifact(receipt, kind, checkpoint, context, config)
        if motion and inputs["tensor_contract"]["motion_file"]["sha256"] != options["evaluation.motion_sha256"]:
            raise ValueError("deployment motion reference differs from export")
        if expected != artifact:
            raise ValueError("artifact does not match the selected export")
        return inputs
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise EvaluationEvidenceError(str(exc)) from exc


def preflight_evaluation(
    *,
    repo_root: Path,
    task: str,
    run_id: str,
    evaluation_id: str,
    result_path: Path,
    telemetry_path: Path | None,
    video_path: Path | None,
    checkpoint_path: Path,
    checkpoint_sha256: str,
    artifact_kind: str,
    artifact_path: Path,
    artifact_sha256: str,
    run_identity_path: Path,
    run_identity_file_sha256: str,
    scenario_contract: dict[str, Any],
    batch_id: str | None = None,
    effective_config: dict | None = None,
    scenario_evidence: dict | None = None,
    export_receipt: dict | None = None,
) -> EvaluationPlan:
    if artifact_kind not in {"native", "jit", "onnx"}:
        raise EvaluationEvidenceError("artifact_kind must be native, jit, or onnx")
    repo_root = repo_root.absolute()
    canonical_paths = expected_evaluation_paths(
        repo_root,
        task=task,
        run_id=run_id,
        evaluation_id=evaluation_id,
        batch_id=batch_id,
    )
    evaluation_dir = canonical_paths["evaluation_dir"]
    _reject_unsafe_path(evaluation_dir, label="evaluation directory")
    if not evaluation_dir.is_dir():
        raise EvaluationEvidenceError(
            "evaluation directory must be prepared by prepare_evidence_layout.py"
        )
    _require_exact_path(result_path, canonical_paths["result"], label="result_path")
    if telemetry_path is not None:
        _require_exact_path(
            telemetry_path,
            canonical_paths["telemetry"],
            label="telemetry_path",
        )
    if video_path is not None:
        _require_exact_path(video_path, canonical_paths["video"], label="video_path")
    _require_new_targets(canonical_paths)
    if batch_id is not None and (evaluation_dir / ".attempt-used").exists():
        raise EvaluationEvidenceError("attempt ID already used")

    checkpoint = _require_regular_file(
        checkpoint_path,
        label="checkpoint",
        expected_sha256=checkpoint_sha256,
    )
    artifact = _require_regular_file(
        artifact_path,
        label="artifact",
        expected_sha256=artifact_sha256,
    )
    scenario_contract = validate_scenario_contract(scenario_contract)
    identity, run_identity = _load_bound_run_identity(
        run_identity_path,
        expected_file_sha256=run_identity_file_sha256,
        repo_root=repo_root,
        task=task,
        run_id=run_id,
        seed=scenario_contract["seed"],
        scenario_contract=scenario_contract,
    )
    if batch_id is not None:
        try:
            validate_provenance(identity, effective_config, scenario_evidence, scenario_contract, live=True)
            if (lw_task(task) or lw_motion_task(task)) and video_path is not None:
                source = read_reference(scenario_evidence)["evaluator_source"]
                expected = 6 if lw_motion_task(task) else 4
                if read_reference(source)["version"] != expected:
                    raise ValueError(f"LW video requires version {expected} evaluator source")
        except (ValueError, OSError, KeyError, TypeError) as exc:
            raise EvaluationEvidenceError(str(exc)) from exc
    elif identity["version"] != 1 or effective_config is not None or scenario_evidence is not None:
        raise EvaluationEvidenceError("new provenance requires a batch_id")
    export_inputs = None
    if lw_motion_task(task):
        from policy_evaluation_telemetry import check_motion_scenario

        check_motion_scenario(scenario_contract)
        if not batch_id or not telemetry_path:
            raise EvaluationEvidenceError("LW motion requires a batch with telemetry")
    if (lw_task(task) or lw_motion_task(task)) and artifact_kind != "native":
        export_inputs = _lw_deployment(artifact_kind, export_receipt, checkpoint, artifact, run_identity,
                                       effective_config, scenario_evidence, scenario_contract)
    elif export_receipt is not None or ((lw_task(task) or lw_motion_task(task)) and artifact != checkpoint):
        raise EvaluationEvidenceError("unexpected export receipt or Native checkpoint mismatch")
    return EvaluationPlan(
        export_receipt=export_receipt,
        export_inputs=export_inputs,
        repo_root=repo_root,
        task=task,
        run_id=run_id,
        evaluation_id=evaluation_id,
        result_path=result_path,
        telemetry_path=telemetry_path,
        video_path=video_path,
        canonical_paths=canonical_paths,
        checkpoint=checkpoint,
        artifact=artifact,
        artifact_kind=artifact_kind,
        run_identity=run_identity,
        scenario_contract=scenario_contract,
        scenario_sha256=scenario_sha256(scenario_contract),
        batch_id=batch_id,
        effective_config=effective_config,
        scenario_evidence=scenario_evidence,
    )


def _write_new_json(path: Path, value: dict[str, Any]) -> None:
    encoded = json.dumps(
        value,
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    ) + "\n"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(encoded)


class EvaluationPublisher:
    """Claim one evaluation directory and publish result last without overwrite."""

    def __init__(self, plan: EvaluationPlan) -> None:
        self.plan = plan
        self.evaluation_dir = plan.canonical_paths["evaluation_dir"]
        self.claim_path = self.evaluation_dir / ".publish-claim"
        self.attempt_dir = self.evaluation_dir / ".attempt"
        self.video_work_path = self.attempt_dir / "video.mp4"
        self._entered = False
        self._published = False
        self._claim_identity: tuple[int, int] | None = None
        self._attempt_identity: tuple[int, int] | None = None

    def __enter__(self) -> "EvaluationPublisher":
        _require_new_targets(self.plan.canonical_paths)
        try:
            with self.claim_path.open("x", encoding="utf-8") as stream:
                stream.write(self.plan.evaluation_id + "\n")
        except FileExistsError as exc:
            raise EvaluationEvidenceError(
                f"evaluation publication is already claimed: {self.claim_path}"
            ) from exc
        claim_stat = self.claim_path.stat(follow_symlinks=False)
        self._claim_identity = (claim_stat.st_dev, claim_stat.st_ino)
        try:
            if self.plan.batch_id is not None:
                with (self.evaluation_dir / ".attempt-used").open("x") as stream:
                    stream.write(self.plan.evaluation_id + "\n")
            self.attempt_dir.mkdir()
        except OSError as exc:
            if self._still_owned(self.claim_path, self._claim_identity):
                self.claim_path.unlink()
            self._claim_identity = None
            raise EvaluationEvidenceError(
                f"cannot create exclusive evaluation attempt: {exc}"
            ) from exc
        attempt_stat = self.attempt_dir.stat(follow_symlinks=False)
        self._attempt_identity = (attempt_stat.st_dev, attempt_stat.st_ino)
        self._entered = True
        return self

    @staticmethod
    def _still_owned(path: Path, identity: tuple[int, int] | None) -> bool:
        if identity is None:
            return False
        try:
            stat_result = path.stat(follow_symlinks=False)
        except FileNotFoundError:
            return False
        return (stat_result.st_dev, stat_result.st_ino) == identity

    def _cleanup_owned(self) -> None:
        if self._still_owned(self.attempt_dir, self._attempt_identity):
            shutil.rmtree(self.attempt_dir)
        if self._still_owned(self.claim_path, self._claim_identity):
            self.claim_path.unlink()
        self._attempt_identity = None
        self._claim_identity = None

    def close(self) -> None:
        """Release only this publisher's temporary claim and attempt data."""
        if self._entered:
            self._cleanup_owned()
            self._entered = False

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def publish(
        self,
        result: dict[str, Any],
        *,
        telemetry: dict[str, Any] | None,
        video_source: Path | None,
    ) -> dict[str, Any]:
        if not self._entered or self._published:
            raise EvaluationEvidenceError("evaluation publisher is not active")
        if (telemetry is None) != (self.plan.telemetry_path is None):
            raise EvaluationEvidenceError("telemetry payload does not match telemetry_path")
        if (video_source is None) != (self.plan.video_path is None):
            raise EvaluationEvidenceError("video payload does not match video_path")
        _require_new_targets(self.plan.canonical_paths)

        telemetry_work = self.attempt_dir / "telemetry.json"
        result_work = self.attempt_dir / "result.json"
        telemetry_reference = None
        if telemetry is not None:
            if self.plan.batch_id is not None:
                encoded = (json.dumps(telemetry, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
                with telemetry_work.open("xb") as stream:
                    stream.write(gzip.compress(encoded, mtime=0))
            else:
                _write_new_json(telemetry_work, telemetry)
            telemetry_reference = {
                "path": str(self.plan.telemetry_path),
                "sha256": sha256_file(telemetry_work),
            }
        video_reference = None
        if video_source is not None:
            if video_source != self.video_work_path:
                raise EvaluationEvidenceError("video source is outside the evaluation attempt")
            video_work = _require_regular_file(video_source, label="attempt video")
            video_reference = {
                "path": str(self.plan.video_path),
                "sha256": video_work["sha256"],
            }

        published_result = dict(result)
        published_result["result_path"] = str(self.plan.result_path)
        published_result["outputs"] = {
            "telemetry": telemetry_reference,
            "video": video_reference,
        }
        if (lw_task(self.plan.task) or lw_motion_task(self.plan.task)) and "physics_steps" in result:
            validate_lw_video(published_result, telemetry, self.plan.scenario_contract)
        _write_new_json(result_work, published_result)

        sources_and_targets: list[tuple[Path, Path]] = []
        if video_source is not None:
            assert self.plan.video_path is not None
            sources_and_targets.append((video_source, self.plan.video_path))
        if telemetry is not None:
            assert self.plan.telemetry_path is not None
            sources_and_targets.append((telemetry_work, self.plan.telemetry_path))
        created_targets: list[Path] = []
        try:
            for source, target in sources_and_targets:
                os.link(source, target, follow_symlinks=False)
                created_targets.append(target)
            validate_evaluation_bundle(
                result_work,
                canonical_result_path=self.plan.result_path,
            )
            os.link(result_work, self.plan.result_path, follow_symlinks=False)
            created_targets.append(self.plan.result_path)
            validate_evaluation_bundle(self.plan.result_path)
        except (OSError, EvaluationEvidenceError) as exc:
            for target in reversed(created_targets):
                target.unlink(missing_ok=True)
            raise EvaluationEvidenceError(
                f"exclusive evaluation publication failed: {exc}"
            ) from exc
        self._published = True
        return published_result


def close_evaluation_resources(
    publisher: EvaluationPublisher,
    simulation_app: Any,
) -> None:
    """Release publication state before shutting down Isaac Sim."""
    try:
        publisher.close()
    finally:
        simulation_app.close()


def _validate_reference(value: Any, *, label: str) -> dict[str, str]:
    if not isinstance(value, dict) or set(value) != {"path", "sha256"}:
        raise EvaluationEvidenceError(f"{label} reference is invalid")
    path_value = value.get("path")
    if not isinstance(path_value, str):
        raise EvaluationEvidenceError(f"{label} path is invalid")
    reference = _require_regular_file(
        Path(path_value),
        label=label,
        expected_sha256=value.get("sha256"),
    )
    return reference


def validate_evaluation_bundle(
    result_path: Path,
    *,
    canonical_result_path: Path | None = None,
) -> dict[str, Any]:
    """Revalidate a final bundle or a private result before final publication."""
    result_reference = _require_regular_file(result_path, label="evaluation result")
    result = _load_json_object(result_path, label="evaluation result")
    if result.get("version") not in {2, 3} or result.get("status") != "completed":
        raise EvaluationEvidenceError("evaluation result must be completed version 2 or 3")
    if result["version"] == 3 and result.get("layout_version") != 2:
        raise EvaluationEvidenceError("new result requires layout_version 2")
    evaluation = result.get("evaluation")
    inputs = result.get("inputs")
    outputs = result.get("outputs")
    if not isinstance(evaluation, dict) or not isinstance(inputs, dict):
        raise EvaluationEvidenceError("evaluation result binding is incomplete")
    if not isinstance(outputs, dict) or set(outputs) != {"telemetry", "video"}:
        raise EvaluationEvidenceError("evaluation result outputs are incomplete")
    task = _validate_identifier("result task", evaluation.get("task"))
    run_id = _validate_identifier("result run_id", evaluation.get("run_id"))
    evaluation_id = _validate_identifier(
        "result evaluation_id", evaluation.get("evaluation_id")
    )
    _validate_identifier("result candidate_id", evaluation.get("candidate_id"))
    try:
        _validate_identifier("result runner", class_name(evaluation.get("runner")))
    except ValueError as exc:
        raise EvaluationEvidenceError(str(exc)) from exc
    resource_mode = inputs.get("resource_mode")
    if not isinstance(resource_mode, dict):
        raise EvaluationEvidenceError("result resource mode is missing")
    for field in (
        "training_overlap",
        "idle_gpu_required",
        "video_requested",
        "telemetry_requested",
    ):
        if not isinstance(resource_mode.get(field), bool):
            raise EvaluationEvidenceError(f"result resource mode {field} is invalid")
    run_identity = inputs.get("run_identity")
    if not isinstance(run_identity, dict):
        raise EvaluationEvidenceError("result run identity reference is missing")
    run_identity_path = run_identity.get("path")
    if not isinstance(run_identity_path, str):
        raise EvaluationEvidenceError("result run identity path is invalid")
    identity_document = _load_json_object(
        Path(run_identity_path), label="result run identity"
    )
    source = identity_document.get("source")
    if not isinstance(source, dict) or not isinstance(source.get("repository_root"), str):
        raise EvaluationEvidenceError("result run identity repository root is missing")
    repo_root = Path(source["repository_root"])
    expected_paths = expected_evaluation_paths(
        repo_root,
        task=task,
        run_id=run_id,
        evaluation_id=evaluation_id,
        batch_id=evaluation.get("batch_id") if result["version"] == 3 else None,
    )
    declared_result_path = canonical_result_path or result_path
    _require_exact_path(
        declared_result_path,
        expected_paths["result"],
        label="result_path",
    )
    if result.get("result_path") != str(declared_result_path):
        raise EvaluationEvidenceError("embedded result_path mismatch")

    scenario = inputs.get("scenario")
    if not isinstance(scenario, dict) or set(scenario) != {"contract", "sha256"}:
        raise EvaluationEvidenceError("result scenario binding is invalid")
    scenario_contract = validate_scenario_contract(scenario["contract"])
    if scenario["sha256"] != scenario_sha256(scenario_contract):
        raise EvaluationEvidenceError("result scenario SHA-256 mismatch")
    loaded_identity, bound_identity = _load_bound_run_identity(
        Path(run_identity_path),
        expected_file_sha256=run_identity.get("file_sha256"),
        repo_root=repo_root,
        task=task,
        run_id=run_id,
        seed=scenario_contract["seed"],
        scenario_contract=scenario_contract,
    )
    if run_identity.get("identity_sha256") != bound_identity["identity_sha256"]:
        raise EvaluationEvidenceError("result run identity SHA-256 mismatch")
    if result["version"] == 3:
        _validate_identifier("batch_id", evaluation.get("batch_id"))
        if loaded_identity["runner"] != evaluation["runner"]:
            raise EvaluationEvidenceError("result runner mismatch")
        try:
            validate_provenance(loaded_identity, inputs.get("effective_config"), inputs.get("scenario_evidence"), scenario_contract)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            raise EvaluationEvidenceError(str(exc)) from exc
    elif loaded_identity["version"] != 1:
        raise EvaluationEvidenceError("legacy result requires legacy identity")

    checkpoint = _validate_reference(inputs.get("checkpoint"), label="result checkpoint")
    artifact = inputs.get("artifact")
    if not isinstance(artifact, dict) or set(artifact) != {"kind", "path", "sha256"}:
        raise EvaluationEvidenceError("result artifact reference is invalid")
    artifact_reference = _validate_reference(
        {"path": artifact["path"], "sha256": artifact["sha256"]},
        label="result artifact",
    )

    output_references: dict[str, dict[str, str] | None] = {}
    for label in ("telemetry", "video"):
        value = outputs[label]
        if value is None:
            output_references[label] = None
            continue
        reference = _validate_reference(value, label=f"result {label}")
        _require_exact_path(
            Path(reference["path"]),
            expected_paths[label],
            label=f"result {label}",
        )
        output_references[label] = reference
    if resource_mode["telemetry_requested"] != (
        output_references["telemetry"] is not None
    ):
        raise EvaluationEvidenceError("telemetry resource mode/output mismatch")
    if resource_mode["video_requested"] != (
        output_references["video"] is not None
    ):
        raise EvaluationEvidenceError("video resource mode/output mismatch")
    telemetry_reference = output_references["telemetry"]
    if telemetry_reference is not None:
        telemetry = _load_json_object(
            Path(telemetry_reference["path"]), label="evaluation telemetry"
        )
        if result["version"] == 3 and telemetry.get("version") != 4:
            raise EvaluationEvidenceError("new result requires telemetry version 4")
        if telemetry.get("evaluation") != evaluation:
            raise EvaluationEvidenceError("telemetry evaluation binding mismatch")
        if telemetry.get("inputs") != inputs:
            raise EvaluationEvidenceError("telemetry input binding mismatch")

    native_lw = False
    if lw_motion_task(task):
        native_motion = result.get("motion_diagnostics", {}).get("native_format") == 1
        source_version = None
        if result["version"] == 3:
            source_version = read_reference(read_reference(inputs["scenario_evidence"])["evaluator_source"])["version"]
        if native_motion != (source_version in (5, 6)) or ("physics_steps" in result and not native_motion):
            raise EvaluationEvidenceError("motion telemetry and evaluator source generation mismatch")
        if native_motion:
            from capture_effective_training_config import lw_replay_options

            native_lw = True
            if source_version == 5 and (output_references["video"] or artifact["kind"] != "native"):
                raise EvaluationEvidenceError("version 5 motion source is Native telemetry only")
            if artifact["kind"] == "native":
                if artifact_reference != checkpoint or "export_receipt" in inputs or "deployment" in result:
                    raise EvaluationEvidenceError("Native motion requires only its bound checkpoint")
            else:
                export_inputs = _lw_deployment(artifact["kind"], inputs.get("export_receipt"), checkpoint,
                                               artifact_reference, bound_identity, inputs["effective_config"],
                                               inputs["scenario_evidence"], scenario_contract)
                if (result.get("deployment", {}).get("limit") != export_inputs["parity_contract"]["max_abs_action_error"]
                        or any(result["motion_diagnostics"].get(k) != export_inputs["tensor_contract"][k]
                               for k in ("motion_file", "conversion_manifest"))):
                    raise EvaluationEvidenceError("motion deployment differs from the bound export")

            config = read_reference(inputs["effective_config"])
            try:
                _, backend, _ = lw_replay_options(loaded_identity, config)
            except ValueError as exc:
                raise EvaluationEvidenceError(str(exc)) from exc
            if (Path(checkpoint["path"]).parent != Path(config["log_directory"])
                    or not re.fullmatch(r"model_[0-9]+\.pt", Path(checkpoint["path"]).name)
                    or result.get("artifact") != artifact["kind"] or not telemetry_reference
                    or resource_mode.get("follow_robot_camera") is not bool(output_references["video"])
                    or "evaluation.motion_mode" not in scenario_contract["scenario_overrides"]):
                raise EvaluationEvidenceError("LW motion checkpoint, scenario or output mismatch")
            validate_lw_video(result, telemetry, scenario_contract)
            # The public summary is also consumed independently of the nested input references.
            expected = {
                "run_id": run_id, "candidate_id": evaluation["candidate_id"], "physics": backend,
                "run_identity_sha256": bound_identity["identity_sha256"],
                "scenario_sha256": scenario["sha256"], "scenario_id": scenario_contract["scenario_id"],
                "seed": scenario_contract["seed"], "duration_steps": scenario_contract["duration_steps"],
                "checkpoint_path": checkpoint["path"], "checkpoint_sha256": checkpoint["sha256"],
                "artifact_path": artifact_reference["path"], "artifact_sha256": artifact_reference["sha256"],
                "training_overlap": resource_mode["training_overlap"],
                "telemetry_path": telemetry_reference["path"], "video_path": (output_references["video"] or {}).get("path", ""),
            }
            for field, value in expected.items():
                if type(result.get(field)) is not type(value) or result[field] != value:
                    raise EvaluationEvidenceError(f"LW motion {field} mismatch")
    if lw_task(task):
        if result["version"] == 3:
            source = read_reference(inputs["scenario_evidence"])["evaluator_source"]
            source_version = read_reference(source)["version"]
            native_lw = source_version in (2, 3, 4)
            if native_lw and output_references["video"] and source_version != 4:
                raise EvaluationEvidenceError("LW video requires version 4 evaluator source")
            if "physics_steps" in result and not native_lw:
                raise EvaluationEvidenceError("LW Native result requires version 2, 3 or 4 evaluator source")
        else:
            native_lw = "physics_steps" in result
        if native_lw:
            try:
                expected = check_lw_identity(loaded_identity)
                if artifact["kind"] == "native":
                    if artifact_reference != checkpoint or "export_receipt" in inputs or "deployment" in result:
                        raise EvaluationEvidenceError("Native LW checkpoint binding mismatch")
                else:
                    export_inputs = _lw_deployment(artifact["kind"], inputs.get("export_receipt"), checkpoint,
                                                   artifact_reference, bound_identity, inputs.get("effective_config"),
                                                   inputs.get("scenario_evidence"), scenario_contract)
                    deployment = result["deployment"]
                    if (deployment["kind"] != artifact["kind"]
                            or deployment["artifact_sha256"] != artifact["sha256"]
                            or deployment["limit"] != export_inputs["parity_contract"]["max_abs_action_error"]
                            or deployment["reference_device"] != resource_mode["device"]):
                        raise EvaluationEvidenceError("deployment evidence differs from the bound export")
                if ((result.get("runner"), result.get("algorithm")) != expected
                        or class_name(evaluation["runner"]) != expected[0]
                        or telemetry_reference is None
                        or resource_mode.get("telemetry_stride") != 1
                        or resource_mode.get("telemetry_env_index") != telemetry["environment_index"]
                        or resource_mode.get("num_envs") != scenario_contract["num_envs"]
                        or resource_mode["idle_gpu_required"] == resource_mode["training_overlap"]
                        or result.get("seed") != scenario_contract["seed"]
                        or result.get("duration_steps") != scenario_contract["duration_steps"]
                        or result.get("scenario_id") != scenario_contract["scenario_id"]
                        or result.get("artifact") != artifact["kind"]
                        or result.get("scenario_sha256") != scenario["sha256"]
                        or result.get("checkpoint_sha256") != checkpoint["sha256"]
                        or result.get("checkpoint_path") != checkpoint["path"]
                        or result.get("artifact_sha256") != artifact["sha256"]
                        or result.get("artifact_path") != artifact["path"]):
                    raise EvaluationEvidenceError("inconsistent LW Native binding")
                if result["version"] == 3:
                    from capture_effective_training_config import lw_replay_options
                    config = read_reference(inputs["effective_config"])
                    _, physics, _ = lw_replay_options(loaded_identity, config)
                    if (result.get("physics") != physics
                            or Path(checkpoint["path"]).parent != Path(config["log_directory"])):
                        raise EvaluationEvidenceError("LW physics or checkpoint run mismatch")
                validate_lw_transition_data(result, telemetry, scenario_contract)
                validate_lw_video(result, telemetry, scenario_contract)
            except (KeyError, TypeError, ValueError, IndexError) as exc:
                raise EvaluationEvidenceError(str(exc)) from exc

    if not native_lw and ("export_receipt" in inputs or "deployment" in result):
        raise EvaluationEvidenceError("LW deployment evidence requires the Native evaluator")
    action_key = "native_action" if native_lw and artifact["kind"] != "native" else "action"
    roa_mode = scenario_contract["scenario_overrides"].get("evaluation.roa_mode")
    if roa_mode is not None:
        from policy_evaluation_telemetry import roa_diagnostic_signals
        if ((not native_lw and artifact["kind"] != "native") or (result["algorithm"] not in {"RoaPPO", "AmpRoaPPO"}
                if native_lw else evaluation["runner"] != "OnPolicyRunnerROA")):
            raise EvaluationEvidenceError("ROA diagnostics require native OnPolicyRunnerROA")
        if telemetry_reference is None:
            raise EvaluationEvidenceError("ROA diagnostics require telemetry")
        diagnostic = result.get("roa_diagnostics", {})
        if (diagnostic.get("controller") != roa_mode
                or diagnostic.get("sampling_phase") != "pre_action"
                or diagnostic.get("velocity_units") != "m/s"
                or telemetry.get("roa_diagnostics") != diagnostic):
            raise EvaluationEvidenceError("ROA diagnostic mode/units/timing binding mismatch")
        scales = diagnostic.get("velocity_observation_scale")
        if (not isinstance(scales, list) or len(scales) not in (1, 3)
                or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0 for x in scales)):
            raise EvaluationEvidenceError("invalid ROA velocity observation scale")
        velocity_enabled = validate_roa_velocity_mode(diagnostic, inputs.get("effective_config"))
        try:
            required = set(roa_diagnostic_signals(roa_mode, velocity_enabled))
            from policy_evaluation_telemetry import ROA_SENSOR_DELAY_OPTION, ROA_SENSOR_DELAY_SIGNALS
            if ROA_SENSOR_DELAY_OPTION in scenario_contract["scenario_overrides"]:
                required.update(ROA_SENSOR_DELAY_SIGNALS)
        except ValueError as exc:
            raise EvaluationEvidenceError(str(exc)) from exc
        if not required.issubset(telemetry.get("required_signals", [])):
            raise EvaluationEvidenceError("ROA diagnostic signals must be required")
        for sample in telemetry.get("samples", []):
            for name in required:
                values = sample.get(name)
                if not isinstance(values, list) or not values or any(not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(x) for x in values):
                    raise EvaluationEvidenceError(f"invalid or missing ROA signal {name}")
            if sample[action_key] != sample[f"roa_{roa_mode}_action"]:
                raise EvaluationEvidenceError("executed action differs from selected ROA branch")
        expected = len(range(0, scenario_contract["duration_steps"], resource_mode["telemetry_stride"]))
        if len(telemetry.get("samples", [])) != expected:
            raise EvaluationEvidenceError("ROA diagnostic sample count mismatch")
        if any(not telemetry.get("signal_status", {}).get(name, {}).get("complete") for name in required):
            raise EvaluationEvidenceError("incomplete ROA diagnostic signals")
        if ROA_SENSOR_DELAY_OPTION in scenario_contract["scenario_overrides"]:
            validate_roa_sensor_delay(telemetry, scenario_contract["scenario_overrides"][ROA_SENSOR_DELAY_OPTION])
        from policy_evaluation_telemetry import ROA_FOOT_OPTION
        if ROA_FOOT_OPTION in scenario_contract["scenario_overrides"]:
            validate_roa_foot_ground(telemetry, scenario_contract["duration_steps"])

    dwaq_mode = scenario_contract["scenario_overrides"].get("evaluation.dwaq_mode")
    if dwaq_mode is not None:
        from policy_evaluation_telemetry import DWAQ_DIAGNOSTIC_SIGNALS
        if ((not native_lw and artifact["kind"] != "native") or (result["algorithm"] not in {"DwaqPPO", "AmpDwaqPPO"}
                if native_lw else evaluation["runner"] != "OnPolicyRunnerDwaq")):
            raise EvaluationEvidenceError("DWAQ diagnostics require native OnPolicyRunnerDwaq")
        if telemetry_reference is None:
            raise EvaluationEvidenceError("DWAQ diagnostics require telemetry")
        diagnostic = result.get("dwaq_diagnostics", {})
        if (diagnostic.get("controller") != dwaq_mode
                or diagnostic.get("sampling_phase") != "pre_action"
                or diagnostic.get("velocity_units") != "m/s"
                or telemetry.get("dwaq_diagnostics") != diagnostic):
            raise EvaluationEvidenceError("DWAQ diagnostic mode/units/timing binding mismatch")
        scales = diagnostic.get("velocity_observation_scale")
        if (not isinstance(scales, list) or len(scales) not in (1, 3)
                or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0 for x in scales)):
            raise EvaluationEvidenceError("invalid DWAQ velocity observation scale")
        required = set(DWAQ_DIAGNOSTIC_SIGNALS)
        if not required.issubset(telemetry.get("required_signals", [])):
            raise EvaluationEvidenceError("DWAQ diagnostic signals must be required")
        for sample in telemetry.get("samples", []):
            for name in required:
                values = sample.get(name)
                if not isinstance(values, list) or not values or any(not isinstance(x, (int, float)) or isinstance(x, bool) or not math.isfinite(x) for x in values):
                    raise EvaluationEvidenceError(f"invalid or missing DWAQ signal {name}")
            if sample[action_key] != sample[f"dwaq_{dwaq_mode}_action"]:
                raise EvaluationEvidenceError("executed action differs from selected DWAQ branch")
        expected = len(range(0, scenario_contract["duration_steps"], resource_mode["telemetry_stride"]))
        if len(telemetry.get("samples", [])) != expected:
            raise EvaluationEvidenceError("DWAQ diagnostic sample count mismatch")
        if any(not telemetry.get("signal_status", {}).get(name, {}).get("complete") for name in required):
            raise EvaluationEvidenceError("incomplete DWAQ diagnostic signals")

    if "evaluation.motion_mode" in scenario_contract["scenario_overrides"]:
        if telemetry_reference is None:
            raise EvaluationEvidenceError("motion diagnostics require telemetry")
        validate_motion_telemetry(result, telemetry, scenario_contract)

    return {
        "status": "valid",
        "result": result_reference,
        "checkpoint": checkpoint,
        "artifact": artifact_reference,
        "run_identity": bound_identity,
        "scenario_sha256": scenario["sha256"],
        "outputs": output_references,
    }


def validate_landing_pull_config(config):
    fields = {"delta_v_m_s", "angle_deg", "duration_s", "body_name", "point_b_m",
              "contact_threshold_n", "airborne_time_s", "geometry"}
    if not isinstance(config, dict) or set(config) != fields:
        raise EvaluationEvidenceError("invalid landing pull fields")
    for key in ("delta_v_m_s", "angle_deg", "duration_s", "contact_threshold_n", "airborne_time_s"):
        if type(config[key]) not in (int, float) or not math.isfinite(config[key]):
            raise EvaluationEvidenceError("nonfinite landing pull parameter")
    if (not 0 <= config["delta_v_m_s"] <= 2 or not 0 <= config["angle_deg"] <= 90
            or not 0 < config["duration_s"] <= .2 or config["contact_threshold_n"] <= 0
            or config["airborne_time_s"] < .005 or config["body_name"] != "base_link"):
        raise EvaluationEvidenceError("landing pull parameter out of bounded range")
    point = config["point_b_m"]
    if (not isinstance(point, list) or len(point) != 3
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in point)):
        raise EvaluationEvidenceError("invalid landing pull attachment point")
    _validate_reference(config["geometry"], label="pull attachment geometry")


def validate_roa_foot_ground(telemetry, duration):
    from policy_evaluation_telemetry import ROA_FOOT_NAMES

    probe = telemetry.get("foot_ground", {})
    dt = probe.get("physics_dt_s")
    records = probe.get("records", [])
    if (probe.get("feet") != list(ROA_FOOT_NAMES) or dt != 0.005 or telemetry.get("stride") != 1
            or telemetry.get("step_dt_seconds") != 4 * dt or len(records) != duration * 4):
        raise EvaluationEvidenceError("incomplete foot ground physics sampling")
    loaded = set()
    for i, row in enumerate(records):
        if (row.get("control_step"), row.get("substep")) != divmod(i, 4):
            raise EvaluationEvidenceError("misaligned foot ground substep")
        for foot in ROA_FOOT_NAMES:
            sample = row[foot]
            force, gap, speed = (sample[k] for k in ("normal_force_n", "sole_clearance_m", "contact_slip_speed_m_s"))
            if any(type(x) not in (int, float) or not math.isfinite(x) for x in (force, gap)) or force < 0:
                raise EvaluationEvidenceError("invalid foot ground force or clearance")
            if force > 0:
                loaded.add(foot)
                if type(speed) not in (int, float) or not math.isfinite(speed) or speed < 0:
                    raise EvaluationEvidenceError("invalid loaded foot slip speed")
            elif speed is not None:
                raise EvaluationEvidenceError("unloaded foot has a contact slip speed")
    if len(loaded) != 2:
        raise EvaluationEvidenceError("no measured ground loading for one or both feet in this walking trial")
    if "reward_comparison" in probe:
        _validate_foot_reward_comparison(probe, telemetry["step_dt_seconds"], duration)


def _validate_foot_reward_comparison(probe, dt, duration):
    """Recompute both weighted terms from the independent 5 ms USD/PhysX probe."""
    import numpy as np

    comparison = probe["reward_comparison"]
    feet = probe["feet"]
    if len(comparison["records"]) != duration or sorted(comparison["gait_feet"]) != sorted(feet):
        raise EvaluationEvidenceError("incomplete foot reward comparison")
    params = comparison["swing_params"]
    for i, row in enumerate(comparison["records"]):
        # IsaacLab computes rewards after the final physics substep and before resetting.
        sample = probe["records"][4 * i + 3]
        if row["control_step"] != i or type(row["episode_step"]) is not int or row["episode_step"] < 1:
            raise EvaluationEvidenceError("misaligned foot reward comparison")
        for key, ref_key, atol in (("load_n", "normal_force_n", .02), ("slip_m_s", "contact_slip_speed_m_s", 2e-5),
                                   ("clearance_m", "sole_clearance_m", 1e-4)):
            expected = [sample[foot][ref_key] or 0.0 for foot in feet]
            if len(row[key]) != len(feet) or not np.allclose(row[key], expected, atol=atol, rtol=1e-5):
                raise EvaluationEvidenceError(f"foot reward {key} differs from the ground probe at step {i}")
        slip = sum(sample[f]["contact_slip_speed_m_s"] for f in feet
                   if sample[f]["normal_force_n"] > comparison["slide_support_force"])
        scores = []
        for n, foot in enumerate(comparison["gait_feet"]):
            air = sample[foot]["normal_force_n"] <= params["support_force"]
            target = params["target_height"]
            if comparison["gait_params"] is not None:
                frequency, offset, duty = comparison["gait_params"]
                # Match the clock's float32 rounding at exact phase boundaries.
                phase = np.float32(row["episode_step"]) * np.float32(dt) * np.float32(frequency) % np.float32(1)
                phase = (phase + np.float32(n * offset)) % np.float32(1)
                if phase < duty:
                    continue
                target *= math.sin(math.pi * (float(phase) - duty) / (1 - duty))
            elif not air:
                continue
            gap = sample[foot]["sole_clearance_m"]
            scores.append(math.exp(-((gap - target) / params["std"]) ** 2) if air and gap > 0 else 0.0)
        clearance = sum(scores) / max(len(scores), 1) if math.dist(row["command"], (0, 0, 0)) > 0.1 else 0.0
        expected = np.array([slip, clearance]) * comparison["weights"]
        if len(row["weighted_terms"]) != 2 or not np.allclose(row["weighted_terms"], expected, atol=1e-3, rtol=1e-5):
            raise EvaluationEvidenceError(f"weighted foot rewards differ from the ground probe at step {i}")


def validate_motion_telemetry(result, telemetry, scenario):
    """Recompute motion metrics and verify timing/completeness beyond output hashes."""
    from policy_evaluation_telemetry import (
        MOTION_REQUIRED_SIGNALS, MOTION_VECTOR_WIDTHS, MOTION_JOINT_SIGNALS,
        MOTION_BODY_SIGNALS, summarize_motion_samples,
    )
    diagnostic = result.get("motion_diagnostics", {})
    resource = result["inputs"]["resource_mode"]
    modes = (resource.get("idle_gpu_required"), resource.get("training_overlap"))
    native = diagnostic.get("native_format") == 1
    if (result.get("artifact") not in (("native", "jit", "onnx") if native else ("native",))
            or result.get("runner") != "OnPolicyRunner"
            or scenario["num_envs"] != 1 or scenario["command_schedule"]
            or resource.get("telemetry_stride") != 1 or (resource.get("video_requested") and (not native or modes != (True, False)))
            or any(type(value) is not bool for value in modes)
            or modes not in ((True, False), (False, True))
            or (resource.get("training_overlap") and scenario["duration_steps"] > 2000)):
        raise EvaluationEvidenceError("invalid motion evaluation resource contract")
    if (diagnostic != telemetry.get("motion_diagnostics")
            or diagnostic.get("mode") != scenario["scenario_overrides"]["evaluation.motion_mode"]
            or diagnostic.get("sampling_phase") != "post_physics_pre_reset"):
        raise EvaluationEvidenceError("motion diagnostic binding/timing mismatch")
    motion = _validate_reference(diagnostic.get("motion_file"), label="reference motion")
    if motion["sha256"] != scenario["scenario_overrides"]["evaluation.motion_sha256"]:
        raise EvaluationEvidenceError("motion data SHA-256 differs from scenario")
    count = diagnostic.get("frame_count")
    if type(count) is not int or count < 2:
        raise EvaluationEvidenceError("invalid motion frame count")
    import numpy as np
    with np.load(motion["path"], allow_pickle=False) as reference:
        if count != len(reference["joint_pos"]) or diagnostic.get("fps") != float(reference["fps"].item()):
            raise EvaluationEvidenceError("motion frame count/fps differs from bound data")
    dt = telemetry.get("step_dt_seconds")
    if type(dt) not in (int, float) or not math.isclose(dt * diagnostic["fps"], 1.0, abs_tol=1e-6):
        raise EvaluationEvidenceError("motion fps/control timestep mismatch")
    samples = telemetry.get("samples", [])
    if len(samples) != scenario["duration_steps"]:
        raise EvaluationEvidenceError("motion sample count mismatch")
    requested_action_mode = scenario["scenario_overrides"].get("evaluation.motion_action_mode", "mean")
    action_sampling = diagnostic.get("action_sampling")
    legacy_mean = action_sampling is None and "evaluation.motion_action_mode" not in scenario["scenario_overrides"]
    if diagnostic.get("native_format") == 1:
        from policy_evaluation_telemetry import validate_native_motion

        manifest = _validate_reference(diagnostic.get("conversion_manifest"), label="motion conversion manifest")
        checkpoint = _validate_reference(result["inputs"]["checkpoint"], label="native motion checkpoint")
        try:
            validate_native_motion(result, telemetry, scenario, motion, manifest, checkpoint)
        except (ValueError, KeyError, TypeError, RuntimeError, IndexError, AssertionError, OSError) as exc:
            raise EvaluationEvidenceError(f"invalid native motion evidence: {exc}") from exc
    elif not legacy_mean:
        if not isinstance(action_sampling, dict) or action_sampling.get("mode") != requested_action_mode:
            raise EvaluationEvidenceError("motion action sampling mode differs from scenario")
        if requested_action_mode == "mean":
            if action_sampling != {"mode": "mean"}:
                raise EvaluationEvidenceError("mean motion actions must not claim sampled noise")
        else:
            std = action_sampling.get("action_std")
            checkpoint = result.get("inputs", {}).get("checkpoint", {})
            if (set(action_sampling) != {"mode", "distribution", "std_source", "checkpoint_sha256",
                                        "noise_std_type", "action_std"}
                    or action_sampling.get("distribution") != "Normal"
                    or action_sampling.get("std_source") != "checkpoint"
                    or action_sampling.get("noise_std_type") not in ("scalar", "log")
                    or not re.fullmatch(r"[0-9a-f]{64}", str(action_sampling.get("checkpoint_sha256", "")))
                    or action_sampling.get("checkpoint_sha256") != checkpoint.get("sha256")
                    or not isinstance(std, list) or not std
                    or not samples or len(std) != len(samples[0].get("action", []))
                    or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in std)):
                raise EvaluationEvidenceError("invalid checkpoint-bound motion action standard deviations")
            bound_checkpoint = _validate_reference(checkpoint, label="motion action checkpoint")
            try:
                import torch
                state = torch.load(bound_checkpoint["path"], map_location="cpu", weights_only=True)["model_state_dict"]
                saved_std = state["std" if action_sampling["noise_std_type"] == "scalar" else "log_std"]
                if not isinstance(saved_std, torch.Tensor) or saved_std.ndim != 1:
                    raise ValueError("checkpoint action std must be a vector")
                if action_sampling["noise_std_type"] == "log":
                    saved_std = saved_std.exp()
                recorded_std = torch.tensor(std, dtype=torch.float64)
                if (saved_std.shape != recorded_std.shape
                        or not torch.allclose(saved_std.to(torch.float64), recorded_std, rtol=1e-6, atol=1e-8)):
                    raise ValueError("recorded action std differs from checkpoint")
            except Exception as exc:
                raise EvaluationEvidenceError(f"motion action checkpoint std verification failed: {exc}") from exc
    if (telemetry.get("telemetry_status") != "complete"
            or result.get("telemetry_status") != "complete"
            or not MOTION_REQUIRED_SIGNALS.issubset(telemetry.get("required_signals", []))):
        raise EvaluationEvidenceError("incomplete motion telemetry")
    for name in MOTION_REQUIRED_SIGNALS:
        status = telemetry.get("signal_status", {}).get(name, {})
        if (not status.get("complete") or not status.get("required")
                or status.get("sample_count") != len(samples)
                or status.get("expected_sample_count") != len(samples) or status.get("error_count") != 0):
            raise EvaluationEvidenceError(f"incomplete motion signal: {name}")
    names = telemetry.get("joint_names", [])
    bodies = diagnostic.get("body_names", [])
    contacts = diagnostic.get("contact_body_names", [])
    if (not names or len(set(names)) != len(names) or not bodies or
            contacts != ["right_foot_link", "left_foot_link", "right_wheel_link", "left_wheel_link"]):
        raise EvaluationEvidenceError("invalid motion joint/body/contact names")
    widths = {**MOTION_VECTOR_WIDTHS, **{name: len(names) for name in MOTION_JOINT_SIGNALS},
              **{name: len(bodies) * width for name, width in MOTION_BODY_SIGNALS.items()},
              "command": 2 * len(names), "action": len(names), "contact_forces_w": 3 * len(contacts)}
    previous = None
    for i, sample in enumerate(samples):
        if sample.get("step") != i or not MOTION_REQUIRED_SIGNALS.issubset(sample):
            raise EvaluationEvidenceError("missing/out-of-order motion sample")
        stamp = sample.get("sim_time_seconds")
        if type(stamp) not in (int, float) or not math.isclose(stamp, (i + 1) * dt, abs_tol=1e-9):
            raise EvaluationEvidenceError("motion sample time mismatch")
        for name, width in widths.items():
            values = sample.get(name)
            if (not isinstance(values, list) or len(values) != width or
                    any(type(v) not in (float, int) or not math.isfinite(v) for v in values)):
                raise EvaluationEvidenceError(f"invalid motion vector: {name}")
        for name in ("frame_index", "episode_start_frame", "episode_id"):
            if type(sample[name]) is not int or sample[name] < 0:
                raise EvaluationEvidenceError("invalid motion episode/frame index")
        if not sample["episode_start_frame"] <= sample["frame_index"] < count:
            raise EvaluationEvidenceError("motion frame outside episode range")
        if diagnostic["mode"] != "randomized_phase" and sample["episode_start_frame"] != 0:
            raise EvaluationEvidenceError("fixed-start motion episode did not start at zero")
        terms = sample["termination_terms"]
        if (not isinstance(terms, dict) or "motion_finished" not in terms
                or any(type(v) is not bool for v in terms.values())
                or type(sample["done"]) is not bool or type(sample["timeout"]) is not bool
                or sample["done"] != any(terms.values())
                or sample["timeout"] != (terms.get("time_out", False) or terms["motion_finished"])):
            raise EvaluationEvidenceError("inconsistent motion termination signals")
        if terms["motion_finished"] != (sample["frame_index"] == count - 1):
            raise EvaluationEvidenceError("motion end does not match final reference frame")
        if type(sample["reward"]) not in (float, int) or not math.isfinite(sample["reward"]):
            raise EvaluationEvidenceError("nonfinite motion reward")
        if previous is None or previous["done"]:
            if (sample["frame_index"] != sample["episode_start_frame"] or
                    sample["episode_id"] != (0 if previous is None else previous["episode_id"] + 1)):
                raise EvaluationEvidenceError("inconsistent motion episode start")
        elif (sample["frame_index"] != previous["frame_index"] + 1 or
              sample["episode_id"] != previous["episode_id"] or
              sample["episode_start_frame"] != previous["episode_start_frame"]):
            raise EvaluationEvidenceError("motion reference skipped or episode changed without reset")
        previous = sample
    computed = summarize_motion_samples(samples, names, telemetry["joint_effort_limits"])
    for name, value in computed.items():
        actual = result.get("metrics", {}).get(name)
        if type(actual) not in (int, float) or not math.isclose(actual, value, rel_tol=1e-10, abs_tol=1e-12):
            raise EvaluationEvidenceError(f"motion metric differs from telemetry: {name}")
    validate_motion_physics(result, telemetry, scenario)
    validate_motion_ground_contacts(telemetry, scenario)
    validate_landing_pull_telemetry(result, telemetry, scenario)


def validate_motion_ground_contacts(telemetry, scenario):
    """Require a complete normal-force balance with only robot and ground colliders."""
    enabled = scenario["scenario_overrides"].get("evaluation.motion_ground_contacts", False)
    diagnostic = telemetry["motion_diagnostics"].get("ground_contacts")
    samples = telemetry.get("physics_samples", [])
    fields = ("ground_contact_forces_w", "body_net_contact_forces_w",
              "robot_self_contact_forces_w", "ground_contact_body_positions_w")
    if not enabled:
        if diagnostic is not None or any(any(k in s for k in fields) for s in samples):
            raise EvaluationEvidenceError("unbound motion ground contacts")
        return
    if (not isinstance(diagnostic, dict) or diagnostic.get("version") != 1
            or diagnostic.get("body_names") != list(MOTION_GROUND_CONTACT_BODIES)
            or diagnostic.get("sampling_phase") != "after_scene_update_before_reset"
            or diagnostic.get("sensor_type") != "net_minus_robot_self_contacts"
            or diagnostic.get("terrain_type") != "plane"
            or diagnostic.get("contact_positions_available") is not False
            or diagnostic.get("self_filter_prim_paths_expr") != ["/World/envs/env_.*/Robot/.*"]):
        raise EvaluationEvidenceError("invalid motion ground-contact diagnostics")
    ground = diagnostic.get("ground_prim_path")
    robot = diagnostic.get("robot_prim_path")
    colliders = diagnostic.get("scene_collision_prim_paths")
    if (not isinstance(ground, str) or not ground.startswith("/World/")
            or robot != "/World/envs/env_0/Robot" or not samples
            or not isinstance(colliders, list) or not colliders
            or any(not isinstance(v, str) or not any(v.startswith(root + "/") or v == root
                       for root in (ground, robot)) for v in colliders)
            or not any(v.startswith(ground + "/") for v in colliders)):
        raise EvaluationEvidenceError("force balance requires only robot and ground colliders")
    for sample in samples:
        for name in fields:
            values = sample.get(name)
            if (not isinstance(values, list) or len(values) != 12
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)):
                raise EvaluationEvidenceError(f"invalid ground-contact signal: {name}")
        for ground_force, net, self_force in zip(*(sample[name] for name in fields[:3])):
            if not math.isclose(ground_force, net - self_force, rel_tol=1e-6, abs_tol=1e-4):
                raise EvaluationEvidenceError("ground force differs from net minus self contact")
        forces = sample[fields[0]]
        if any(abs(forces[i]) > .05 for i in range(12) if i % 3 != 2) or min(forces[2::3]) < -.05:
            raise EvaluationEvidenceError("residual contact force is inconsistent with a horizontal plane")
        error = sample.get("body_net_sensor_crosscheck_max_abs_error_n")
        if type(error) not in (int, float) or not math.isfinite(error) or not 0 <= error <= .01:
            raise EvaluationEvidenceError("body contact force views disagree")


def validate_landing_pull_telemetry(result, telemetry, scenario):
    from policy_evaluation_telemetry import LandingPullPulse, summarize_landing_pull
    import numpy as np

    config = scenario["scenario_overrides"].get("evaluation.landing_pull")
    if config is None:
        if "landing_pull" in result or "landing_pull" in telemetry:
            raise EvaluationEvidenceError("unbound landing pull telemetry")
        return
    validate_landing_pull_config(config)
    dt = telemetry["motion_diagnostics"]["physics_window"]["physics_dt_seconds"]
    window = scenario["scenario_overrides"]["evaluation.motion_physics_window"]
    if window != [0, telemetry["motion_diagnostics"]["frame_count"] - 1]:
        raise EvaluationEvidenceError("landing pull requires all motion physics substeps")
    diagnostic = telemetry.get("landing_pull", {})
    if diagnostic != result.get("landing_pull") or diagnostic.get("config") != config:
        raise EvaluationEvidenceError("landing pull binding mismatch")
    mass = diagnostic.get("total_mass_kg")
    runtime = telemetry["motion_diagnostics"]["initial_runtime"]
    if type(mass) not in (float, int) or not mass > 0 or not math.isclose(mass, sum(runtime["masses_kg"]), abs_tol=1e-6):
        raise EvaluationEvidenceError("landing pull mass mismatch")
    scheduler = LandingPullPulse(config, dt)
    records = telemetry["physics_samples"]
    heading = np.asarray(diagnostic["forward_w"])
    if heading.shape != (3,) or not np.all(np.isfinite(heading)) or not math.isclose(np.linalg.norm(heading), 1., abs_tol=1e-6) or abs(heading[2]) > 1e-6:
        raise EvaluationEvidenceError("invalid pull forward direction")
    angle = math.radians(config["angle_deg"])
    force = mass * config["delta_v_m_s"] / config["duration_s"] * (heading * math.cos(angle) + np.array([0, 0, math.sin(angle)]))
    widths = {"pull_forward_w": 3, "pull_force_w": 3, "pull_torque_w": 3, "pull_point_w": 3,
              "pull_body_com_w": 3, "root_position_w": 3, "root_linear_velocity_w": 3,
              "root_quaternion_w": 4, "joint_position_target": len(telemetry["joint_names"]),
              "joint_velocity_target": len(telemetry["joint_names"])}
    for r in records:
        for key, width in widths.items():
            a = r.get(key)
            if not isinstance(a, list) or len(a) != width or not np.all(np.isfinite(a)):
                raise EvaluationEvidenceError(f"invalid landing pull signal {key}")
        active = scheduler.active(r["physics_step"], r["episode_id"])
        expected_force = force if active else np.zeros(3)
        if (type(r.get("pull_active")) is not bool or r["pull_active"] != active
                or not np.allclose(r["pull_forward_w"], heading, atol=1e-7, rtol=0)
                or not np.allclose(r["pull_force_w"], expected_force, atol=1e-4, rtol=1e-6)
                or not np.allclose(r["pull_torque_w"], np.cross(np.asarray(r["pull_point_w"]) - r["pull_body_com_w"], expected_force), atol=1e-4, rtol=1e-6)):
            raise EvaluationEvidenceError("landing pull force/torque/schedule mismatch")
        scheduler.observe(r["physics_step"], r["episode_id"], np.asarray(r["contact_forces_w"]).reshape(4, 3)[:, 2])
    if diagnostic.get("summary") != summarize_landing_pull(records, config, dt):
        raise EvaluationEvidenceError("landing pull summary differs from telemetry")


def validate_motion_physics(result, telemetry, scenario):
    """Require every substep of every observed window, including terminal steps."""
    from policy_evaluation_telemetry import (
        MOTION_PHYSICS_VECTOR_WIDTHS, MOTION_PHYSICS_JOINT_SIGNALS, summarize_motion_physics,
    )
    window = scenario["scenario_overrides"].get("evaluation.motion_physics_window")
    diagnostic = telemetry["motion_diagnostics"].get("physics_window")
    if window is None:
        if diagnostic is not None or "physics_samples" in telemetry or "physics_window_metrics" in result:
            raise EvaluationEvidenceError("unbound motion physics telemetry")
        return
    if not isinstance(diagnostic, dict):
        raise EvaluationEvidenceError("missing motion physics diagnostics")
    dt = diagnostic.get("physics_dt_seconds")
    decimation = diagnostic.get("decimation")
    if (diagnostic.get("frame_range_inclusive") != window
            or window[1] >= telemetry["motion_diagnostics"]["frame_count"]
            or type(dt) not in (int, float) or not math.isclose(dt, .005, abs_tol=1e-12)
            or type(decimation) is not int or decimation <= 0
            or not math.isclose(dt * decimation, telemetry["step_dt_seconds"], abs_tol=1e-12)
            or diagnostic.get("sampling_phase") != "after_scene_update_before_reset"
            or diagnostic.get("wheel_body_names") != ["right_wheel_link", "left_wheel_link"]):
        raise EvaluationEvidenceError("motion physics timing/window mismatch")
    control = [s for s in telemetry["samples"] if window[0] <= s["frame_index"] <= window[1]]
    samples = telemetry.get("physics_samples")
    if not isinstance(samples, list) or len(samples) != len(control) * decimation:
        raise EvaluationEvidenceError("missing motion physics samples")
    widths = {**MOTION_PHYSICS_VECTOR_WIDTHS,
              **{k: len(telemetry["joint_names"]) for k in MOTION_PHYSICS_JOINT_SIGNALS}}
    previous = None
    for i, sample in enumerate(samples):
        parent = control[i // decimation]
        substep = i % decimation
        physics_step = parent["step"] * decimation + substep
        expected = {"control_step": parent["step"], "substep": substep, "physics_step": physics_step,
                    **{k: parent[k] for k in ("frame_index", "episode_id", "episode_start_frame")}}
        if any(type(sample.get(k)) is not int or sample[k] != v for k, v in expected.items()):
            raise EvaluationEvidenceError("out-of-order/reset-misaligned motion physics sample")
        stamp = sample.get("sim_time_seconds")
        if type(stamp) not in (int, float) or not math.isclose(stamp, (physics_step + 1) * dt, abs_tol=1e-9):
            raise EvaluationEvidenceError("motion physics timestamp mismatch")
        for name, width in widths.items():
            values = sample.get(name)
            if (not isinstance(values, list) or len(values) != width
                    or any(type(v) not in (int, float) or not math.isfinite(v) for v in values)):
                raise EvaluationEvidenceError(f"invalid motion physics signal: {name}")
        if previous is not None and previous["episode_id"] == sample["episode_id"] and previous["physics_step"] + 1 == physics_step:
            if sample["wheel_center_velocity_before_w"] != previous["wheel_center_velocity_w"]:
                raise EvaluationEvidenceError("motion physics before/after velocity discontinuity")
        if substep == decimation - 1:
            for name in ("contact_forces_w", "applied_torque", "computed_torque", "joint_velocity"):
                if sample[name] != parent[name]:
                    raise EvaluationEvidenceError(f"physics/control endpoint mismatch: {name}")
        previous = sample
    expected_metrics = summarize_motion_physics(samples, telemetry["joint_effort_limits"], dt)
    if result.get("physics_window_metrics") != expected_metrics:
        raise EvaluationEvidenceError("motion physics metrics differ from telemetry")


def validate_lw_video(result, telemetry, scenario):
    """Bind the decoded, hashed video to the same pre-reset transitions and camera request."""
    ref = result["outputs"]["video"]
    mode = result["inputs"]["resource_mode"]
    if ref is None:
        if (mode.get("video_requested") or mode.get("follow_robot_camera") or "camera_offset_m" in mode
                or result.get("video_path") or "video" in result or "video" in telemetry):
            raise EvaluationEvidenceError("unexpected LW video metadata")
        return
    from evaluation.video import video_metadata

    try:
        if (mode["video_requested"] is not True or mode["follow_robot_camera"] is not True
                or mode["idle_gpu_required"] is not True or mode["training_overlap"] is not False
                or not re.fullmatch(r"cuda:\d+", mode["device"])
                or scenario["num_envs"] != 1 or mode["num_envs"] != 1
                or mode["telemetry_env_index"] != 0 or telemetry["environment_index"] != 0
                or mode["telemetry_stride"] != 1 or result["video_path"] != ref["path"]):
            raise EvaluationEvidenceError("inconsistent LW video resources")
        expected = video_metadata(mode["camera_offset_m"], 1 / telemetry["step_dt_seconds"],
                                  scenario["duration_steps"], ref["sha256"])
        if (result["video"] != expected or telemetry["video"] != expected
                or type(result["video"]["frames"]) is not int
                or telemetry.get("motion_diagnostics", telemetry)["sampling_phase"] != expected["sampling_phase"]):
            raise EvaluationEvidenceError("LW video does not match the telemetry or file hash")
    except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
        raise EvaluationEvidenceError(f"invalid LW video evidence: {exc}") from exc


def validate_lw_transition_data(result, telemetry, scenario):
    """Check the same physical and temporal invariants on a live result or an offline receipt."""
    from policy_evaluation_telemetry import TELEMETRY_SIGNALS, ROA_SENSOR_DELAY_OPTION, ROA_FOOT_OPTION

    duration = scenario["duration_steps"]
    population = scenario["num_envs"]
    total = duration * population
    if (result.get("inputs") != telemetry.get("inputs")
            or type(telemetry.get("environment_index")) is not int
            or not 0 <= telemetry["environment_index"] < population):
        raise EvaluationEvidenceError("invalid LW input or environment binding")
    if (telemetry.get("stride") != 1 or telemetry.get("quaternion_order") != "xyzw"
            or telemetry.get("sampling_phase") != "post_physics_pre_reset"
            or len(telemetry.get("samples", [])) != duration or result.get("control_steps") != duration
            or result.get("physics") not in ("ovphysx", "newton_mjwarp")
            or result.get("physics_steps") != duration * 4
            or result.get("physics_dt_s") != .005 or telemetry.get("step_dt_seconds") != .02):
        raise EvaluationEvidenceError("invalid LW timing or transition count")
    if (result.get("telemetry_status") != "complete" or telemetry.get("telemetry_status") != "complete"
            or result.get("telemetry_required_for_complete_assessment") is not True
            or telemetry.get("telemetry_required_for_complete_assessment") is not True
            or telemetry.get("missing_required_signals") != [] or result.get("missing_required_signals") != []):
        raise EvaluationEvidenceError("incomplete LW telemetry")
    endings, timeouts = result.get("endings"), result.get("timeouts")
    metrics = result.get("metrics", {})
    if (type(endings) is not int or type(timeouts) is not int or not 0 <= timeouts <= endings <= total
            or metrics.get("termination_rate") != (endings - timeouts) / total
            or metrics.get("timeout_rate") != timeouts / total):
        raise EvaluationEvidenceError("invalid LW termination totals")
    limits = result.get("joint_limit_evidence", {})
    jitter = result.get("body_jitter_evidence", {})
    if (limits.get("sample_count") != total * 10 or jitter.get("step_dt_seconds") != telemetry["step_dt_seconds"]
            or jitter.get("whole_run", {}).get("vertical_velocity", {}).get("sample_count") != total
            or any(metrics.get(k) != v for report in (jitter, limits) for k, v in report["metrics"].items())):
        raise EvaluationEvidenceError("LW joint or body statistics mismatch")
    required = set(TELEMETRY_SIGNALS) | {"episode_step", "applied_action", "foot_ground"}
    deployment = result.get("deployment")
    if deployment is not None:
        from policy_evaluation_telemetry import DEPLOYMENT_SIGNALS
        from evaluation.contracts import MAX_ERROR

        required.update(DEPLOYMENT_SIGNALS)
        limit = deployment.get("limit")
        if (telemetry.get("deployment") != deployment or deployment.get("kind") not in ("jit", "onnx")
                or deployment.get("device") != "cpu" or type(deployment.get("sample_count")) is not int
                or deployment["sample_count"] != total or not re.fullmatch(r"cpu|cuda:\d+", deployment.get("reference_device", ""))
                or type(limit) not in (float, int) or not 0 <= limit <= MAX_ERROR
                or not re.fullmatch("[0-9a-f]{64}", deployment.get("artifact_sha256", ""))
                or not result.get("metric_availability", {}).get("max_abs_action_error", {}).get("complete")):
            raise EvaluationEvidenceError("invalid deployment binding or action error coverage")
        peak = 0.0
    elif "deployment" in telemetry or "max_abs_action_error" in metrics:
        raise EvaluationEvidenceError("unexpected deployment metrics for Native")
    if not required.issubset(telemetry["required_signals"]):
        raise EvaluationEvidenceError("missing required LW signals")
    joint_names = telemetry["joint_names"]
    if len(set(joint_names)) != 10 or len(joint_names) != 10:
        raise EvaluationEvidenceError("invalid LW joint names")
    for name in telemetry["required_signals"]:
        status = telemetry["signal_status"].get(name, {})
        count = 1 if name in ("joint_names", "joint_effort_limits", "joint_velocity_limits") else duration
        if not status.get("complete") or status.get("sample_count") != count or status.get("error_count") != 0:
            raise EvaluationEvidenceError(f"incomplete LW signal: {name}")

    def vector(row, name, size):
        values = row.get(name)
        if (not isinstance(values, list) or len(values) != size
                or any(type(v) not in (float, int) or not math.isfinite(v) for v in values)):
            raise EvaluationEvidenceError(f"invalid LW vector: {name}")
        return values

    for name in ("joint_effort_limits", "joint_velocity_limits"):
        if min(vector(telemetry, name, 10)) <= 0:
            raise EvaluationEvidenceError("invalid LW joint limit")
    segments = iter(scenario["command_schedule"])
    segment = next(segments, None)
    options = scenario["scenario_overrides"]
    if result.get("telemetry") != {k: telemetry.get(k) for k in (
            "telemetry_status", "telemetry_required_for_complete_assessment", "required_signals",
            "missing_required_signals", "signal_status")}:
        raise EvaluationEvidenceError("LW signal status binding mismatch")
    if telemetry.get("contact_links") not in (["left_foot_link", "right_foot_link"],
                                               ["left_wheel_link", "right_wheel_link"]):
        raise EvaluationEvidenceError("LW foot or wheel link order mismatch")
    task = result.get("evaluation", {}).get("task") or result.get("inputs", {}).get("task")
    if task and ("-wheel-" in task) != (telemetry["contact_links"][0] == "left_wheel_link"):
        raise EvaluationEvidenceError("LW contact links differ from the task")
    from policy_evaluation_telemetry import DWAQ_DIAGNOSTIC_SIGNALS, ROA_SENSOR_DELAY_SIGNALS, roa_diagnostic_signals
    diagnostics = set()
    if "evaluation.roa_mode" in options:
        mode = options["evaluation.roa_mode"]
        flags = result.get("roa_diagnostics", {})
        diagnostics.update(roa_diagnostic_signals(mode, flags.get("use_velocity_estimation")))
        if ROA_SENSOR_DELAY_OPTION in options:
            diagnostics.update(ROA_SENSOR_DELAY_SIGNALS)
    if "evaluation.dwaq_mode" in options:
        diagnostics.update(DWAQ_DIAGNOSTIC_SIGNALS)
    for kind in ("roa", "dwaq"):
        controller = options.get(f"evaluation.{kind}_mode")
        if controller is None:
            continue
        key = f"{kind}_diagnostics"
        diagnostic = result.get(key, {})
        heading = result.get("algorithm") in {"AmpDwaqPPO", "AmpRoaPPO"}
        if (diagnostic != telemetry.get(key) or diagnostic.get("controller") != controller
                or diagnostic.get("sampling_phase") != "pre_action" or diagnostic.get("velocity_units") != "m/s"
                or diagnostic.get("velocity_frame") != ("base_link_origin_heading" if heading else "root_body")
                or diagnostic.get("velocity_offset") != (471 if heading else 39 if "-wheel-" in (task or "") else 41)):
            raise EvaluationEvidenceError("LW diagnostic timing, controller or velocity layout mismatch")
    if not diagnostics.issubset(telemetry["required_signals"]):
        raise EvaluationEvidenceError("missing required LW diagnostic signals")
    previous = None
    recorded_endings = recorded_timeouts = 0
    for step, row in enumerate(telemetry["samples"]):
        for name in diagnostics:
            if not isinstance(row.get(name), list) or not row[name]:
                raise EvaluationEvidenceError(f"missing LW diagnostic: {name}")
            width = 10 if name.endswith("_action") else 3 if name.endswith("_velocity_b") else len(
                telemetry["samples"][0][name])
            vector(row, name, width)
        if (row.get("step") != step or type(row.get("done")) is not bool or type(row.get("timeout")) is not bool
                or row["timeout"] and not row["done"] or type(row.get("episode_step")) is not int
                or row["episode_step"] < 1 or type(row.get("reward")) not in (float, int)
                or not math.isfinite(row["reward"])):
            raise EvaluationEvidenceError("invalid LW step, reward or termination")
        if row["done"]:
            vector(row, "reset_root_position_w", 3)
        recorded_endings += row["done"]
        recorded_timeouts += row["timeout"]
        if previous is None or previous["done"]:
            # A synthetic timeout can be injected on the first action of an episode.
            if row.get("action_delta") is not None or (row["episode_step"] != 1 and not row["timeout"]):
                raise EvaluationEvidenceError("invalid first action or episode step after reset")
        else:
            delta = vector(row, "action_delta", 10)
            if any(not math.isclose(d, a-b, abs_tol=1e-6, rel_tol=1e-6)
                   for d, a, b in zip(delta, row["action"], previous["action"], strict=True)):
                raise EvaluationEvidenceError("action difference mismatch")
        previous = row
        for name in ("command", "root_position_w", "root_linear_velocity_b", "root_angular_velocity_b",
                     "projected_gravity_b"):
            vector(row, name, 3)
        if abs(math.hypot(*vector(row, "root_quaternion_w", 4))-1) > 1e-4:
            raise EvaluationEvidenceError("invalid LW quaternion")
        for name in ("action", "applied_action", "applied_torque", "joint_position", "joint_velocity"):
            vector(row, name, 10)
        if segment:
            if step > segment["end_step"]:
                segment = next(segments)
            if any(not math.isclose(a, b, abs_tol=1e-6, rel_tol=1e-6)
                   for a, b in zip(row["command"], segment["command"], strict=True)):
                raise EvaluationEvidenceError("command schedule mismatch")
        for link in telemetry["contact_links"]:
            measurement = row["foot_ground"][link]
            load, gap, slip = (measurement[k] for k in ("normal_force_n", "sole_clearance_m", "contact_slip_speed_m_s"))
            if (not math.isfinite(load) or load < 0 or not math.isfinite(gap)
                    or (slip is not None if not load else slip is None or not math.isfinite(slip) or slip < 0)):
                raise EvaluationEvidenceError("invalid LW contact, slip or clearance")
        reference = row["action"]
        if deployment is not None:
            reference = vector(row, "native_action", 10)
            errors = vector(row, "action_error", 10)
            worst = row.get("max_abs_action_error_all_envs")
            if (type(worst) not in (float, int) or not max(map(abs, errors)) <= worst <= limit
                    or population == 1 and worst != max(map(abs, errors))
                    or any(not math.isclose(err, a-b, abs_tol=1e-10, rel_tol=1e-6)
                           for err, a, b in zip(errors, row["action"], reference, strict=True))):
                raise EvaluationEvidenceError("incorrect deployment action error")
            peak = max(peak, worst)
        for kind in ("roa", "dwaq"):
            controller = options.get(f"evaluation.{kind}_mode")
            if controller and row.get(f"{kind}_{controller}_action") != reference:
                raise EvaluationEvidenceError("selected controller action mismatch")
    if deployment is not None and (type(metrics.get("max_abs_action_error")) not in (float, int)
                                   or metrics["max_abs_action_error"] != peak):
        raise EvaluationEvidenceError("incorrect deployment peak action error")
    if (not recorded_timeouts <= timeouts <= recorded_timeouts + total - duration
            or not recorded_endings <= endings <= recorded_endings + total - duration):
        raise EvaluationEvidenceError("recorded LW terminations conflict with totals")
    if ROA_SENSOR_DELAY_OPTION in options:
        validate_roa_sensor_delay(telemetry, options[ROA_SENSOR_DELAY_OPTION])
    if ROA_FOOT_OPTION in options:
        validate_roa_foot_ground(telemetry, duration)
    canonical_json(result)
    canonical_json(telemetry)
