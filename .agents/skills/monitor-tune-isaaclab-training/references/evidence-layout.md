# Policy-tuning evidence layout

## Default: version 2 evaluation batches

```text
learnings/policy_tuning/<task>/<run-id>/
  index.md                         # mutable, regenerable navigation only
  provenance/
    context-<file-sha256>.json      # training identity v2, no scenario
    config-<file-sha256>.json       # effective config v2, no identity hash
    source-<file-sha256>.json       # exact evaluator source snapshot
    scenario-<file-sha256>.json     # contract plus source snapshot reference
  evaluations/<batch-id>/
    contract.json                  # finite execution input, executed batches only
    manifest.json                  # sealed cases/outcomes/refs, published last
    report.md                      # one human report for the question
    raw/<attempt-id>/
      result.json                  # completed result v3, layout_version 2
      telemetry.json.gz            # telemetry v4, gzip mtime=0, full precision
      video.mp4                    # only if requested
      console.log                  # one log per attempted case, including failures
      .attempt-used                # persistent reservation, never reuse this ID
  events/<timestamp>__<event-id>.json # v5 batch event
  evidence/                        # existing monitoring and lifecycle producers
    training/                      # only when training summaries are needed
    checkpoint_selection/
    export/
```

The lifecycle directory names stay compatible with the existing selection/export
receipt protocols; they accept both provenance schemas through one shared path
validator. No historical migration, deletion, recompression or rewritten receipts.
New batch layout is explicit (`layout_version: 2`); result/telemetry/context/config
versions distinguish contracts. Historical result v2, v1 identities/configs,
older events and complete export v4 bundles retain their original hash and
scope checks. Export receipt v3 is retired. Evaluation result v3 with
telemetry v4 remains supported.

`index.md` is the only replaceable generated output. Never reference its hash from
an immutable event. Rebuild it with `summarize_evaluation_batch.py --run-root
"$RUN_ROOT" --index-only`. Finished batch reports/manifests are immutable. Include
all completed, failed and not-run cases in one manifest; recommendations and
optional plot/video links belong in its report. Avoid parallel `summary.json` or
per-case prose. Training log summaries remain separate machine evidence when needed.

## LW Native motion evaluation

On Isaac Lab 3.1, the exact tracking task IDs are
`RobotLab-Isaac-BeyondMimic-Flat-LW-leg-v0` and
`RobotLab-Isaac-BeyondMimic-Flat-LW-wheel-v0`. Use the native Python
interpreter and the same immutable batch layout as LW velocity. Require a
version 2 training context, both effective YAML files, OnPolicyRunner/PPO and
the RSL-RL 6.x actor from that run. Motion evaluator source v6 includes
the motion reader, command, mirror map, deployment contract, exporters,
artifact loader, video recorder and diagnostics. A mixed batch shares one
source snapshot. Read v5 source snapshots only for prior Native telemetry.

Use one environment, an empty command schedule and telemetry stride 1.
Choose one explicit scenario mode and bind
`evaluation.motion_sha256` to the actual 50 Hz NPZ. Its sibling conversion
manifest supplies joint and body ordering and is also hashed.

| `evaluation.motion_mode` | Start | Randomization |
|---|---|---|
| `nominal_start` | Frame zero | No noise, delays or reset and startup randomization |
| `randomized_start` | Frame zero | Training defaults |
| `randomized_phase` | Adaptive reference sampling | Training defaults |

`evaluation.motion_action_mode` defaults to `mean`. Use `sample` only for the
Native frozen Gaussian policy. Record the learned parameter, clamped standard
deviation, actor input, mean, selected action and action applied by the
environment. Replaying the mean verifies the network on the realized noisy
observations. It does not reproduce a random draw.

For `artifact_kind` of `jit` or `onnx`, include the exact path and SHA-256 in
`export_receipt` for the [v6 motion export](policy-export.md#lw-motion-on-isaac-lab-31).
Keep the checkpoint as the Native reference. The artifact drives the environment.
Record `native_action`, `policy_action`, their signed difference (artifact minus
Native) and the maximum absolute error for each step. Check the maximum against
the receipt limit, at most 1e-5. Compare closed-loop behavior separately from
same-input parity. Mixed batches support side-by-side inspection. Keep advisory
comparisons homogeneous in artifact kind.

Set `video` to true only with idle CUDA and the environment-zero robot follow
camera. Verify a short Native recording visually before expanding coverage.
Capture 640 × 384 H.264 at 50 FPS with headless Newton GL. Frame zero corresponds
to control transition zero. The tracking recorder captures the robot root after
physics and before reset. Verify each frame index, file hash and duration.
Newton displays collision geometry. Record any missing natural reset coverage.

Control records use XYZW and the public LW joint order. Capture the terminal
state after physics and before automatic reset. The optional inclusive
`evaluation.motion_physics_window` (for example `[0, 169]`) records four
5 ms samples per selected control step after the articulation and contacts
refresh. The fourth sample must match the control endpoint. Contact signals
contain net normal forces. Self-contact isolation and landing pulls require
separate instrumentation and are rejected by this route.

Report full successes only for continuous frame-zero episodes reaching the
last frame without another termination. Report random-phase completions and
the final censored segment separately. Exclude synthetic migration fixtures
from policy selection, training assessments and the tuning evidence store.

## LW Native evaluation

On the Isaac Lab 3.1 branch set
`PYTHON=/home/young/miniconda3/envs/isaaclab-3.1/bin/python` on the workstation,
or use the Python 3.12 executable from an isolated project environment. The
legacy BeyondMimic checkpoints remain on their matching branch and interpreter.
See [LW Native motion evaluation](#lw-native-motion-evaluation) for the leg
and wheel tracking IDs. Sim2Sim reports are independent.

Use the registered LW velocity training ID without `-Play-`. Declare the
training library as `rsl_rl` and supply the actual class names. The identity
capture helper accepts known module qualifiers and stores short names. The
effective YAML preserves the exact callables. Keep ordered `env.*`, `agent.*`
and physics overrides from the original argv. Never guess them from YAML.

| Algorithm | Runner | Policy input |
| --- | --- | --- |
| PPO | OnPolicyRunner | Registered normal policy history or single teacher observation |
| Distillation | DistillationRunner | Student, ten frames flattened separately per term |
| DwaqPPO | OnPolicyRunner | Five chronological frames |
| RoaPPO | RoaRunner | Ten chronological frames |
| AmpPPO, CommandAmpPPO, AmpDwaqPPO | OnPolicyRunner | Ten chronological 39-value frames |
| AmpRoaPPO | RoaRunner | Ten chronological 39-value frames |

Use a matching RSL-RL 6.x `model_<iteration>.pt` in the captured log directory.
Native loading selects the actor or student, including its normalizers, and
leaves training state and expert data alone. Legacy weights require separate
conversion. Physics comes from the saved environment, either OvPhysX or Newton
MJWarp. The Native baseline uses the checkpoint directly. Use `video: false`
for evaluation without rendering. The runner checks the idle GPU unless an
explicitly authorized overlap contract meets its stricter limits.

For a requested LW video set the case's `video` to `true` and the scenario's
`num_envs` to 1. The batch passes `--video_path` and `--follow_robot_camera`.
Use idle CUDA only. The headless Newton GL camera follows environment 0's
`robot` root in world coordinates on either physics backend. The direct CLI
accepts `--follow_camera_offset_json '[2.0,-2.0,1.2]'` in meters. The same
offset is the default. The telemetry recorder captures one 640 × 384 RGB frame
per control step after physics and before reset. A terminal frame follows
`root_position_w`. The next step follows the new episode.
For Newton MJWarp the viewer draws the existing collision geometry. Loading
additional visual-only shapes would change the link-to-material mapping used
by LW observations. OvPhysX uses a separate Newton GL scene representation.

Use the Isaac Lab 3.1 video dependencies in the active environment. The LW
writer streams to the FFmpeg executable bundled with `imageio-ffmpeg` instead
of buffering a full episode. It checks H.264 decoding, timestamps, resolution
and frame count before publication. The result and telemetry bind camera
settings, capture phase, frame count, FPS and MP4 digest. Check the robot in
the first short Native recording manually before a larger batch. Retain
failed attempts separately. Never infer visibility from a successful encode.

Source snapshot version 2 for these cases binds the evaluator package, common
helpers, batch, identity, config, layout, report, event and algorithm profile
sources. The original source snapshot version 1 remains readable with its
historical validators. Every launch verifies live hashes, then every completed
result references the captured scenario and compressed telemetry.

For JIT and ONNX add `artifact_kind` and `export_receipt` to the case in the
version-1 batch contract. A minimal addition to an existing case looks like

```json
{
  "artifact_kind": "onnx",
  "export_receipt": {
    "path": "/absolute/run/evidence/export/export-id/receipt.json",
    "sha256": "<whole-file SHA-256>"
  }
}
```

The default kind is `native`, which accepts no export receipt. The batch
retains its original checkpoint. Both `jit` and `onnx` require a validated LW
v5 receipt for that checkpoint, context and effective configuration. The
batch derives the artifact path and digest from the receipt before reserving
any attempt and passes `--export_receipt_reference_json` to the evaluator.
Velocity batches capture evaluator source v2 for Native without video, v3
for deployment without video and v4 for any velocity batch with video.
Version 3 adds export, contract, parity, artifact loading and receipt checks.
Version 4 also includes `evaluation/video.py`. Velocity export receipts use v5
with their own source snapshot. Motion batches and exports both use v6.

The artifact runs on CPU and drives physics. The Native policy sees the
same observation at each step. The selected environment records
`native_action`, `action` and `action_error` (artifact minus Native). Each row
also stores `max_abs_action_error_all_envs`. The run metric
`max_abs_action_error` is the peak across all actions, environments and steps.
The limit is bound to export parity and cannot exceed `1e-5`. A mismatch
fails that attempt. Deployment supports the ROA student and estimated-velocity
DWAQ controller. Interventions require Native. Compare candidates within one
artifact kind and assess one exported policy at a time.

Commands are applied before the policy reads each observation. Action and
diagnostic fields describe that observation. Physical state, contact, torque
and reward describe the resulting transition before automatic reset. A done
row includes the new reset position separately. Quaternion order is XYZW.
Torque utilization uses live actuator effort clamps. Speed utilization uses
LW rated speeds. Airborne contact slip has no value. The per-transition contact
sample uses the final physical substep. Body acceleration excludes reset and
command boundaries. Aggregate metrics cover all environments. Raw samples
cover the selected environment at every control step.

For diagnostics choose one of `evaluation.dwaq_mode` (estimated_velocity,
true_velocity) or `evaluation.roa_mode` (student, teacher,
student_true_velocity, student_teacher_latent). Velocity-input interventions
require an enabled head. Standalone labels use body velocity. AMP labels use
the heading-frame velocity of the base link origin. Read the diagnostic
`velocity_frame`, offset and scale before comparing velocities in m/s.
The optional student sensor delay keeps commands, action feedback and gait
phase current and refills only reset rows.

## Capture reusable provenance

Run `capture_run_identity.py` with the confirmed host/argv/config flags described
in `run-identity.md`, omitting `--scenario-contract-json` and `--output` for context
v2. It prints `{path, sha256}` for `provenance/context-<hash>.json`. Then run:

```bash
"$PYTHON" -B \
  .agents/skills/monitor-tune-isaaclab-training/scripts/capture_effective_training_config.py \
  "$CONTEXT_PATH" --log-dir "$ABSOLUTE_RUN_LOG_DIRECTORY"
```

The returned config reference names `provenance/config-<hash>.json`. Exact content
may be reused only after fresh validation. A changed training source or command
gets a new context; identical effective YAML may still reuse one config. Different
YAML bytes, scope, resolved runner/seed or semantic fingerprints cannot be merged.
`evidence_provenance.py` stores full evaluator source bytes once, including approved
untracked helper changes. Each scenario references this snapshot. Launch preflight
checks live evaluator hashes; historical reads validate captured content without
requiring the current checkout to remain at the old revision.

## Execute a finite Native batch

The following example shows the required fields for a velocity case. Optional
`resource_mode` belongs at the top level. Deployment cases also specify the
artifact kind and export receipt as described above.

```json
{
  "version": 1,
  "batch_id": "turning-001",
  "run_identity": {"path": "<absolute context path>", "sha256": "<file sha256>"},
  "effective_config": {"path": "<absolute config path>", "sha256": "<file sha256>"},
  "checkpoint": {"path": "<absolute model_N.pt path>", "sha256": "<file sha256>"},
  "cases": [{
    "attempt_id": "left-direct-a01",
    "scenario": {
      "scenario_id": "left-direct",
      "scenario_overrides": {},
      "command_schedule": [{"start_step": 0, "end_step": 249, "command": [0, 0, 0.5]}],
      "duration_steps": 250, "num_envs": 1, "seed": 42
    },
    "video": false,
    "timeout_seconds": 600
  }]
}
```

Obtain approval for the actual budget. Command segments are inclusive and
must cover the whole duration when supplied. Scenario seed must match the run.
The upper bounds are 32 cases, 64 environments, 100,000 steps per case and
3,600 seconds per process. Choose a smaller task-appropriate budget.
The runner never adapts cases after failures.

Run `--validate-only` to check the contract without reserving a directory or
launching physics. It applies the same input checks as execution, including
the current repository, Python 3.12, Isaac Lab 3.1, official RSL-RL 6.x, a
registered LW training task and its recorded agent entry point. It also checks
the saved physics, ordered overrides, checkpoint and artifact bindings.
Use the existing manifest reader for historical batches. Offline validation
preserves the original source and run evidence without requiring today's
registry to accept an old task.

```bash
"$PYTHON" -B \
  .agents/skills/monitor-tune-isaaclab-training/scripts/run_evaluation_batch.py \
  "$BATCH_CONTRACT" --validate-only
```

Run the approved batch after validation succeeds.

```bash
"$PYTHON" -B \
  .agents/skills/monitor-tune-isaaclab-training/scripts/run_evaluation_batch.py \
  "$BATCH_CONTRACT"
```

Execution reserves a fresh batch directory and captures the contract and
source. The runner starts each evaluator with the same Python executable
and `-B`, passing the recorded agent, physics and ordered replay options.
The default `idle_gpu` mode requires an idle GPU. Only with explicit overlap
approval, set `"resource_mode": "training_overlap"` for one environment,
at most 2,000 steps per case and no video. Both modes keep full telemetry
at stride 1 and retain console logs. A timeout stops only the evaluator's
process group. An interruption marks remaining cases as not run. Hard
process loss can leave an unsealed directory. Inspect its console and
contract, then use a new batch ID. Never erase an attempt to retry.
For manual new evaluations allocate with `prepare_evidence_layout.py --batch-id ...
--evaluation-id ...`; pass the returned result/telemetry/video paths plus
`--batch_id`, `--effective_config_reference_json`, and
`--scenario_evidence_reference_json` to the evaluator. The runner normally handles
those bindings, so prefer it for batches.

Publication retains exclusive claims/private attempts, no-overwrite links, SHA-256
of the actual compressed telemetry bytes, and `result.json` last. Compression is
lossless: no stride increase, sample removal or rounding. Consumers revalidate the
whole bundle and then read either legacy JSON or gzip. Reports do not replace raw
telemetry or establish approved convergence criteria.

## Group existing evidence without migration

```bash
"$PYTHON" -B \
  .agents/skills/monitor-tune-isaaclab-training/scripts/summarize_evaluation_batch.py \
  --run-root "$RUN_ROOT" --batch-id turning-review-001 \
  --result "$LEFT_RESULT" --result "$RIGHT_RESULT" \
  --supporting-evidence "$EXISTING_REPORT" \
  --note "State observed behavior and limits here"
```

An adopted batch validates every original result and stores references without
copying raw files or claiming that missing historical logs exist. Existing per-case
events remain unchanged; grouping them does not append duplicate experiences. New
executed batches append exactly one v5 `evaluation_batch` event. Selections, exports
and archives retain independent lifecycle events. Unknown observation/deployment
fingerprints remain explicit unknowns, so the automatic batch event cannot silently
become compatible parameter-change history.

# Legacy layout (v1)

For existing v1 evidence, use its deterministic repository-local tree for raw observations and keep it
separate from immutable tuning-experience events:

```text
learnings/policy_tuning/<task>/<run-id>/
├── evidence/
│   ├── criteria/criteria-<snapshot-id>.json
│   ├── health/health-<snapshot-id>.json
│   ├── source/identity-<snapshot-id>.json
│   ├── source/effective-config-<snapshot-id>.json
│   ├── source/source-<snapshot-id>.patch
│   ├── training/summary-<snapshot-id>.json
│   ├── training/assessment-<snapshot-id>.json
│   ├── checkpoint_selection/selection-<selection-id>.json
│   ├── play/<evaluation-id>/
│   │   ├── result.json
│   │   ├── telemetry.json
│   │   └── video.mp4
│   └── export/<export-id>/
│       ├── policy.pt
│       ├── policy.onnx
│       └── receipt.json
└── <timestamp>__<event-id>.json
```

## Prepare paths

Run the standard-library-only helper from the repository root before writing
evidence. Use a new snapshot ID for every observation and a new evaluation ID
for every Play attempt:

```bash
eval "$(
  python3 \
    .agents/skills/monitor-tune-isaaclab-training/scripts/prepare_evidence_layout.py \
    --task "$TASK" --run-id "$RUN_ID" \
    --snapshot-id "$SNAPSHOT_ID" --evaluation-id "$EVALUATION_ID" \
    --selection-id "$SELECTION_ID" --export-id "$EXPORT_ID" \
    --format shell
)"
```

The assignments provide `RUN_ROOT`, `EVIDENCE_ROOT`, `CRITERIA_PATH`,
`HEALTH_PATH`, `SOURCE_IDENTITY_PATH`, `EFFECTIVE_CONFIG_PATH`,
`SOURCE_PATCH_PATH`, `SUMMARY_PATH`, `ASSESSMENT_PATH`, `PLAY_RESULT_PATH`,
`TELEMETRY_PATH`, `VIDEO_PATH`, `CHECKPOINT_SELECTION_PATH`, `EXPORT_JIT_PATH`,
`EXPORT_ONNX_PATH`, and `EXPORT_RECEIPT_PATH`.
Omit `--evaluation-id` when no Play
artifacts are needed; shell output then explicitly unsets the three Play
variables so values from an earlier evaluation cannot leak into the current
snapshot. The default JSON format returns `null` for those paths and also
reports the created directories.
Omit `--selection-id` or `--export-id` when those artifacts are not needed;
their shell variables are explicitly unset for the same reason.

The helper accepts only bounded ASCII identifiers, rejects traversal and every
existing symlink component, creates directories but not evidence files, and
fails if any returned target already exists. It performs no Git operation.
Do not bypass a failure by deleting or overwriting evidence; choose a new
snapshot, evaluation, selection, or export ID.

## Write evidence once

Pass the returned paths directly to producers. `collect_training_health.py`
keeps stdout behavior when `--output` is omitted, but file output must be a new
absolute path. `summarize_training_log.py` always requires a new absolute
`--output` path. Both reject existing targets and symlinked parent components.

Create or copy a criteria draft into `CRITERIA_PATH` as a new file. After the
user approves its exact contract and hash, do not edit that file. Use the
matching `HEALTH_PATH`, `SUMMARY_PATH`, and `ASSESSMENT_PATH` for the same
snapshot. A later observation gets a new snapshot ID and a fresh set of paths.

After writing `SOURCE_IDENTITY_PATH`, pass it and the exact absolute RSL-RL run
directory to `capture_effective_training_config.py`; write only to the matching
new `EFFECTIVE_CONFIG_PATH`. The artifact embeds both effective YAML dumps and
their fingerprints. Do not substitute console, TensorBoard, or W&B metadata.

The evaluator requires `PLAY_RESULT_PATH` and accepts `TELEMETRY_PATH` and
`VIDEO_PATH` only when they exactly match its `--task`, `--run_id`, and
`--evaluation_id`. Also pass the matching immutable source identity through
`--run_identity_path` and `--run_identity_file_sha256`. Use `--no_video` and
omit `VIDEO_PATH` when video was not authorized or needed.

Before Isaac Sim starts, the evaluator verifies the checkpoint, deployment
artifact, run-identity file, complete scenario contract, all supplied hashes,
and every canonical output path. It rejects traversal, symlinked components,
existing final targets, and a scenario that conflicts with the identity. A
`.publish-claim` and private `.attempt/` directory serialize writers. Work
files stay in that attempt directory; final video and telemetry are published
with non-overwriting hard links, and `result.json` is linked last as the sole
completion marker. Normal failure removes only claim and attempt objects owned
by that process. A publication collision rolls back only final links created
by that process and never overwrites the competing file.

Version-2 results bind the exact checkpoint, artifact, source identity,
scenario fingerprint, and resource mode. Their `outputs` object binds every
published telemetry/video file by canonical absolute path and SHA-256.
Telemetry version 3 repeats the same `evaluation` and `inputs` objects. Downstream
consumers must revalidate the complete bundle rather than trusting path strings
or the presence of a partial work file.

Checkpoint selection receipts and export artifacts use their own immutable
directories. Create a selection receipt only after explicit user choice. The
exporter writes only below its private `.attempt/`, publishes JIT and ONNX with
non-overwriting hard links, and publishes `receipt.json` last. LW velocity
on Isaac Lab 3.1 uses v5. LW motion uses v6. Complete v4 bundles remain readable. The
export validator rejects v3 receipts. Evaluation results v3 with telemetry
v4 are a separate schema and remain supported.
See [`policy-export.md`](policy-export.md) for the complete source, parity, and
archive validation contract.

## Keep events immutable and separate

Raw criteria, health, summary, assessment, result, telemetry, and video files
stay below `evidence/`; source identity, effective configuration, and optional
controlled patch evidence stay below `evidence/source/`.
`record_tuning_experience.py` writes timestamped, append-only event JSON
directly below `RUN_ROOT`; never place those event files inside `evidence/`.

An event may reference raw evidence only by its absolute path plus a SHA-256.
Once referenced, the evidence file is immutable. Record later observations
under new snapshot or evaluation IDs and append a new event instead of editing
the earlier evidence or event.
