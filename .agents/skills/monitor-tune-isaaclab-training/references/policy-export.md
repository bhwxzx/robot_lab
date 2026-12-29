# Transactional policy selection, export, and archive

Selection/export/archive validators accept both legacy v1 identity/config paths and
new content-addressed v2 provenance through `evidence_provenance.require_source_path`.
Closed-loop result v3/gzip bundles are fully revalidated alongside legacy v2 bundles.
LW velocity exports on Isaac Lab 3.1 use v5 and LW motion exports use v6.
Completed v4 export bundles remain readable. Export receipt v3 is retired.


## Contents

- [Prepare evidence paths](#prepare-evidence-paths)
- [LW motion on Isaac Lab 3.1](#lw-motion-on-isaac-lab-31)
- [Record the user selection](#record-the-user-selection)
- [BeyondMimic export and archive](#beyondmimic-export-and-archive)
- [GPU headroom and training overlap](#gpu-headroom-and-training-overlap)
- [Export transaction](#export-transaction)
- [ONNX export contract](#onnx-export-contract)
- [Parity contract](#parity-contract)
- [Export receipt and validation](#export-receipt-and-validation)
- [Archive gate](#archive-gate)

## Prepare evidence paths

Allocate a fresh selection ID and export ID with
`prepare_evidence_layout.py`. The final paths are:

- `CHECKPOINT_SELECTION_PATH`;
- `EXPORT_JIT_PATH`;
- `EXPORT_ONNX_PATH`;
- `EXPORT_RECEIPT_PATH`.

Never reuse either ID. Existing final files, a claim, or a partial export
directory are evidence of an earlier attempt, not permission to overwrite it.

## LW velocity on Isaac Lab 3.1

Use the project's Python 3.12 interpreter and installed RSL-RL 6.x.
Run `policy_export_evidence.py record-selection` only for a checkpoint the
user chose. Supply the immutable v2 training context and effective configuration
and one or more completed Native v3 evaluation results with complete telemetry.
An artifact replay cannot authorize its own export. Use
`--tensor-contract-json auto` to derive the full contract from the validated
YAML, or supply the exact reviewed JSON. Read the resulting selection's
`history_contract`, `normalization_contract` and `reset_contract` from
`tensor_contract` for the exporter flags.

| Policy | Float32 policy input | Layout |
| --- | --- | --- |
| Leg normal PPO | 410 | Ten frames per term |
| Leg / wheel distilled student | 410 / 390 | Ten frames per term |
| Leg / wheel teacher | 258 / 256 | One privileged frame |
| Leg / wheel DWAQ | 205 / 195 | Five chronological frames |
| Leg / wheel ROA | 410 / 390 | Ten chronological frames |
| AMP, CommandAMP, AMP-DWAQ, AMP-ROA | 390 | Ten chronological frames without gait phase |

History runs from oldest to newest and is managed by the environment. Each
model produces ten actions, eight joint positions followed by two wheel
velocities, in policy order. Use the stored offsets, scales, clipping and
joint names. Equal tensor widths alone cannot establish compatibility.
ROA uses the student branch, distillation uses the student weights, and
the teacher requires privileged observations. Preserve normalization
buffers and the velocity estimation switch. No actor-only replay needs
expert data, training updates, Kit or video.

Use the [export transaction](#export-transaction) below. For the bounded
7.2 velocity check select
`--onnx_export_profile static_batch_1_opset18 --num_envs 4 --parity_steps 32
--reset_step 16 --minimum_parity_samples 128 --max_abs_action_error 1e-5
--require_idle_gpu` and use the recorded seed, task, agent and physics.
The launcher reconstructs the recorded overrides and checks them against
the live policy before simulation. The profile writes one self-contained
opset 18 graph with batch size one, without simplification. ONNX Runtime
evaluates larger batches one row at a time. Use the documented opset 17
profile only when requested by the consumer.

The v5 receipt also binds the exact algorithm, physics, version-3 export
source snapshot and per-format byte and output hashes. The same bounded
error limit applies to Native device versus CPU and CPU versus each artifact.
Use [LW evaluation](evidence-layout.md#lw-native-evaluation) to test the
export in closed loop. A synthetic acceptance receipt cannot stand in for
a user selection or authorize an archive or hardware deployment.

## LW motion on Isaac Lab 3.1

Use the [registered LW leg or wheel tracking task](evidence-layout.md#lw-native-motion-evaluation).
Require an explicit user selection with a stable checkpoint, v2 context and
effective configuration, and complete Native mean evaluation for the same
reference, physics, run and checkpoint. Keep deployment results out of the
selection inputs. Use `--tensor-contract-json auto` and review the generated
contract before export. Production receipts use v6 and bind the v6 source
snapshot separately. Synthetic fixtures stay outside the policy evidence store.

Run the export transaction with Python 3.12 in `isaaclab-3.1`, the recorded
seed and physics, and the RSL-RL 6.x PPO actor. Use the following bounded
settings for the migration check.

```bash
--history_contract flat_term_major_history --normalization_contract none \
--reset_contract environment_history_reset --onnx_export_profile static_batch_1_opset18 \
--num_envs 1 --parity_steps 32 --reset_step 16 --minimum_parity_samples 32 \
--max_abs_action_error 1e-5 --require_idle_gpu
```

JIT and ONNX produce deterministic mean actions. The float32 input has shape
`[1,590]`. Ten samples per term run oldest first. The slices are motion command
`0:200`, anchor orientation `200:260`, base angular velocity `260:290`, relative
joint position `290:390` with wheel angles masked, relative joint velocity
`390:490`, and previous action `490:590`. The environment initializes history at
reset. The output has shape `[1,10]`. The environment scales eight position
channels by 0.25 and two wheel velocity channels by 1.0, applies default
offsets and clips targets. Preserve the 50 Hz NPZ and conversion manifest
hashes, body order and four 5 ms physics steps per control transition.

Capture initial, pre-reset, post-reset and final inputs. Validate Native
device against CPU and CPU against both reloaded artifacts. Closed-loop
checks run each artifact on its own trajectory alongside a frozen Native
reference on the same input. The export receipt grants no archive or
hardware deployment authorization.

## Record the user selection

Run `policy_export_evidence.py record-selection` only after the user explicitly
chooses one stable checkpoint. Supply the exact checkpoint-selection report and
SHA-256, checkpoint path/hash/filename stem, source identity, effective config,
every supporting evaluation result and the reviewed tensor contract. Follow
the LW section above for v3 evaluations. The legacy path uses v2 results.

The checkpoint must be one stable inventory entry named
`model_<iteration>.pt`; `checkpoint_id` must equal its filename stem. The
receipt revalidates all evaluation bundles and requires their task, run,
runner, checkpoint path, and checkpoint hash to match. AMP-ROA also requires
complete evaluation telemetry.

The following descriptions apply to historical runners on their matching branches.

- ROA/AMP-ROA: flattened time-major history, current-frame-only normalization,
  environment history reset, actor input `[current_obs, code_vel, hist_latent]`;
- DWAQ/AMP-DWAQ: flattened time-major history, combined actor-input
  normalization, environment history reset;
- Flat LW CommandAMP: `flat_time_major_history`, `backend_export_helper`,
  `environment_history_reset`, actor input `["policy_history"]`. Flatten the
  ten complete 41-feature frames from oldest to newest. The original term-first
  exports keep their recorded input order. Loading a legacy training checkpoint
  in the time-first task converts its input weights in memory. Play writes that
  checkpoint's converted pair to `exported/time_first/`.
- supported stateless runners: current observation, backend export-helper
  normalization, stateless environment reset.

The selection receipt embeds the complete run identity and binds the effective
config, report, checkpoint, evaluation results, and tensor contract by hash.

```bash
PYTHON=/home/young/miniconda3/envs/isaaclab-3.1/bin/python
"$PYTHON" -B .agents/skills/monitor-tune-isaaclab-training/scripts/policy_export_evidence.py \
  record-selection --selection-id "$SELECTION_ID" --approved-at "$APPROVED_AT" \
  --checkpoint-id "$CHECKPOINT_ID" --checkpoint "$CHECKPOINT" \
  --checkpoint-sha256 "$CHECKPOINT_SHA256" \
  --selection-report "$SELECTION_REPORT" \
  --selection-report-sha256 "$SELECTION_REPORT_SHA256" \
  --run-identity "$SOURCE_IDENTITY_PATH" \
  --run-identity-file-sha256 "$SOURCE_IDENTITY_FILE_SHA256" \
  --effective-config "$EFFECTIVE_CONFIG_PATH" \
  --effective-config-sha256 "$EFFECTIVE_CONFIG_SHA256" \
  --evaluation-result "$PLAY_RESULT_PATH" \
  --tensor-contract-json "$TENSOR_CONTRACT_JSON" \
  --output "$CHECKPOINT_SELECTION_PATH"
```

## BeyondMimic export and archive

For the historical Kit workflow on its matching branch, use the legacy validators. Resolve
the actual algorithm and runner from the saved `params/agent.yaml`; the verified
LW Leg history10 run uses `PPO` / `OnPolicyRunner` and the `rsl-rl-ppo` profile.
BeyondMimic names a task family, not an ROA history encoder or a new runner.

Read `params/env.yaml`, `params/agent.yaml` and the run's provenance before
exporting. Check observation terms and order, history length/layout, action and
joint order, normalization, motion reference and control/physics timing against
the export runtime. The CLI resolves the registered task from the checkout;
binding saved configuration evidence does not automatically restore that
configuration. Resolve any interface mismatch before launching, preserving live
training and unrelated edits.

For a supported stateless `OnPolicyRunner`, retain the existing contract strings:
`history_contract=current_observation`,
`normalization_contract=backend_export_helper`, and
`reset_contract=stateless_environment_reset`. Here `current_observation` describes
the rank-2 tensor presented to the exporter. It does not imply a single physical
frame. For the verified LW Leg history10 example, input `[1, 590]` contains ten
time-major frames of 59 values and output `[1, 10]` contains ten joint actions.
The environment or deployment consumer owns the history buffer and must reset it
at episode boundaries, even though the network itself is stateless. Read the
selected run's normalization flag; the example has actor observation normalization
disabled. Do not generalize these dimensions or flags to every BeyondMimic run.

Reuse completed, hash-valid evaluations matching the chosen checkpoint; archiving
does not require rerunning them. Record a fresh selection and export ID, perform
the bounded Native/CPU/JIT/ONNX parity check including reset, validate its receipt,
then use the archive gate below. Existing GUI exports without a valid receipt are
not a validated export bundle.

Include the saved env/agent configuration references and hashes, motion NPZ path
and hash, frame count/frequency, control/physics timestep, and policy input/output,
history, normalization and reset details in archive `parameters` and the policy
description. Keep the selected run's source HEAD and dirty state, rather than
substituting the current checkout's HEAD. For LW `leg_to_wheel`, use the authorized
`LW/leg_to_wheel` collection; run `2026-10-06_11-58-04` maps to directory
`2026-10-06-11-58-04` via explicit `--timestamp`. The base bundle contains
`policy.pt`, `policy.onnx`, `策略说明.txt` and `archive_manifest.json`;
BeyondMimic also requires the original reference CSV.

Copy the original CSV used to generate the selected training NPZ, preserving its
filename, bytes, line endings, sampling rate, frames, quaternion convention and
joint-column order. Do not reconstruct CSV from NPZ, resample, reorder columns,
normalize quaternions or archive the NPZ file. The NPZ remains a source path/hash
in `parameters.motion_reference`. Identify the CSV from the reviewed conversion
records and motion source, never from a similarly named historical archive.

The version-2 archive manifest must include `reference_csv` with absolute source
`path`, `sha256`, `fps`, `frames`, `columns`, `quaternion_order=xyzw`, ordered
`joint_names`, and `generated_npz={path, sha256}` matching
`parameters.motion_reference`. The supported source layout is headerless numeric
base XYZ, quaternion XYZW, then joint positions. The archiver validates finite
rows and declared dimensions, copies the CSV byte-for-byte, and records the source
metadata and copied hash in the manifest, description and receipt. New BeyondMimic
archives lacking this source CSV are rejected. CSV frequency and frame count are
independent of the generated training NPZ; never require them to be equal.

For the verified October 6 LW Leg run, the original source is
`se3_trajopt/2026-10-01/leg_to_wheel_transform_60hz.csv`: 201 frames, 17 columns,
60 Hz. Its generated training NPZ has 167 frames at 50 Hz. Archive the original
60 Hz CSV directly. The resulting BeyondMimic bundle has five files and no NPZ.

To supplement an existing validated archive, first inventory its file hashes,
obtain authorization, then apply the clean-storage and fast-forward pull checks
below. Add only the missing original CSV and update the manifest and description;
preserve model bytes and immutable evaluation/export receipts. Record the prior
archive hashes and final five-file hashes in a new supplement receipt. Reusing
these validated artifacts requires no export or simulation rerun.

## GPU headroom and training overlap

An authorized ROA/AMP-ROA or BeyondMimic export may run while training occupies
the selected GPU. Complete GPU idleness is not an export/archive prerequisite.
The JIT/ONNX conversion and artifact parity use CPU. Native parity and reset
coverage use the recorded `ovphysx` or `newton_mjwarp` backend for both
LW velocity and motion. Include simulation memory in the resource check.
Archiving an already validated pair launches no simulator and needs no GPU wait.
This allowance is for bounded export parity; full evaluation batches and video
work keep their existing resource and authorization rules.

Before the attempt, record the selected GPU, its processes, utilization, used/free
memory, and the active training run's identity, log/TensorBoard progress and
throughput. Match the physical GPU index/UUID to `EXPORT_DEVICE`, accounting for
any `CUDA_VISIBLE_DEVICES` mapping. Use fresh measurements, not a historical GPU
snapshot:

```bash
nvidia-smi -i "$GPU_INDEX" \
  --query-gpu=index,name,uuid,utilization.gpu,memory.used,memory.free,memory.total \
  --format=csv,noheader,nounits
nvidia-smi -i "$GPU_INDEX" \
  --query-compute-apps=pid,process_name,used_memory \
  --format=csv,noheader,nounits
```

Proceed when current free memory covers the estimated additional exporter peak
plus an explicit reserve for training fluctuations and unsampled startup peaks,
and training is progressing normally. Record the estimate, reserve and their
basis. Prefer comparable export telemetry from the same GPU, runner, robot/scene,
environment count, history and headless mode. GPU utilization is a contention
signal, not an idle/busy veto or proof of adequate resources. If headroom cannot
be established, defer the GPU attempt or use the idle mode; do not assume an
unmeasured ROA export fits merely because a BeyondMimic example did.

The completed 2026-10-08 export of LW Leg run `2026-10-06_11-58-04` used one
environment and eight temporal samples. Its exporter process reached a sampled
2,494 MiB, with about three seconds between GPU samples. The evidence is under
that run's `evidence/export/storage-overlap-20261008-002/`, in
`overlap-monitor.json` and `overlap-impact.json`. This is a past observation, not a
fixed budget or a continuous peak. Check the original telemetry before reusing
it; another runner, scene or configuration needs its own justified estimate.

For overlap, reuse an already approved finite parity budget. A typical small
attempt is headless, one environment, eight steps, reset at step four, at least
eight samples, and maximum absolute action error `1e-5`; record a finite timeout
(for example, 600 seconds) and the attempt limit. Sample GPU/process usage during
the attempt and compare training progress and throughput before, during and after
using stated windows. Report observed slowdown and sampled memory limits without
claiming zero impact or a causal performance estimate from one observation.

Omit `--require_idle_gpu` for this headroom-checked route. The flag remains the
explicit idle-only mode; omitting it does not make the exporter perform the
resource check automatically. Stop only the owned export process or its verified
process group on OOM, timeout, resource reserve exhaustion, or clear training
disruption. Never stop, restart or signal training to make room. Preserve logs
and partial-attempt evidence, publish no success receipt after a failed check,
and use fresh IDs for any later authorized retry. Existing session authorization
for the export and its overlap scope is sufficient; do not request it again just
because the GPU has an active training PID.

## Export transaction

Pass the new selection receipt and whole-file SHA-256 to
`rsl_rl_export_policy.py`. Also pass the same task, run, checkpoint ID/path/hash,
tensor-contract strings, a fresh export ID, canonical output paths, and the
bounded parity contract. Use Python 3.12 from the workstation environment
below or from an isolated project environment with official RSL-RL 6.x.
New exports require a registered LW training ID, a matching v2 context and
effective configuration in this checkout. The exporter reads the recorded
agent entry point, physics backend and ordered overrides before claiming any
paths. Omit `--agent` and `--physics` to replay the selection, including the
alternate CommandAMP entry. Explicit values and any supplied override list
must match the recorded replay settings exactly.

The example requests an idle GPU. Omit `--require_idle_gpu` for an overlapping
GPU export only with separate authorization and the headroom checks above.

Before simulation starts, the exporter validates the input evidence and takes
an exclusive `.publish-claim`. JIT, ONNX, and receipt work files are generated
inside its owned `.attempt/`. It loads both artifacts, completes every parity
gate, and revalidates all input evidence before publishing. JIT and ONNX are
linked without overwrite; `receipt.json` is linked last as the only completion
marker. Normal failure removes only owned attempt objects and final links whose
inode still belongs to that publisher.

```bash
PYTHON=/home/young/miniconda3/envs/isaaclab-3.1/bin/python
"$PYTHON" -B \
  .agents/skills/monitor-tune-isaaclab-training/scripts/rsl_rl_export_policy.py \
  --task "$TASK" --run_id "$RUN_ID" --export_run_id "$EXPORT_ID" \
  --checkpoint_id "$CHECKPOINT_ID" --checkpoint "$CHECKPOINT" \
  --checkpoint_sha256 "$CHECKPOINT_SHA256" \
  --selection_receipt_path "$CHECKPOINT_SELECTION_PATH" \
  --selection_receipt_sha256 "$CHECKPOINT_SELECTION_SHA256" \
  --jit_path "$EXPORT_JIT_PATH" --onnx_path "$EXPORT_ONNX_PATH" \
  --result_path "$EXPORT_RECEIPT_PATH" \
  --history_contract "$HISTORY_CONTRACT" \
  --normalization_contract "$NORMALIZATION_CONTRACT" \
  --reset_contract "$RESET_CONTRACT" \
  --onnx_export_profile static_batch_1_opset18 \
  --parity_steps 32 --reset_step 16 \
  --minimum_parity_samples 32 --max_abs_action_error 1e-5 \
  --num_envs 1 --seed "$SEED" --device "$EXPORT_DEVICE" --headless --require_idle_gpu
```

## ONNX export contract

Select a profile explicitly. LW motion requires `static_batch_1_opset18`.
LW velocity uses the same profile for 7.2 acceptance and supports two more
profiles. The legacy `static_batch_1_simplified` profile fixes input and
output batch dimensions at 1, uses stable `obs` and `actions` names, exports
with opset 17, requires `onnxsim` to pass its model check, then reloads and
validates the final ONNX graph. Use `dynamic_batch` only when a consumer truly
needs batches larger than 1; that profile retains dynamic batch axes and opset
18 without simplification.

The static profile evaluates the multi-sample parity corpus one row at a time
and concatenates the actions, so it preserves the full temporal and reset
coverage. A static-batch artifact rejects direct batch sizes greater than 1 by
design.

## Parity contract

Use 2 through 64 temporal steps, one environment for motion and 1 through 64
for velocity. Keep the maximum absolute error limit at or below `1e-5` and
choose a reset step strictly inside the window. The exporter captures every
environment at every step and records at least these labeled boundaries:
`initial`, `pre_reset`, `post_reset`, and `final`.

Native device, Native CPU, JIT, and ONNX actions must have matching shapes and
finite values. JIT and ONNX maximum absolute action errors must not exceed the
approved limit. The receipt records observation/action digests, shape evidence,
boundary steps, sample count, reset contract, and Native device-to-CPU error.
This is bounded open-loop parity around real environment observations; it is
not deployment or hardware qualification.

## Export receipt and validation

Receipts v4, v5 and v6 bind the following fields.

- task, run, runner, checkpoint ID, and export ID;
- complete run identity and effective-config reference/fingerprints;
- approved checkpoint-selection receipt;
- tensor, ONNX export, and parity contracts;
- final ONNX input/output names, dtypes, shapes, opset/profile, simplifier
  result, and pre/post-simplification node counts;
- JIT/ONNX canonical paths, sizes, and SHA-256 values;
- multi-time/reset-boundary parity evidence.

Use `policy_export_evidence.py validate-export RECEIPT` before any downstream
use. Missing receipt, source drift, hash mismatch, incomplete boundaries,
parity failure, or a changed artifact invalidates the entire export.
Keep complete historical LW v4 bundles read-only. Use v5 for new LW velocity
and v6 for new LW motion artifact evaluations.
The validator rejects v3 export receipts.

## Archive gate

Validate a completed export receipt before reuse or archive. This CPU/file-only
operation does not wait for an idle GPU, even while ROA or BeyondMimic training
continues. It still requires the authorization and storage checks below.

The archive directory MUST use the selected checkpoint's training run start
time in `YYYY-MM-DD-HH-MM-SS` format. Obtain this time from the verified run
identity and training run directory; preserve its recorded local time. For
example, run `2026-09-11_17-04-10` must be archived under
`policy_storage/LW/wheel_loco/2026-09-11-17-04-10`.
Always pass that value explicitly as `--timestamp 2026-09-11-17-04-10` to
`archive_advised_policy.py`; omitting the option currently defaults to the
archive time and violates this workflow. Do not substitute export time,
archive time, checkpoint mtime, or the time of evaluation. If the training
start time cannot be verified, resolve it before archiving rather than inventing
a timestamp. Use the same destination in collision checks, `archive_path`,
the policy description, and current navigation. A collision must follow the
replacement approval rules below; never avoid it by choosing a newer timestamp.

Archive only after a separate user authorization. An explicit request covering
both export and archive supplies both decisions; reuse it without asking again.
A version-2 archive manifest must reference the export receipt by path and
SHA-256 and list evaluation
results as `{path, sha256}` objects. After authorization and immediately before
the archive write, require a clean storage worktree and index, including no
untracked paths, then run `git -C "$STORAGE_ROOT" pull --ff-only`. Recheck the
updated HEAD and Git state, destination collision, and duplicate JIT/ONNX pair.
Stop without archiving if the upstream is missing, the pull fails or cannot
fast-forward, the repository is dirty, or a target or duplicate appears. Never
stash, merge, rebase, reset, checkout, clean, or resolve storage state
automatically.

The archiver revalidates the complete export and evaluation bundles, then
cross-checks checkpoint, task, runner, algorithm, source HEAD/dirty state, and
both artifacts before creating its atomic destination. It performs no Git
action; the required pull belongs to the outer advisor workflow. Legacy
version-1, path-only manifests are ineligible.

An existing destination remains an error by default. Replace one only after a
separate destructive-operation approval based on a read-only inventory. Add
this exact-shape object to the otherwise complete version-2 manifest:

```json
{
  "replace_existing": {
    "authorized": true,
    "path": "/absolute/policy_storage/collection/existing-directory",
    "files": {
      "policy.pt": "old SHA-256",
      "policy.onnx": "old SHA-256",
      "策略说明.txt": "old SHA-256",
      "archive_manifest.json": "old SHA-256"
    }
  }
}
```

The example binds the four base files. When the existing manifest includes a
reference CSV, also bind its original filename and old SHA-256 in `files`.
Immediately after the required pull, recheck the exact existing file set and
every old hash. The archiver builds and verifies the new bundle in a private sibling,
atomically exchanges the directories, and deletes only the displaced bundle.
Any missing/extra file, symlink, changed hash, unavailable atomic exchange, or
cleanup failure aborts the operation. The original tracked bundle remains
recoverable from its prior Git commit, but never restore it automatically.
