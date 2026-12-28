---
name: monitor-tune-isaaclab-training
description: Assess IsaacLab training and bounded policy evaluations, compare checkpoints, export and archive selected ROA/AMP-ROA or BeyondMimic policies, and advise parameter changes from evidence. Also generate MuJoCo Sim2Sim test reports on a deployment-only computer, including full evidence packages with receiver-confirmed model-resource hash reuse. Use for human-guided assessment or finite Sim2Sim reporting, not autonomous training campaigns.
---

# IsaacLab Training Advisor

Help the operator assess one live or completed training run, evaluate bounded
policy behavior, compare checkpoints, export and archive a selected policy, and
learn from feedback. Training decisions and parameter edits remain with the user.

## Select the mode first

- **sim2sim-report**: For MuJoCo/deployment test reports, including a computer
  used only to produce those reports, read [sim2sim-report.md](references/sim2sim-report.md).
  Follow that workflow and the shared authorization rules below. It supports
  analyzing existing evidence or running a user-specified finite test. It does
  not require IsaacLab, a local training checkout, training argv, or training YAML.
  Use the deployment environment already available there; packaging uses only
  Python 3.10+ standard library. Do not invoke the Isaac Native batch runner.
- **IsaacLab advisor**: Use the routing table and IsaacLab workflow below for
  training, Native evaluation, export, or interpreting returned feedback here.

The skill folder is portable as a whole. Resolve its references and scripts from
its installed location, not from an assumed robot_lab checkout. An installation
used for `sim2sim-report` need not run or install the other capabilities.

## Route the task

Read only the references needed for the current action:

| Task | Read before acting |
| --- | --- |
| Establish or reuse run provenance | [run-identity.md](references/run-identity.md), [effective-training-config.md](references/effective-training-config.md) |
| Plan or summarize evaluations | [evidence-layout.md](references/evidence-layout.md), [human-guided-training-advisor.md](references/human-guided-training-advisor.md) |
| Monitor training or judge convergence | [human-guided-training-advisor.md](references/human-guided-training-advisor.md), [assessment-criteria-contract.md](references/assessment-criteria-contract.md) |
| Select, export, archive or replace a policy, including ROA/AMP-ROA and BeyondMimic | [policy-export.md](references/policy-export.md) |
| Interpret historical feedback or propose parameters | [experience-query.md](references/experience-query.md) |

Resolve the most specific profile in `references/algorithm-profiles.json`.
A generic profile may parse progress but cannot supply missing algorithm-specific
observation, normalization, history, reset or deployment contracts.
On the Isaac Lab 3.1 branch run LW velocity and LW BeyondMimic evaluation with the project's Python
3.12 interpreter directly. On this workstation use
`/home/young/miniconda3/envs/isaaclab-3.1/bin/python -B`. An isolated environment
from the project lock also works. Keep the legacy RSL-RL tree off the import path.
Use the matching legacy environment on older branches. Independent Sim2Sim reporting still uses its own environment.

For the leg and wheel LW BeyondMimic tracking tasks use [Native motion evaluation](references/evidence-layout.md#lw-native-motion-evaluation).
Use a matched RSL-RL 6.x actor checkpoint, the bound reference motion, one
environment and stride 1. Start with Native. For an authorized artifact or
video batch follow [LW motion export](references/policy-export.md#lw-motion-on-isaac-lab-31).
Require the exact v6 export for JIT or ONNX. Compare deterministic actions on
the same realized input. Keep Gaussian sampling exclusive to Native. Separate
frame-zero completions from partial segments, simultaneous failures and
censored tails. Exclude synthetic fixtures from checkpoint selection.

For LW velocity tasks use the exact training ID and telemetry stride 1.
Keep video off for numerical comparisons unless visual evidence is requested.
Start checkpoint selection with Native. For an authorized deployment comparison
use a JIT or ONNX case with the exact LW v5 export receipt and retain the
reference checkpoint. Each deployment step compares both policies on the same
input, with the selected artifact driving physics.
The evaluator disables reference resets and uses the recorded actor or student
architecture. Training randomization and actuator delays stay in effect unless
the scenario changes them. Use a new batch for each comparison and bind both
effective YAML files. Check the algorithm class alongside the runner since
`OnPolicyRunner` and `RoaRunner` each support several algorithms.
See [LW Native evaluation](references/evidence-layout.md#lw-native-evaluation).

## Preserve identity and evidence

- Verify the actual task/run, backend, algorithm, runner, seed, log/checkpoint
  paths, branch/HEAD, dirty relevant source, process and GPU before acting.
- Reuse a previously user-chosen host ID and previously supplied exact argv;
  do not ask again when the session already establishes them. Never reconstruct
  missing exact argv from configuration guesses. Preserve ordered Hydra overrides.
- Capture effective `params/env.yaml` and `params/agent.yaml` before interpreting
  parameters. Logs, TensorBoard and W&B are activity/metric evidence.
- For new evaluation batches use reusable context v2 and effective config v2.
  Store identical verified content once; changed context/source gets a new hash.
  Each result binds context, config and its own scenario/evaluator-source evidence.
- Keep old evidence in place. Read legacy formats through their validators.
  Never weaken hashes, source scope or required telemetry for compatibility.

## Evaluate a bounded question

Use `scripts/run_evaluation_batch.py` for a finite list of explicitly supplied
cases. The operator's authorized question defines the cases and budget;
the runner never generates cases or launches training. It requires an idle GPU,
executes cases sequentially, retains one console log per attempt, publishes
lossless `telemetry.json.gz`, and seals one `manifest.json` and one `report.md`.
One batch creates one `evaluation_batch` event. Retries use new batch/attempt IDs.
Use `scripts/summarize_evaluation_batch.py` to group already completed evaluations
without moving or rewriting them. Read the run's `index.md` first; it is mutable
navigation, never hash-bound evidence. Finished reports and manifests are immutable.

For LW video require an idle CUDA GPU and one environment. Run a short Native
case with `video: true` first. Check the beginning, middle, end and both sides
of any reset manually before expanding the matrix. Reject terrain-only, blank,
frozen or off-target recordings as motion evidence. Frame counts and hashes
alone cannot establish visibility. Keep training and physics unchanged.
Only generate plots when they answer the question.
For turns, distinguish body yaw-rate tracking from accumulated world heading;
state averaging windows, resets and command transitions. One seed cannot prove a
universal speed threshold. Missing contact telemetry cannot establish foot contact.

For a single Native evaluation overlapping training, use the existing route with
explicit session authorization, normally one environment, at most 2,000 steps,
and no video. Record pre/post training progress and throughput. Stop only the
evaluation if it interferes; never restart or signal training automatically.

Require bundle validation before using a result. `result.json` is published last;
partial work files are not completed evaluations. Inspect `telemetry_status`,
`missing_required_signals`, `signal_status` and `metric_availability`. AMP-ROA needs
complete required telemetry for complete assessment or Pareto eligibility.
Missing signals are unknown, never zero. Simulation evidence is not hardware readiness.

## Export and archive a selected policy

For LW motion on Isaac Lab 3.1, use the v6 route in
[policy-export.md](references/policy-export.md#lw-motion-on-isaac-lab-31).
For LW velocity on Isaac Lab 3.1, use the v5 route in
[policy-export.md](references/policy-export.md#lw-velocity-on-isaac-lab-31).
The teacher policy needs privileged inputs. Keep the old LW v4 files read-only.
Treat the archive and any changes to an external deployment as separate actions.

ROA/AMP-ROA and BeyondMimic use the transactional export and archive workflow in
[policy-export.md](references/policy-export.md). An authorized bounded export may
overlap training when a fresh check establishes enough GPU memory and execution
headroom, including the exporter's expected peak and a recorded reserve. GPU
activity alone does not require waiting for idle. Follow the reference's resource
check and record training progress and throughput before and after; stop only the
owned export attempt on interference. Reusing and archiving a validated artifact
pair uses CPU and filesystem operations and needs no idle GPU.

For BeyondMimic, verify the saved configuration, motion reference and actual runner
before choosing the tensor contract. A stateless PPO network can consume history
already flattened by the environment; preserve that history and its reset behavior.
Archive the original CSV that generated the training NPZ alongside the models,
preserving its bytes, filename, sampling rate and columns. Do not derive a CSV
from NPZ or archive the NPZ file; retain its source path/hash in the manifest.
Read [BeyondMimic export and archive](references/policy-export.md#beyondmimic-export-and-archive).

## Assess and advise

Training health needs two identity-compatible observations and monotonic log or
TensorBoard steps. GPU utilization and file timestamps alone cannot prove progress.
Use the health and assessment scripts described in the advisor reference.
Missing, unapproved or scope/hash-invalid criteria force `insufficient_evidence`
and `indeterminate`; never equate reward, elapsed training or normal completion
with convergence. Never invent acceptance thresholds.

Compare checkpoints under matching scenarios, duration, seed, environment count
and approved criteria. Show alternatives and uncertainty; export only the user's
selected checkpoint. Require Native/JIT/ONNX parity at multiple times including
before and after reset. Preserve AMP-ROA time-major history, current-frame-only
normalization and actor input `[current_obs, code_vel, hist_latent]`.

For feedback, first check export/tensor/reset contracts, runtime differences and
physical timing/calibration before proposing training changes. State the current
value, proposed change, expected effect, counter-metric, risk and compatible
historical evidence. Keep `direct_parameter_change_supported` false.

## Authorization and final response

Do not start/stop/resume training, edit parameters, run adaptive campaigns, deploy,
install packages, delete user files, or commit/push repositories without applicable
user authorization. Preserve unrelated dirty files. Authorization already supplied
in the session is sufficient; ask only for a missing decision.

Before archiving a selected policy into policy_storage, follow the exact manifest, clean-storage, fast-forward pull,
collision and duplicate checks in `policy-export.md`. Name the archive directory
using the selected checkpoint's training run start time, formatted as
`YYYY-MM-DD-HH-MM-SS`, and pass it explicitly via the archiver's `--timestamp`.
Never use export time, archive time, or checkpoint modification time. For example,
run `2026-09-11_17-04-10` maps to archive directory `2026-09-11-17-04-10`.
Replacement requires separate
approval binding every existing file hash, including the original CSV when present.
Archive authorization does not authorize
Git commit/push. Every policy description must state:

> 仅可进入受监督实物测试；未经实物验证，不代表 hardware-ready。

Report the finding, limitations, next bounded action and links to the index/report.
Do not create a second prose report, per-case summary files, or a new event merely
to restate the same batch. Preserve raw evidence; a later fact belongs in a new batch.
