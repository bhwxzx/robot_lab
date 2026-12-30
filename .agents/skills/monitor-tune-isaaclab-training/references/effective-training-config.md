# Effective training configuration evidence

Use the two RSL-RL files written before `runner.learn()` as the authoritative
effective configuration for a run.

- `<absolute-run-log>/params/env.yaml` contains the resolved environment,
  reward, scene, command, observation, randomization, and termination config.
- `<absolute-run-log>/params/agent.yaml` contains the resolved runner,
  algorithm, seed, iteration, logger, and optimization config.

Keep the full YAML for reproducibility. Console metrics, TensorBoard scalars
and W&B metadata can corroborate progress. They cannot reconstruct these files.

## Capture contract

Run from the repository root with Python 3.12 active in `isaaclab-3.1` or the
isolated environment built from this project's `uv.lock`. Use the matching
environment on older branches. The [run identity](run-identity.md) determines
the configuration schema independently of the interpreter.

Set `ABSOLUTE_RUN_LOG_DIRECTORY` to the canonical absolute training directory
under the recorded repository's `logs/rsl_rl/`. Its final component must match
the run ID. Wait for both YAML files. The evidence directory for this run is
`<repository>/learnings/policy_tuning/<task>/<run-id>/`.

### Version 2 config content for new batches

Set `CONTEXT_PATH` to the absolute `path` returned by the v2 context capture.
Omit `--output`. The helper chooses the path and rejects an explicit output.

```bash
python -B \
  .agents/skills/monitor-tune-isaaclab-training/scripts/capture_effective_training_config.py \
  "$CONTEXT_PATH" --log-dir "$ABSOLUTE_RUN_LOG_DIRECTORY"
```

The JSON receipt contains `path` and `sha256`. The helper stores
`provenance/config-<file-sha256>.json` under the run's evidence directory.
It reuses an existing file only when the bytes match exactly. V2 omits
`run_identity_sha256`, so distinct source contexts can share an identical
configuration. Keep both the context and configuration references in each
result, event and selection.

### Version 1 config for a legacy identity

Prepare a new [legacy snapshot](evidence-layout.md#legacy-layout-v1) and
validate its host-local identity. Use the snapshot's absolute paths for
`SOURCE_IDENTITY_PATH` and `EFFECTIVE_CONFIG_PATH`. V1 capture requires
`--output` to name a new file in an existing directory. History queries
require the path `evidence/source/effective-config-<snapshot-id>.json`
under the run's evidence directory.

```bash
python -B \
  .agents/skills/monitor-tune-isaaclab-training/scripts/capture_effective_training_config.py \
  "$SOURCE_IDENTITY_PATH" --log-dir "$ABSOLUTE_RUN_LOG_DIRECTORY" \
  --output "$EFFECTIVE_CONFIG_PATH"
```

The v1 receipt contains `version`, `evidence_path`, `sha256` and
`effective_config_fingerprint`. The file binds the exact identity through
`run_identity_sha256`. Existing output files are rejected.

### Checks shared by both versions

Both versions reject symlinks, missing files, duplicate YAML keys, non-finite
values, changes during capture and mismatches in the task command, run and
experiment directories, seed or runner. The helper reads YAML nodes without
constructing Python-tagged objects.

Both record the task, run, host, resolved runner, seed and algorithm, plus the
absolute path, UTF-8 content, size and SHA-256 of each YAML file. The reward
inventory includes disabled `null` terms. Selected training values and reward
weights support review. Keep the training command and repository source hashes
alongside the captured configuration.

For a [history query](experience-query.md#query-contract), take the configuration
path from `path` (v2) or `evidence_path` (v1). In both cases pass the receipt's
`sha256` as the whole-file hash. The semantic fingerprints describe the
environment, agent, reward subtree and combined configuration separately.
Matching fingerprints alone cannot establish which files the live process used.

## Revalidation and comparison

Before recording or querying version-3/4/5 experience, re-read the artifact as a
regular non-symlinked file, verify its whole-file SHA-256, and recompute the
embedded env/agent source hashes, reward inventory, selected training values,
resolved identity, and all four semantic fingerprints. Verify the matching
context and configuration together, including the identity hash for v1.

Parameter comparison reparses both embedded YAML documents and emits a stable,
complete JSON-Pointer-ordered semantic diff. It separately indexes reward
weight and selected training-parameter changes. Exceeding the configured diff
entry bound fails the comparison. The diff describes changes between captured
configurations. It cannot establish what caused a training outcome.

Event versions are independent of the configuration schema. Lifecycle events
use version 4 and new batch events use version 5. Both reference the
configuration by its absolute path, whole-file SHA-256, effective-config
fingerprint and reward fingerprint. Version 3 may prove context compatibility,
but it cannot prove version-4 outcome completeness. Versions 1 and 2 remain
readable but cannot provide verified effective-configuration history.
