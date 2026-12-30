# Description

Summarize the change, the problem it solves and any new dependencies. Link related issues.

## Type of change

- [ ] Bug fix
- [ ] New feature
- [ ] Breaking change (describe the migration steps above)
- [ ] Documentation, tests or tooling

## Verification

List the commands you ran and their results. State what you skipped and why.

- Static checks and CPU configuration tests, including any pre-commit checks
- Native runtime tests, including task ID, physics backend, viewer and sensor renderer if applicable

<!-- Formatting hooks can edit files. Use a clean checkout for a full pre-commit run and review the diff. -->

## Checklist

Mark the items that apply to this change.

- [ ] The affected paths work with Python 3.12 and native Isaac Lab 3.1 without requiring Isaac Sim Kit.
- [ ] `python -B -m robot_lab.rl.rsl_rl_runtime` confirms that `rsl_rl` resolves to the installed `rsl-rl-lib-extras` 6.x package.
- [ ] Physics selection (`ovphysx` or `newton_mjwarp`) stays independent of visualization and sensor rendering.
- [ ] I reviewed the diff for unintended changes to assets, datasets, logs and archived evidence.
- [ ] My changes introduce no new warnings.
- [ ] My name appears in `CONTRIBUTORS.md`.
