# robot_lab

[![Isaac Lab](https://img.shields.io/badge/Isaac_Lab-3.1.0-silver)](https://isaac-sim.github.io/IsaacLab/v3.1.0/)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://docs.python.org/3.12/)
![Linux x86-64](https://img.shields.io/badge/platform-linux--64-orange.svg)
[![License](https://img.shields.io/badge/license-Apache2.0-yellow.svg)](https://opensource.org/license/apache-2-0)

## LW tasks

This branch maintains the LW robot in leg and wheel modes. It uses native Isaac Lab 3.1
and RSL-RL 6.x without launching Isaac Sim Kit. Physics defaults to **OvPhysX**.
You can select **Newton MJWarp** independently of the viewer and sensor renderer.

Robot Lab registers **44 LW tasks**. Each of the 21 velocity training IDs has a
matching `-Play-v0` ID. The two BeyondMimic tasks each use one ID for training and playback.

| Family | Mode | Terrain and methods | Training IDs | Additional Play IDs |
|---|---|---|---:|---:|
| Velocity | Leg | Flat and Rough with normal PPO, DWAQ, ROA, AMP, AMP-DWAQ or AMP-ROA. Flat also supports CommandAMP. Rough adds teacher and student. | 15 | 15 |
| Velocity | Wheel | Flat and Rough with DWAQ or ROA. Rough adds teacher and student. | 6 | 6 |
| BeyondMimic | Leg and wheel | Flat, leg to wheel and wheel to leg | 2 | 0 |

Run `python scripts/tools/list_envs.py` from the repository root to list the exact
IDs. Discovery defers configuration loading. The CPU checks below exercise the
registered configurations before simulation.

The migration through phase 9.3B covered LW control and resets, native evaluation,
JIT and ONNX export, playback, materials and viewer appearance. The training launcher
checks stopped before learning. Synthetic policy checks do not establish convergence
or the performance of a trained checkpoint.

The previous training workflow and its documentation are available on `main`
(baseline `814b563`, Conda `isaacsim-5.1`). Both environments use editable source.
Save changes and finish running jobs before switching branches, then activate the matching environment.

## Install from source

Use Python 3.12, uv 0.14 and Linux x86-64 with a CUDA 13 capable NVIDIA driver.
Check the [upstream system requirements](https://isaac-sim.github.io/IsaacLab/v3.1.0/source/isaaclab/installation.html#system-requirements).
Keep a Git LFS checkout of [Isaac Lab v3.1.0](https://github.com/isaac-sim/IsaacLab/tree/v3.1.0)
next to this repository. The lock uses relative paths to that checkout. Its commit is
`ea68a5be7af4e4bc6d8f9d8d24f51c2a189af278`.

```text
parent/
├── IsaacLab-3.1.0/
└── robot_lab/
    ├── pyproject.toml
    ├── uv.lock
    └── source/robot_lab/
        ├── data/
        └── robot_lab/
```

### Fresh isolated environment

Run these commands from the root of `robot_lab`. Use the default dependency groups
to include the upstream development package and NVIDIA runtime. The first sync
needs access to the configured package indexes or a populated uv cache.

```bash
unset UV_PROJECT_ENVIRONMENT PYTHONPATH
git -C ../IsaacLab-3.1.0 rev-parse HEAD
uv lock --check
uv sync --frozen --python 3.12
uv sync --frozen --check
source .venv/bin/activate
isaaclab list_envs
```

The lock selects NumPy 2.4.6 to satisfy Numba 0.64.0. Isaac Lab's component
distributions have their own version numbers. In particular, the `isaaclab`
component of v3.1.0 is 52.2.1. The [upstream packaging override](https://github.com/isaac-sim/IsaacLab/blob/v3.1.0/pyproject.toml#L462-L464)
is pinned to 26.4 here. `uv pip check` therefore reports the OvPhysX `packaging<24`
constraint even when the environment matches the lock. Investigate any additional warnings.

### Existing workstation

The validated Conda environment already contains the 158 runtime dependencies.
Activate it and use its interpreter directly. A new checkout of this branch needs
one editable installation from the repository root.

```bash
conda activate isaaclab-3.1
unset PYTHONPATH UV_PROJECT_ENVIRONMENT
uv pip install --python "$CONDA_PREFIX/bin/python" --no-deps -e .
python scripts/tools/list_envs.py
```

Keep both the upstream and project `uv sync` commands out of this shared Conda prefix.
Do not add the legacy `rsl_rl/` directory to `PYTHONPATH`. The installed
`rsl-rl-lib-extras` distribution provides the `rsl_rl` module. The editable install
keeps assets under `source/robot_lab/data` and registers `robot_lab.tasks` via
[Isaac Lab's external project entry point](https://isaac-sim.github.io/IsaacLab/v3.1.0/source/developer-tools/template_generator.html).

## Verify the framework

From the repository root, run the CPU checks with the matching environment active.
They cover registration, backend selection and LW configuration without launching a simulator.

```bash
CUDA_VISIBLE_DEVICES="" python -B -m unittest \
  scripts.tests.test_isaaclab_imports scripts.tests.test_task_registry \
  scripts.tests.test_physics_presets scripts.tests.test_lw_velocity_cfg \
  scripts.tests.test_lw_beyondmimic_cfg
```

The following GPU checks use the local [LW model](source/robot_lab/data/Robots/LW)
and the registered flat-ground leg PPO task. Configure the Isaac Lab asset cache if
the scene needs external ground or lighting resources.

```bash
task=RobotLab-Isaac-Velocity-Flat-LW-leg-normal-ppo-v0
python scripts/tools/zero_agent.py --task "$task" --physics ovphysx --viz none --num_envs 4 --max_steps 12
python scripts/tools/random_agent.py --task "$task" --physics newton_mjwarp --viz none --num_envs 4 --max_steps 12
```

The bounded integration test runs zero and random actions with a reset between them.
It checks finite observations, actions and rewards, the selected backend and the
physics step count. Defaults are 16 environments and 1,000 control steps per policy.
Run each backend in a fresh process. Omit `--physics` to test the default preset.

```bash
python scripts/tests/test_isaaclab_runtime.py
python scripts/tests/test_isaaclab_runtime.py --physics newton_mjwarp
```

For a visible viewer use a graphical desktop and a writable log directory.

```bash
root="$PWD"
mkdir -p logs/viewer
(
  cd logs/viewer
  for backend in ovphysx newton_mjwarp; do
    for viewer in newton newton_rtx; do
      python "$root/scripts/tests/test_isaaclab_runtime.py" --physics "$backend" --viz "$viewer" --num_envs 1 --steps 32
    done
  done
)
```

## Check the LW asset

Use the active 3.1 environment and start from the repository root. The tool uses the
project physics presets and a flat ground plane. Each control step advances four
5 ms physics steps. The open-loop command changes direction every 25 control
steps, with the robot reset between windows. These checks exercise contact and
reset behavior without requiring a balancing policy.

```bash
python scripts/tests/test_lw_asset_cfg.py
python scripts/tests/test_lw_collision.py
python scripts/tools/check_lw_asset.py --mode leg --num_envs 1 --steps 1000
python scripts/tools/check_lw_asset.py --mode wheel --physics newton_mjwarp --num_envs 16 --steps 2000

for backend in ovphysx newton_mjwarp; do
  for mode in leg wheel; do
    for test in actuators contacts dynamics; do
      python -m "scripts.tests.test_lw_${test}" --physics "$backend" --mode "$mode"
    done
  done
done
```

To inspect one robot, use `--num_envs 1 --viz newton` or `--num_envs 1 --viz newton_rtx`.
Launch from a writable log directory using the absolute script path as in the viewer
example above. The optional `--capture_dir` takes an existing directory and refuses
to overwrite a frame. Use a fresh capture directory for each repeat.

### Integrating LW in a 3.1 scene

Use [make_lw_cfg](source/robot_lab/robot_lab/assets/LW.py) or copy `LW_LEG_CFG` /
`LW_WHEEL_CFG` with `.replace(prim_path="{ENV_REGEX_NS}/Robot")`. Both modes expose the
same public joint order. Right precedes left for each of hip, thigh, shank, foot
and wheel. The first eight channels use position targets and the last two use
velocity targets. Look up contact sensors by name separately from body indices.

| Actuator group | Kp | Kd | Effort cap (N·m) | Rated speed (rad/s) | Delay in 5 ms steps |
|---|---:|---:|---:|---:|---|
| `legs` | 90 | 3 | 120 | 20 | 0–3 in leg mode, 0–6 in wheel mode |
| `foots` | 28 | 1.4 | 27 | 10 | 0–3 |
| `wheels` | 0 | 0.5 | 40 | 33 | 0–3 |

Keep the default native actuator path. During each reset call
`reset_lw_actuator_delays(robot, env_ids)` after clearing the scene buffers and before
the first command. Pass a device tensor of selected rows or `None` for the full batch.
The [standalone fixture](scripts/tools/check_lw_asset.py) shows this integration.
Loading the asset alone leaves the [native fixed delay](https://isaac-sim.github.io/IsaacLab/v3.1.0/source/concepts/actuators.html)
at its configured maximum. The helper samples one lag per environment and group and writes
it through the public Newton actuator API on both backends.

Use `lw_rated_joint_speeds(robot.cfg)` for task speed thresholds. Native delayed PD
returned zeros in `soft_joint_vel_limits` on this stack. The solver limits come from
the USD. OvPhysX enforces the wheel speed limit and
[MJWarp ignores that constraint](https://isaac-sim.github.io/IsaacLab/v3.1.0/source/how-to/prepare_asset_for_newton.html).
Inspect the separate driven and external-torque tests before comparing policies.

All collision edits apply only to the spawned scene. Newton requires collision schemas
on the eleven convex meshes. OvPhysX needs its group slot for environment isolation,
so the spawner expands the four authored groups into 45 equivalent body-pair exclusions.
The source USD layers and geometry stay unchanged. Keep environment collision filtering enabled.

## Adding an LW task

Keep `gym.register` in a task package's `__init__.py`. Use import strings for
environment and agent configurations to keep discovery independent of training code.
Update the [expected LW task IDs](scripts/tests/test_task_registry.py) and the table above.
Create the simulation configuration with the [project preset](source/robot_lab/robot_lab/sim/physics_cfg.py).

```python
from isaaclab.sim import SimulationCfg
from robot_lab.sim import RobotLabPhysicsCfg

sim = SimulationCfg(dt=0.005, render_interval=4, physics=RobotLabPhysicsCfg())
```

Select `--physics ovphysx` or `--physics newton_mjwarp` independently from
`--viz none`, `--viz newton` or `--viz newton_rtx`. Use `renderer=ovrtx` for
tasks configured with RTX sensors. See [Backends and presets](https://isaac-sim.github.io/IsaacLab/v3.1.0/source/concepts/backends_and_presets.html).

## LW launchers

The [training entry point](scripts/reinforcement_learning/rsl_rl/train.py) uses
TensorBoard logging by default in the LW shell launchers. Add `--tensorboard` to
start the local dashboard. These commands print options without starting a run.

```bash
bash scripts/start_normal_ppo.sh --help
bash scripts/start_beyondmimic.sh --help
bash scripts/start_play.sh --help
bash scripts/start_play_beyondmimic.sh --help
```

For [playback](scripts/reinforcement_learning/rsl_rl/play.py), select a matching
RSL-RL 6.x run with its saved configuration and checkpoint. The velocity launcher
selects the Play variant automatically. The examples below use the latest matching
run and stop after 500 control steps.

```bash
bash scripts/start_play.sh --type leg --terrain Flat --method normal-ppo --checkpoint latest --num_envs 1 --max_steps 500
bash scripts/start_play_beyondmimic.sh --type wheel --checkpoint latest --max_steps 500
```

For reference motion without a policy, see [LW motion conversion and replay](scripts/tools/beyondmimic/README.md).

> [!NOTE]
> If you want to run policy in gazebo or real robot, please use [rl_sar](https://github.com/fan-ziqi/rl_sar) project.
>
> Discuss in [Github Discussion](https://github.com/fan-ziqi/robot_lab/discussions) or [Discord](http://www.robotsfan.com/dc_robot_lab).

## Citation

Please cite the following if you use this code or parts of it:

```
@software{fan-ziqi2024robot_lab,
  author = {Ziqi Fan},
  title = {robot_lab: RL Extension Library for Robots, Based on IsaacLab.},
  url = {https://github.com/fan-ziqi/robot_lab},
  year = {2024}
}
```

## Acknowledgements

The project uses some code from the following open-source code repositories:

- [linden713/humanoid_amp](https://github.com/linden713/humanoid_amp)
- [HybridRobotics/whole_body_tracking](https://github.com/HybridRobotics/whole_body_tracking)
