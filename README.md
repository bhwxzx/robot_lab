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
JIT and ONNX export, playback, materials and viewer appearance. Phase 10.5 added
task and agent checks for training. Phase 10.6 migrated LW ground materials to
the current PhysX configuration. In phase 10.7, training, playback and distillation
share the same RSL-RL installation check. The CPU checks stop before simulation and learning.
Synthetic policy checks do not establish convergence or the performance of a
trained checkpoint.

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

### Validate and convert URDF and MJCF models

The [URDF](scripts/tools/convert_urdf.py) and [MJCF](scripts/tools/convert_mjcf.py)
tools run without a simulator or viewer. Use `--validate-only` in the regular
Isaac Lab 3.1 environment to check inputs and converter settings without writing
files. The URDF check inspects the link tree, joint names and local mesh paths.
The MJCF check compiles the model with MuJoCo on the CPU, including referenced
files. These checks do not verify a generated USD.

```bash
bash scripts/urdf_to_usd.sh --validate-only
python -B scripts/tools/convert_mjcf.py path/to/model.xml --validate-only
```

The [LW shortcut](scripts/urdf_to_usd.sh) selects the checked-in `LW.urdf` and
sets position control with zero drive stiffness and damping. It leaves the base
free and fixed joints unmerged by default. The generic URDF command defaults to
stiffness 100 and damping 1. Use `--joint-stiffness`, `--joint-damping`,
`--joint-target-type` and `--merge-joints` to override those settings.
Both converters accept `--fix-base`. MJCF supports `--merge-mesh`,
`--collision-from-visuals`, `--self-collision` and `--import-physics-scene`.
It rejects the obsolete `--import-sites` and `--make-instanceable` options.

**Converting models on the existing workstation.** The `isaaclab-3.1` Conda
environment can run both standalone importers. The tools never install packages
or start Kit. With the optional packages installed, run these checks from the
repository root. They convert the LW URDF and Newton's `nv_ant.xml` in temporary
directories and reopen the USD layers on the CPU.

```bash
conda activate isaaclab-3.1
unset PYTHONPATH UV_PROJECT_ENVIRONMENT
CUDA_VISIBLE_DEVICES="" ROBOT_LAB_TEST_IMPORTERS=1 python -B -m unittest -v \
  scripts.tests.test_lw_asset_cfg.AssetConversionTests.test_real_lw_urdf \
  scripts.tests.test_lw_asset_cfg.AssetConversionTests.test_real_ant_mjcf
```

**Adding the optional wheels to a base installation.** The project lock omits
the standalone importers. For the Python 3.12 Linux x86-64 environment above,
the `isaaclab-dev[importers]` dependencies in the sibling v3.1.0 checkout's
`uv.lock` add the following packages. Keep the project's NumPy 2.4.6 for Numba
and reuse its MuJoCo Core 4.1.0, USD Exchange 3.0.1 and PhysX USD schemas.

| Packages | Versions used with this checkout |
|---|---|
| NVIDIA importers and schemas | `isaacsim-asset-isolated==6.2.0.1`, `isaacsim-robot-schema==6.2.0.0` |
| Conversion and validation | `urdf-usd-converter==0.3.4`, `mujoco-usd-converter==0.11.0`, `usd-optimize==1.3.1`, `usd-validation-nvidia==1.22.0` |
| Geometry | `tinyobjloader==2.0.0rc13`, `numpy-stl==4.1.4`, `python-utils==5.0.0` |
| MuJoCo | `mujoco==4.1.0`, `mujoco-studio==4.1.0`, `mujoco-studio-wasm==4.1.0` |
| Windowing and transport | `glfw==2.11.1`, `pyopengl==4.0.0a1`, `websockets==17.4` |

Use the [v3.1.0 overrides](https://github.com/isaac-sim/IsaacLab/blob/ea68a5be7af4e4bc6d8f9d8d24f51c2a189af278/pyproject.toml#L441-L457)
when reviewing dependency checks. The NVIDIA wheels declare older versions of
USD Exchange, MuJoCo, Newton USD schemas, the MuJoCo USD converter and USD
Optimize. With these exact versions, `uv pip check` reports six pin mismatches
in addition to the OvPhysX packaging constraint above. Check any further
differences before proceeding. An unconstrained install can downgrade these
packages. Keep both lock files and the editable Isaac Lab checkout intact.

1. Stop jobs using the environment. Record its installed versions and check
   the base installation with `python -B -m unittest scripts.tests.test_isaaclab_imports`.
2. For each missing package above, obtain a compatible wheel using its URL and
   SHA256 in the upstream lock. Set `WHEELS` to a directory containing only those
   verified wheels and `STAGE` to a fresh, empty temporary directory. Preview the
   additions with the active interpreter.

   ```bash
   uv pip install --python "$CONDA_PREFIX/bin/python" --prefix "$STAGE" \
     --no-config --offline --no-index --no-deps --only-binary :all: --link-mode copy \
     --dry-run "$WHEELS"/*.whl
   ```

3. If the preview contains only the expected additions, repeat without
   `--dry-run` to unpack into `STAGE`. Check the wheel records and compare
   `bin/`, `lib/` and `share/` against the corresponding paths in `CONDA_PREFIX`.
   Stop on any differing file at an existing path. The two NVIDIA wheels share
   an identical `isaacsim` entry point. MuJoCo and MuJoCo Core share an identical
   `mujoco/__init__.py`. Preserve that file during installation and removal.
4. Copy only missing files from the three staged directories into the matching
   Conda directories, preserving permissions. Recheck all previous versions,
   the package imports and both conversion tests before resuming work.

**Keeping the output.** Use a fresh directory for each model.

```bash
bash scripts/urdf_to_usd.sh --output_dir logs/asset_conversion/lw_001
python -B scripts/tools/convert_urdf.py path/to/robot.urdf --output_dir logs/asset_conversion/urdf_001
python -B scripts/tools/convert_mjcf.py path/to/model.xml --output_dir logs/asset_conversion/mjcf_001
```

Replace the old positional USD filename with `--output_dir` and a **new directory**
outside `source/robot_lab/data/Robots`. Relative paths use the caller's working
directory. Symlinks, parent traversal and existing destinations are rejected.
Keep the whole directory together, including `.asset_hash`, `config.yaml` and
the nested USD layers. Use the printed USD path, which can differ from the input
stem. After a failed conversion, inspect the partial output and choose a fresh
directory for a retry.

The active LW asset is `LW_description/usd/LW.usda`. It uses the portable
`physics` variant with nested rigid bodies under `Geometry/base_link`. To
update it, validate a fresh conversion first. Copy the generated root file and
its complete relative `payloads/` tree together, preserving all eight layers
and checking their hashes. Keep the converter metadata with the original
conversion for provenance. The training task reads only the deployed USD tree.
The source URDF remains at `LW_description/LW.urdf`.
For the Ant example, the importer preserves motor targets in the `mujoco` variant
and reports unsupported built-in textures and lights.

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

The asset has a convex mesh per body. Self-collisions remain enabled. During
spawn, [LW.py](source/robot_lab/robot_lab/assets/LW.py) excludes only the two
base-to-thigh pairs because the single convex hulls overlap at both nominal
poses. The spawner leaves the source layers unchanged. Keep environment
collision filtering enabled.

In robot-and-terrain scenes the velocity base sensor and BeyondMimic Wheel
thigh/shank termination subtract all internal normal-force vectors from net
force before testing the 1 N threshold. Both sample all four physics steps.
The general velocity contact sensor still uses three samples for observations
and rewards. BeyondMimic Leg has no thigh/shank ground termination.

To check an independent conversion, set `ROBOT_LAB_TEST_LW_USD` to the
absolute path of its root layer and run `python -B -m unittest scripts.tests.test_lw_collision`.
The optional `--usd PATH --filter none|thighs|reference` mode of
`python -B -m scripts.tests.test_lw_dynamics` compares open-loop resets.
The 45-pair reference is diagnostic only.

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

The LW shell launchers select the training task and use TensorBoard logging by
default. Add `--tensorboard` to start the local dashboard. For direct use of
[train.py](scripts/reinforcement_learning/rsl_rl/train.py), pass the exact
registered training ID to `--task`. Velocity IDs ending in `-Play-v0` are for
playback only. Each BeyondMimic ID supports both training and playback.

The default agent is `rsl_rl_cfg_entry_point`. Only the flat leg CommandAMP
task also accepts `--agent rsl_rl_velocity_cfg_entry_point`. The launcher
selects `rsl_rl` automatically and checks that Python resolves the module
from the installed `rsl-rl-lib-extras` 6.x distribution. An explicit
`--rl_library rsl_rl` is optional. Spell out each of `--task`, `--agent` and
`--rl_library` and pass each at most once.

To verify the active interpreter before training or playing a policy, run
`python -B -m robot_lab.rl.rsl_rl_runtime`. It exits silently on success.
The check compares the module Python would import with the file provided by
`rsl-rl-lib-extras` 6.x. A mismatch stops playback before checkpoint lookup and
stops the distillation launcher before it starts its shared TensorBoard dashboard.
If the paths differ, check `python -c "import sys; print(sys.executable)"` and
remove the legacy `rsl_rl/` directory from `PYTHONPATH`. For a missing package
or an incompatible version, activate the matching [project environment](#install-from-source).

These commands print options without starting a run.

```bash
python -B scripts/reinforcement_learning/rsl_rl/train.py --help
bash scripts/start_normal_ppo.sh --help
bash scripts/start_beyondmimic.sh --help
bash scripts/start_play.sh --help
bash scripts/start_play_beyondmimic.sh --help
```

The following CPU test intercepts the training call and resolves 24 task and
agent combinations across 23 training IDs. It checks the default settings,
explicit OvPhysX and Newton MJWarp for a total of 72 configurations.

```bash
CUDA_VISIBLE_DEVICES="" python -B -m unittest scripts.tests.test_lw_train_launchers.LauncherTests
```

For [playback](scripts/reinforcement_learning/rsl_rl/play.py), select a matching
RSL-RL 6.x run with its saved configuration and checkpoint. The velocity launcher
selects the Play variant automatically. The examples below use the latest matching
run and stop after 500 control steps.

```bash
bash scripts/start_play.sh --type leg --terrain Flat --method normal-ppo --checkpoint latest --num_envs 1 --max_steps 500
bash scripts/start_play_beyondmimic.sh --type wheel --checkpoint latest --max_steps 500
```

For BeyondMimic reference motion, see [LW motion conversion and replay](scripts/tools/beyondmimic/README.md).

### Export LW rough terrain for MuJoCo

Run the [terrain exporter](scripts/tools/terrain/export_terrain.py) with the active
Isaac Lab 3.1 Python environment. It uses the CPU and starts no simulator or viewer.
The exporter copies the LW rough terrain and stairs preset, samples a 4×4 layout
at maximum difficulty and disables curriculum, caching and the outer border.

```bash
bash scripts/export_terrain.sh --output_dir logs/terrain/lw_rough_001 --resolution 0.02 --seed 42
```

Choose a **new** output directory for each run. Relative paths use the caller's
working directory. Existing directories, symlinks and `..` components are rejected.
The default seed is 42. Reuse it with the same environment and grid spacing to
reproduce the layout and heights. The default spacing of 0.02 m gives 1601×1601
samples over 32×32 m, including both edges. If the spacing does not divide the
extent evenly, the exporter rounds up the interval count.

Keep the two output files together.

- `blind_rough_and_stairs_terrain.png` stores 16-bit heights with positive Y at the top.
- `blind_rough_and_stairs_terrain_info.txt` contains a complete MJCF model. Load it
  with `mujoco.MjModel.from_xml_path` or copy its `hfield` and `geom` into your model.
  Keep the geometry's Z offset at the sampled minimum. The vertical scale covers
  the full height range and the base thickness is 0.1 m. A flat map uses zero
  pixels and a 1 m scale. MuJoCo 4.1 decodes PNG heights at 8-bit precision.

### Replay an LW Leg AMP recording

Use [replay_amp_data.py](scripts/tools/amp/replay_amp_data.py) with a released AMP
text file or its paired RSI NPZ. Keep both release directories together, including
their checksum lists and the RSI manifest. The CPU loader checks the complete
pairing and validates the selected clip before importing the simulator.

```bash
release=source/robot_lab/robot_lab/datasets/LW/lw_grid153_125hz_tracking_002_heading_velocity
clip=motion_vx0.4_wz0_episode
python -B scripts/tools/amp/replay_amp_data.py --motion_file "$release/motion_amp_expert/$clip.txt" --validate-only
python -B scripts/tools/amp/replay_amp_data.py --motion_file "${release}_rsi/motion_rsi/$clip.npz" \
  --physics ovphysx --viz newton_gl --frames 300 --loops 1
```

The 28 AMP features include heading-frame velocities and joint offsets. RSI supplies
the full world pose, root-link velocity and absolute joint states. Playback starts
at frame zero and includes acceleration and braking when you omit `--frames`.
Each pass refreshes forward kinematics without stepping physics or running a policy.
The viewer follows the robot. Use `--fps` to change display speed only.

Choose `--physics ovphysx` (default) or `--physics newton_mjwarp` independently
of `--viz none` (default) or `--viz newton_gl`. Only `--validate-only` skips
simulation setup. Legacy visualization clips and standalone 22-column files
are unsupported. The training loader still selects 22 features for standard AMP
and all 28 for CommandAMP.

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
