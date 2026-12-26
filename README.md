# robot_lab

[![Isaac Lab](https://img.shields.io/badge/Isaac_Lab-3.1.0-silver)](https://isaac-sim.github.io/IsaacLab/v3.1.0/)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://docs.python.org/3.12/)
![Linux x86-64](https://img.shields.io/badge/platform-linux--64-orange.svg)
[![License](https://img.shields.io/badge/license-Apache2.0-yellow.svg)](https://opensource.org/license/apache-2-0)

## Migration status

This branch runs the Isaac Lab 3.1 framework without launching Isaac Sim Kit. The project
physics preset defaults to **OvPhysX** and also supports **Newton MJWarp**.

| Capability | Coverage through phase 4 |
|---|---|
| Task discovery | 95 Gymnasium registrations, including 45 LW entries. Configuration loading is deferred. |
| GPU simulation | Upstream flat Go2 with the project physics preset, zero and random actions, resets and finite tensor checks |
| Visualization | Newton Viewer in OpenGL and RTX modes with both physics backends |
| LW asset | Leg and wheel poses, native delayed PD, collision filters, contacts and partial resets on flat ground |
| LW tasks | Task observations, commands, rewards, randomization and termination logic still need porting |
| Training and evaluation | Existing training scripts, custom runners, policy exports and checkpoints still need porting |

**Use the tests below to validate this branch.** Listing an ID establishes discovery only.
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

From the repository root, with the matching environment active, run the CPU checks.

```bash
python scripts/tests/test_isaaclab_imports.py
python scripts/tests/test_task_registry.py
python scripts/tests/test_physics_presets.py
```

The GPU checks need the upstream Go2 assets. When reusing the existing workstation
cache, set `ISAACSIM_ASSET_ROOT` to `$HOME/.cache/isaaclab/assets/6.3`. On a new host
configure the asset source separately. Python package installation does not download the robot data.

```bash
python scripts/tools/zero_agent.py --task Isaac-Velocity-Flat-UnitreeGo2 --physics ovphysx --viz none --num_envs 4 --max_steps 12
python scripts/tools/random_agent.py --task Isaac-Velocity-Flat-UnitreeGo2 --physics newton_mjwarp --viz none --num_envs 4 --max_steps 12
```

These wrappers use the upstream task's own defaults. To test **Robot Lab's default**,
use the process-local Go2 fixture below. Each call runs both zero and random actions
with a reset between them. The default budget is 16 environments and 1,000 control
steps per policy. The test never changes the registered project tasks.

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

## Adding a task

Keep `gym.register` in a task package's `__init__.py`. Use import strings for
environment and agent configurations to keep discovery independent of training code.
Create the simulation configuration with the [project preset](source/robot_lab/robot_lab/sim/physics_cfg.py).

```python
from isaaclab.sim import SimulationCfg
from robot_lab.sim import RobotLabPhysicsCfg

sim = SimulationCfg(dt=0.005, render_interval=4, physics=RobotLabPhysicsCfg())
```

Select `--physics ovphysx` or `--physics newton_mjwarp` independently from
`--viz none`, `--viz newton` or `--viz newton_rtx`. Use `renderer=ovrtx` for
tasks configured with RTX sensors. See [Backends and presets](https://isaac-sim.github.io/IsaacLab/v3.1.0/source/concepts/backends_and_presets.html).

## Registered robot examples

This selection is a catalog of historical task IDs. Use `isaaclab list_envs` for the full registry.

| Category   | Robot Model         | Environment Name (ID)                                      | Screenshot |
|------------|---------------------|------------------------------------------------------------|------------|
| **Quadruped** | [Anymal D](https://www.anybotics.com/robotics/anymal) | RobotLab-Isaac-Velocity-Rough-Anymal-D-v0 | <img src="./docs/imgs/anymal_d.png" alt="anymal_d" width="75"> |
|            | [Unitree Go2](https://www.unitree.com/go2) | RobotLab-Isaac-Velocity-Rough-Unitree-Go2-v0 | <img src="./docs/imgs/unitree_go2.png" alt="unitree_go2" width="75"> |
|            | [Unitree B2](https://www.unitree.com/b2) | RobotLab-Isaac-Velocity-Rough-Unitree-B2-v0 | <img src="./docs/imgs/unitree_b2.png" alt="unitree_b2" width="75"> |
|            | [Unitree A1](https://www.unitree.com/a1) | RobotLab-Isaac-Velocity-Rough-Unitree-A1-v0 | <img src="./docs/imgs/unitree_a1.png" alt="unitree_a1" width="75"> |
|            | [Deeprobotics Lite3](https://www.deeprobotics.cn/robot/index/product1.html) | RobotLab-Isaac-Velocity-Rough-Deeprobotics-Lite3-v0 | <img src="./docs/imgs/deeprobotics_lite3.png" alt="Lite3" width="75"> |
|            | [Zsibot ZSL1](https://www.zsibot.com/zsl1) | RobotLab-Isaac-Velocity-Rough-Zsibot-ZSL1-v0 | <img src="./docs/imgs/zsibot_zsl1.png" alt="zsibot_zsl1" width="75"> |
|            | [Magiclab MagicDog](https://www.magiclab.top/dog) | RobotLab-Isaac-Velocity-Rough-MagicLab-Dog-v0 | <img src="./docs/imgs/magiclab_magicdog.png" alt="magiclab_magicdog" width="75"> |
| **Wheeled** | [Unitree Go2W](https://www.unitree.com/go2-w) | RobotLab-Isaac-Velocity-Rough-Unitree-Go2W-v0 | <img src="./docs/imgs/unitree_go2w.png" alt="unitree_go2w" width="75"> |
|            | [Unitree B2W](https://www.unitree.com/b2-w) | RobotLab-Isaac-Velocity-Rough-Unitree-B2W-v0 | <img src="./docs/imgs/unitree_b2w.png" alt="unitree_b2w" width="75"> |
|            | [Deeprobotics M20](https://www.deeprobotics.cn/robot/index/lynx.html) | RobotLab-Isaac-Velocity-Rough-Deeprobotics-M20-v0 | <img src="./docs/imgs/deeprobotics_m20.png" alt="deeprobotics_m20" width="75"> |
|            | [DDTRobot Tita](https://directdrive.com/product_TITA) | RobotLab-Isaac-Velocity-Rough-DDTRobot-Tita-v0 | <img src="./docs/imgs/ddtrobot_tita.png" alt="ddtrobot_tita" width="75"> |
|            | [Zsibot ZSL1W](https://www.zsibot.com/zsl1) | RobotLab-Isaac-Velocity-Rough-Zsibot-ZSL1W-v0 | <img src="./docs/imgs/zsibot_zsl1w.png" alt="zsibot_zsl1w" width="75"> |
|            | [Magiclab MagicDog-W](https://www.magiclab.top/dog-w) | RobotLab-Isaac-Velocity-Rough-MagicLab-Dog-W-v0 | <img src="./docs/imgs/magiclab_magicdog_w.png" alt="magiclab_magicdog_w" width="75"> |
| **Humanoid** | [Unitree G1](https://www.unitree.com/g1) | RobotLab-Isaac-Velocity-Rough-Unitree-G1-v0 | <img src="./docs/imgs/unitree_g1.png" alt="unitree_g1" width="75"> |
|             | [Unitree H1](https://www.unitree.com/h1) | RobotLab-Isaac-Velocity-Rough-Unitree-H1-v0 | <img src="./docs/imgs/unitree_h1.png" alt="unitree_h1" width="75"> |
|             | [FFTAI GR1T1](https://www.fftai.com/products-gr1) | RobotLab-Isaac-Velocity-Rough-FFTAI-GR1T1-v0 | <img src="./docs/imgs/fftai_gr1t1.png" alt="fftai_gr1t1" width="75"> |
|             | [FFTAI GR1T2](https://www.fftai.com/products-gr1) | RobotLab-Isaac-Velocity-Rough-FFTAI-GR1T2-v0 | <img src="./docs/imgs/fftai_gr1t2.png" alt="fftai_gr1t2" width="75"> |
|             | [Booster T1](https://www.boosterobotics.com/) | RobotLab-Isaac-Velocity-Rough-Booster-T1-v0 | <img src="./docs/imgs/booster_t1.png" alt="booster_t1" width="75"> |
|             | [RobotEra Xbot](https://www.robotera.com/) | RobotLab-Isaac-Velocity-Rough-RobotEra-Xbot-v0 | <img src="./docs/imgs/robotera_xbot.png" alt="robotera_xbot" width="75"> |
|             | [Openloong Loong](https://www.openloong.net/) | RobotLab-Isaac-Velocity-Rough-Openloong-Loong-v0 | <img src="./docs/imgs/openloong_loong.png" alt="openloong_loong" width="75"> |
|             | [RoboParty ATOM01](https://roboparty.cn/) | RobotLab-Isaac-Velocity-Rough-RoboParty-ATOM01-v0 | <img src="./docs/imgs/roboparty_atom01.png" alt="roboparty_atom01" width="75"> |
|             | [Magiclab MagicBot-Gen1](https://www.magiclab.top/human) | RobotLab-Isaac-Velocity-Rough-MagicLab-Bot-Gen1-v0 | <img src="./docs/imgs/magiclab_magicbot_gen1.png" alt="magiclab_magicbot_gen1" width="75"> |
|             | [Magiclab MagicBot-Z1](https://www.magiclab.top/z1) | RobotLab-Isaac-Velocity-Rough-MagicLab-Bot-Z1-v0 | <img src="./docs/imgs/magiclab_magicbot_z1.png" alt="magiclab_magicbot_z1" width="75"> |

> [!NOTE]
> If you want to run policy in gazebo or real robot, please use [rl_sar](https://github.com/fan-ziqi/rl_sar) project.
>
> Discuss in [Github Discussion](https://github.com/fan-ziqi/robot_lab/discussions) or [Discord](http://www.robotsfan.com/dc_robot_lab).

## Motion data credits

The original Unitree G1 examples used the following sources. Follow their respective licenses.

- Unitree-retargeted LAFAN1 Dataset is available
    on [HuggingFace](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)
- Sidekicks are from [KungfuBot](https://kungfu-bot.github.io/)
- Cristiano Ronaldo celebration is from [ASAP](https://github.com/LeCAR-Lab/ASAP).
- Balance motions are from [HuB](https://hub-robot.github.io/)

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
