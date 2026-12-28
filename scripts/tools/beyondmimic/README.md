# LW 参考轨迹转换与回放

在仓库根目录使用 Conda `isaaclab-3.1` 的 Python 3.12。两个 LW 入口使用本地机器人 USD 和 Isaac Lab 3.1 Native。它们不会启动 Kit、加载策略或训练模型。G1 工具有独立的依赖和数据格式。

## 转换一份参考轨迹

下面的命令在已有的 `logs/` 下独占创建一个新目录。每份制品单独占用一个目录，其中的 `conversion_manifest.json` 与 NPZ 配套。再次运行时请指定另一个新目录。

```bash
DATA=source/robot_lab/robot_lab/datasets/LW/motion_beyondmimic/se3_trajopt
TOOLS=scripts/tools/beyondmimic
python -B "$TOOLS/csv_to_npz_LW.py" \
  --input_file "$DATA/leg_to_wheel/2026-10-08/leg_to_wheel_transform_60hz.csv" \
  --input_fps 60 --output_fps 50 --robot LW_Leg --physics ovphysx \
  --output_name logs/lw-leg-reference/leg_to_wheel_transform_50hz.npz
```

| 任务 | --robot | 相对于 DATA 的原始输入 |
|---|---|---|
| 腿转轮 | `LW_Leg` | `leg_to_wheel/2026-10-08/leg_to_wheel_transform_60hz.csv` |
| 轮转腿、动态轮转腿 | `LW_Wheel` | `wheel_to_leg/2026-10-23/wheel_to_leg_transform_60hz.csv` |

- `--physics` 默认为 `ovphysx`，也可选择 `newton_mjwarp`。默认设备为 `cuda:0`。每次进程只启动一个后端。
- `--frame_range START END` 在重采样前选择原始帧，编号从 1 开始，含两端。省略时使用全部帧。输出至少需要 3 帧。裁剪后的参考长度未必符合 8.2 和 8.3 的 170 帧评估约定。
- 输入必须是无表头、无空行的 17 列有限数值。依次为基座 XYZ、四元数 XYZW、10 个关节角度。关节依次为髋、大腿、小腿、足、轮，每组先右后左。长度单位为 m，角度单位为 rad。
- 采样区间为 `[0, (N-1)/input_fps)`，输出固定为 50 Hz。204 帧 60 Hz 输入产生 170 帧，末帧时间为 3.38 s。位置线性插值，姿态沿最短弧插值。为兼容旧数据，使用 float32 时间网格。当原始四元数点积绝对值与 1 的差小于 4 个 float32 机器精度或超出单位区间时，沿用左侧姿态。位置速度采用中心差分和端点单侧差分，世界系角速度用相隔两帧的相对旋转计算，端点复制相邻值。
- 显式指定 `--output_name`，上两级目录应存在。工具拒绝已有输出目录、符号链接路径、父目录跳转和项目数据集内的输出。先写入 NPZ，再写清单，随后由训练端的 `LWMotion` 逐字段回读。中断或失败时保留现场。仅使用退出码为 0 且回读完成的转换入口产物。

## 回放和查看

以下示例在另一个物理后端回放同一份制品。默认从第 0 帧开始，无窗口完整播放一遍。

```bash
python -B "$TOOLS/replay_npz_LW.py" \
  --motion_file logs/lw-leg-reference/leg_to_wheel_transform_50hz.npz \
  --robot LW_Leg --physics newton_mjwarp
```

使用 `--frames 50 --loops 2` 可将前 50 帧重复两次。添加 `--viz newton_gl` 打开跟随环境 0 机器人的窗口。再指定 `--capture_dir logs/lw-leg-preview` 时，改为无窗口截取首尾和中间关键帧，输出目录必须全新，且只能回放一遍。两种物理后端均可使用此查看器。回放直接写入根连杆位姿、根质心速度、关节位置和速度，然后调用 `sim.forward()` 刷新正运动学。全程检查物理步数保持不变。

## 文件约定和跨后端比较

NPZ 保留旧的 USD 遍历顺序，运行时采用 `LW_JOINT_NAMES` 和 `LW_BODY_NAMES`。磁盘关节顺序为左髋、右髋、左大腿、右大腿、左小腿、右小腿、左足、左轮、右足、右轮。刚体顺序在此之前加上 `base_link`。四元数在磁盘上为 WXYZ，在运行时为 XYZW。

| 键 | 形状 | 含义 |
|---|---|---|
| `fps` | (1,) | int64，值为 50 |
| `joint_pos`、`joint_vel` | (N, 10) | 全部关节位置和速度 |
| `body_pos_w`、`body_quat_w` | (N, 11, 3)、(N, 11, 4) | 全部连杆原点位姿，位置扣除环境原点 |
| `body_lin_vel_w`、`body_ang_vel_w` | (N, 11, 3) | 刚体质心的世界系线速度和角速度 |

除帧率外的数组均为 float32。清单记录源文件与制品 SHA-256、帧范围、顺序、资产哈希和生成后端。训练读取器还支持 10 月 8 日和 10 月 23 日两种历史清单。保留原始 CSV 和清单，避免只按文件名猜测采样率或顺序。

比较后端时，先固定 CSV 和机器人模型，再双向回放新制品。对齐 10 个关节及全部 11 个刚体，四元数比较使用符号无关的旋转角。新旧资产的基座质心发生变化时，即使根质心速度相同，也可能产生系统性的子连杆速度差异。请同时检查清单中的 USD 哈希。转换不会自动更换训练任务引用的文件。

## 验证

```bash
CUDA_VISIBLE_DEVICES="" python -B -m unittest -v \
  scripts.tests.test_lw_motion_tools scripts.tests.test_lw_beyondmimic_data
```

单独的 `scripts.tests.test_lw_motion_tools_runtime` 是迁移验收入口。它要求空闲 GPU、位于 `logs/isaac_migration/phase8-4-*/` 下的新输出目录，并保留每帧的原始回读。转换与历史回放对照旧 NPZ，指定 `--generated` 的同后端或交叉回放对照输入制品。两类对照均记录在 `result.json` 中。历史线速度超过阈值时验收入口返回非零，须结合资产版本单独分析。回放一致性只覆盖运动学，不代表动态跟踪、策略收敛或硬件验证通过。
