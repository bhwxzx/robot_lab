# 评估批次 commandamp-nopush-straight-bias-20261130-001

任务：`RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0`；训练：`2026-11-28_00-51-17`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| forward-15-a01 | completed | forward-15，3000 / 64 / 42 | complete | [结果](<raw/forward-15-a01/result.json>) / [日志](<raw/forward-15-a01/console.log>) |
| forward-25-a01 | completed | forward-25，3000 / 64 / 42 | complete | [结果](<raw/forward-25-a01/result.json>) / [日志](<raw/forward-25-a01/console.log>) |
| forward-35-a01 | completed | forward-35，3000 / 64 / 42 | complete | [结果](<raw/forward-35-a01/result.json>) / [日志](<raw/forward-35-a01/console.log>) |
| forward-45-a01 | completed | forward-45，3000 / 64 / 42 | complete | [结果](<raw/forward-45-a01/result.json>) / [日志](<raw/forward-45-a01/console.log>) |

## 策略与场景

- checkpoint SHA-256：`1b85e21ff519e3580af43016ed595955bc4afb9b03bf237a2ba8c6b625682737`；runner：`OnPolicyRunnerAmp`。
- [场景来源 scenario-015a5f6d525aae5782e145274b8729a4732629d9f04082d6f5fc620da6e28961.json](<../../provenance/scenario-015a5f6d525aae5782e145274b8729a4732629d9f04082d6f5fc620da6e28961.json>)
- [场景来源 scenario-50dc462378fc6501d335be25fa078eb9d5a46ca58cb027eccfc6ce57545fa1b0.json](<../../provenance/scenario-50dc462378fc6501d335be25fa078eb9d5a46ca58cb027eccfc6ce57545fa1b0.json>)
- [场景来源 scenario-5775c88147da139f7f473841bf9557a9cb9a1633a172c84f63fd838c41b54302.json](<../../provenance/scenario-5775c88147da139f7f473841bf9557a9cb9a1633a172c84f63fd838c41b54302.json>)
- [场景来源 scenario-733491864c8c648c66a610a2e96719c219e650dcb59cc30878d4cd512e981d48.json](<../../provenance/scenario-733491864c8c648c66a610a2e96719c219e650dcb59cc30878d4cd512e981d48.json>)
- [训练上下文 context-29a20b11252b6ccb430fe5e084e35e5b9a68267288a599a06641187578c45807.json](<../../provenance/context-29a20b11252b6ccb430fe5e084e35e5b9a68267288a599a06641187578c45807.json>)
- [训练有效配置 config-2b5d32152c9fb6782543e4a77bd75562ddd5f16b33c5b966a530f905b0df874c.json](<../../provenance/config-2b5d32152c9fb6782543e4a77bd75562ddd5f16b33c5b966a530f905b0df874c.json>)

- `forward-15-a01` 指标：`{"max_joint_velocity_utilization": 1.267320442199707, "max_tilt": 0.30866774916648865, "termination_rate": 0.0, "tracking_xy_rmse": 0.245152526695348, "tracking_yaw_rmse": 0.10243179372841406}`
- `forward-15-a01` 命令调度：`[{"start_step": 0, "end_step": 2999, "command": [0.15, 0.0, 0.0]}]`；训练配置覆盖：`{"commands.base_velocity.ranges.ang_vel_z": [0.0, 0.0], "commands.base_velocity.ranges.lin_vel_x": [0.15, 0.15], "commands.base_velocity.ranges.lin_vel_y": [0.0, 0.0], "events.randomize_push_robot": null}`。
- `forward-25-a01` 指标：`{"max_joint_velocity_utilization": 1.656801986694336, "max_tilt": 0.30893373489379883, "termination_rate": 0.0, "tracking_xy_rmse": 0.24369885114179946, "tracking_yaw_rmse": 0.10430161365536321}`
- `forward-25-a01` 命令调度：`[{"start_step": 0, "end_step": 2999, "command": [0.25, 0.0, 0.0]}]`；训练配置覆盖：`{"commands.base_velocity.ranges.ang_vel_z": [0.0, 0.0], "commands.base_velocity.ranges.lin_vel_x": [0.25, 0.25], "commands.base_velocity.ranges.lin_vel_y": [0.0, 0.0], "events.randomize_push_robot": null}`。
- `forward-35-a01` 指标：`{"max_joint_velocity_utilization": 2.7559249877929686, "max_tilt": 0.3620482087135315, "termination_rate": 0.0, "tracking_xy_rmse": 0.24344208311197948, "tracking_yaw_rmse": 0.10520002809632457}`
- `forward-35-a01` 命令调度：`[{"start_step": 0, "end_step": 2999, "command": [0.35, 0.0, 0.0]}]`；训练配置覆盖：`{"commands.base_velocity.ranges.ang_vel_z": [0.0, 0.0], "commands.base_velocity.ranges.lin_vel_x": [0.35, 0.35], "commands.base_velocity.ranges.lin_vel_y": [0.0, 0.0], "events.randomize_push_robot": null}`。
- `forward-45-a01` 指标：`{"max_joint_velocity_utilization": 1.601447868347168, "max_tilt": 0.3379127085208893, "termination_rate": 0.0, "tracking_xy_rmse": 0.24576789809851, "tracking_yaw_rmse": 0.11082520994468607}`
- `forward-45-a01` 命令调度：`[{"start_step": 0, "end_step": 2999, "command": [0.45, 0.0, 0.0]}]`；训练配置覆盖：`{"commands.base_velocity.ranges.ang_vel_z": [0.0, 0.0], "commands.base_velocity.ranges.lin_vel_x": [0.45, 0.45], "commands.base_velocity.ranges.lin_vel_y": [0.0, 0.0], "events.randomize_push_robot": null}`。

## 观察与限制

- 使用 11 月 28 日 00:51 的原生 CommandAMP model_50000，逐项核对训练时动作、随机化、观测、奖励与物理配置。
- 固定前进指令为 0.15、0.25、0.35、0.45 m/s，横向与偏航指令全程为零。关闭外力推扰，保留原训练微起伏地形、质量与质心随机化、执行器和重置随机化、Actor 观测噪声。原训练 seed 为 42，每档 64 个环境、每个环境 3 次重置。纳入 768/768 个第 4–16 秒连续窗口，记录 0 次非法接触终止、0 次地形越界。
- 每档先对同一环境的重置取均值，再对环境等权平均。正值代表向左。横向偏移相对第 4 秒时的航向。

| 前进指令 (m/s) | 实际前进 (m/s) | 平均横向 (cm/s) | 平均竖直轴角速度 (rad/s) | 12 秒平均航向变化 (°) | 12 秒横偏绝对值 中位 / P90 (cm) | 12 秒航向变化绝对值 中位 / P90 (°) |
| --- | --- | --- | --- | --- | --- | --- |
| 0.15 | 0.150 | +0.142 | -0.0004 | +1.39 | 18.4 / 48.5 | 5.3 / 19.0 |
| 0.25 | 0.235 | +0.146 | -0.0022 | -0.02 | 22.1 / 63.0 | 5.0 / 16.5 |
| 0.35 | 0.317 | -0.002 | -0.0008 | +0.77 | 26.5 / 72.9 | 4.3 / 15.2 |
| 0.45 | 0.398 | -0.009 | -0.0005 | +1.06 | 31.5 / 87.4 | 4.7 / 14.1 |
- 下表的区间按环境聚类自举，针对四档速度的两类速度均值做 95% 家族置信校正。速度分布一栏取各回合有符号 12 秒平均速度的绝对值。

| 指令 (m/s) | 有符号横向均值区间 (cm/s) | 有符号转向均值区间 (rad/s) | 横向绝对值 中位 / P90 (cm/s) | 转向绝对值 中位 / P90 (rad/s) |
| --- | --- | --- | --- | --- |
| 0.15 | [-0.39, +0.67] | [-0.0048, +0.0042] | 1.28 / 2.86 | 0.0096 / 0.0258 |
| 0.25 | [-0.47, +0.73] | [-0.0058, +0.0016] | 1.16 / 3.23 | 0.0083 / 0.0232 |
| 0.35 | [-0.73, +0.69] | [-0.0036, +0.0021] | 1.32 / 3.90 | 0.0079 / 0.0217 |
| 0.45 | [-0.82, +0.78] | [-0.0041, +0.0033] | 1.38 / 4.38 | 0.0081 / 0.0214 |
- 四档横向和转向速度的聚类置信区间均跨过零，当前随机化样本未显示一致的单侧速度偏置。
- 按回合统计，12 秒末横向偏移达到 10 cm 的有 574/768 个，其中向左 306、向右 268。净航向变化达到 5° 的有 380/768 个，其中左转 221、右转 159。以上为描述性阈值。
- 未给绝对航向目标。世界竖直轴角速度用于与训练奖励对齐，路径走偏另用实际航向和固定起始方向的位移测量。按当前机身航向求得的横向速度与相对初始航向的横向位移属于不同量。
- 查看[速度均值和横偏分布图](derived/straight-bias.png)、[逐回合数据](derived/episode-metrics.csv)、[逐环境均值](derived/environment-means.csv)及[完整统计](derived/summary.json)。
- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据

- [measurement-method.json](<measurement-method.json>)
- [domain-samples.npz](<raw/forward-15-a01/domain-samples.npz>)
- [population-trajectory.npz](<raw/forward-15-a01/population-trajectory.npz>)
- [domain-samples.npz](<raw/forward-25-a01/domain-samples.npz>)
- [population-trajectory.npz](<raw/forward-25-a01/population-trajectory.npz>)
- [domain-samples.npz](<raw/forward-35-a01/domain-samples.npz>)
- [population-trajectory.npz](<raw/forward-35-a01/population-trajectory.npz>)
- [domain-samples.npz](<raw/forward-45-a01/domain-samples.npz>)
- [population-trajectory.npz](<raw/forward-45-a01/population-trajectory.npz>)
- [episode-metrics.csv](<derived/episode-metrics.csv>)
- [environment-means.csv](<derived/environment-means.csv>)
- [straight-bias.png](<derived/straight-bias.png>)
- [summary.json](<derived/summary.json>)
- [analysis-method.json](<derived/analysis-method.json>)
- [analysis-receipt.json](<derived/analysis-receipt.json>)

## 建议与待授权事项

