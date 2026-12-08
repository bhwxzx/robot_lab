# 评估批次 commandamp-local-native-20261208-001

任务：`RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0`；训练：`2026-12-07_21-37-28`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| natural-42-local-a01 | completed | natural-42-local，2000 / 64 / 42 | complete | [结果](<raw/natural-42-local-a01/result.json>) / [日志](<raw/natural-42-local-a01/console.log>) |
| archive-turn-a01 | completed | archive-turn，250 / 16 / 42 | complete | [结果](<raw/archive-turn-a01/result.json>) / [日志](<raw/archive-turn-a01/console.log>) |

## 策略与场景

- checkpoint SHA-256：`71e31f448628309ecc733ae5746ccb2ab8fcff07ce7154f860ecda36e6e6a1ef`；runner：`OnPolicyRunnerAmp`。
- [场景来源 scenario-679c6ec9809f43121a12800a22a4268dc4b84265bcc5ef1e291e705b3e3852eb.json](<../../provenance/scenario-679c6ec9809f43121a12800a22a4268dc4b84265bcc5ef1e291e705b3e3852eb.json>)
- [场景来源 scenario-a5ae99757e5a432afad35a797a5a97ba2778558a88d6d8336b377d9da3f9e5bc.json](<../../provenance/scenario-a5ae99757e5a432afad35a797a5a97ba2778558a88d6d8336b377d9da3f9e5bc.json>)
- [训练上下文 context-e8c4c0937372a709a1cd1e19e45b9c01d5069b7007658a1efd53f4ca81d9f9ae.json](<../../provenance/context-e8c4c0937372a709a1cd1e19e45b9c01d5069b7007658a1efd53f4ca81d9f9ae.json>)
- [训练有效配置 config-87290c4e76097e7c91f5d656621ede5c1d856e05d6453cd0f2dc624aa1977f53.json](<../../provenance/config-87290c4e76097e7c91f5d656621ede5c1d856e05d6453cd0f2dc624aa1977f53.json>)

- `natural-42-local-a01` 指标：`{"max_joint_velocity_utilization": 3.436212158203125, "max_tilt": 0.6606429815292358, "termination_rate": 0.0, "tracking_xy_rmse": 0.22082702035713847, "tracking_yaw_rmse": 0.1915115612944775}`
- `natural-42-local-a01` 命令调度：`[]`；训练配置覆盖：`{}`。
- `archive-turn-a01` 指标：`{"max_joint_velocity_utilization": 1.428887176513672, "max_tilt": 0.2042689174413681, "termination_rate": 0.0, "tracking_xy_rmse": 0.11823111516539676, "tracking_yaw_rmse": 0.21176349800606606}`
- `archive-turn-a01` 命令调度：`[{"command": [0, 0, 0], "end_step": 49, "start_step": 0}, {"command": [0, 0, 0.35], "end_step": 249, "start_step": 50}]`；训练配置覆盖：`{}`。

## 观察与限制

- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据


## 建议与待授权事项

- 按批次报告检查失败项和动作表现；复测使用新的 batch_id 与 attempt_id。
