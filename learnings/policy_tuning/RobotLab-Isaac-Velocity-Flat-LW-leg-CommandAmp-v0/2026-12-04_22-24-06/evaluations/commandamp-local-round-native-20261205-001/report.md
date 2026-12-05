# 评估批次 commandamp-local-round-native-20261205-001

任务：`RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0`；训练：`2026-12-04_22-24-06`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| natural-42-local-a01 | completed | natural-42-local，2000 / 64 / 42 | complete | [结果](<raw/natural-42-local-a01/result.json>) / [日志](<raw/natural-42-local-a01/console.log>) |
| archive-turn-a01 | completed | archive-turn，250 / 16 / 42 | complete | [结果](<raw/archive-turn-a01/result.json>) / [日志](<raw/archive-turn-a01/console.log>) |

## 策略与场景

- checkpoint SHA-256：`467b97f0c975d619d152b3250789ab62330776d93e6b31459cbcccfc701733c6`；runner：`OnPolicyRunnerAmp`。
- [场景来源 scenario-3d9e3063ae9a32344221937c8e58aa1df6da60e3a7c081a5ac34059fcce57090.json](<../../provenance/scenario-3d9e3063ae9a32344221937c8e58aa1df6da60e3a7c081a5ac34059fcce57090.json>)
- [场景来源 scenario-7faf70e2cefd47bc0ed66112c1a2f3f44a6fd06cb63407c32a65eeea601c6f86.json](<../../provenance/scenario-7faf70e2cefd47bc0ed66112c1a2f3f44a6fd06cb63407c32a65eeea601c6f86.json>)
- [训练上下文 context-f9e3faf48c01b35769836fc2205f83632cce2ff100e842e0ffd0cce9efda5d6d.json](<../../provenance/context-f9e3faf48c01b35769836fc2205f83632cce2ff100e842e0ffd0cce9efda5d6d.json>)
- [训练有效配置 config-15cdd089055b61de556d727bba9b95e72be8900e2a0828181f08a056c5ca7107.json](<../../provenance/config-15cdd089055b61de556d727bba9b95e72be8900e2a0828181f08a056c5ca7107.json>)

- `natural-42-local-a01` 指标：`{"max_joint_velocity_utilization": 1.4644540786743163, "max_tilt": 0.38319820165634155, "termination_rate": 0.0, "tracking_xy_rmse": 0.290312146442708, "tracking_yaw_rmse": 0.22749407769506266}`
- `natural-42-local-a01` 命令调度：`[]`；训练配置覆盖：`{}`。
- `archive-turn-a01` 指标：`{"max_joint_velocity_utilization": 1.1637593269348145, "max_tilt": 0.22866308689117432, "termination_rate": 0.0, "tracking_xy_rmse": 0.24002684497508273, "tracking_yaw_rmse": 0.2717947421375885}`
- `archive-turn-a01` 命令调度：`[{"start_step": 0, "end_step": 49, "command": [0, 0, 0]}, {"start_step": 50, "end_step": 249, "command": [0, 0, 0.35]}]`；训练配置覆盖：`{}`。

## 观察与限制

- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据


## 建议与待授权事项

- 按批次报告检查失败项和动作表现；复测使用新的 batch_id 与 attempt_id。
