# 评估批次 commandamp-local-native-20261209-001

任务：`RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0`；训练：`2026-12-09_14-30-55`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| natural-42-local-a01 | completed | natural-42-local，2000 / 64 / 42 | complete | [结果](<raw/natural-42-local-a01/result.json>) / [日志](<raw/natural-42-local-a01/console.log>) |
| archive-turn-a01 | completed | archive-turn，250 / 16 / 42 | complete | [结果](<raw/archive-turn-a01/result.json>) / [日志](<raw/archive-turn-a01/console.log>) |

## 策略与场景

- checkpoint SHA-256：`1575ac421d2cf167d65cdc86d1ed480153eb19b3d0e4d16ead213f268c9a1548`；runner：`OnPolicyRunnerAmp`。
- [场景来源 scenario-4a9001ca129335b1d7b833a6d1369aab65667af9cdf8af2df8724d34690d7e0e.json](<../../provenance/scenario-4a9001ca129335b1d7b833a6d1369aab65667af9cdf8af2df8724d34690d7e0e.json>)
- [场景来源 scenario-fc6f647b1359ce43073e5045311341013a0b008244306618af7b43db180394a1.json](<../../provenance/scenario-fc6f647b1359ce43073e5045311341013a0b008244306618af7b43db180394a1.json>)
- [训练上下文 context-4fa19b493860ad580937a3ed3d3d4261a9c2988c239f56c21ea9552e5deb1e5f.json](<../../provenance/context-4fa19b493860ad580937a3ed3d3d4261a9c2988c239f56c21ea9552e5deb1e5f.json>)
- [训练有效配置 config-9a584870fba41ebb47287a8b72645eef580bf34b3140d29080dd8ce30e4ce4f9.json](<../../provenance/config-9a584870fba41ebb47287a8b72645eef580bf34b3140d29080dd8ce30e4ce4f9.json>)

- `natural-42-local-a01` 指标：`{"max_joint_velocity_utilization": 2.4624492645263674, "max_tilt": 0.6644614934921265, "termination_rate": 0.0, "tracking_xy_rmse": 0.2261040017178743, "tracking_yaw_rmse": 0.18345460643757827}`
- `natural-42-local-a01` 命令调度：`[]`；训练配置覆盖：`{}`。
- `archive-turn-a01` 指标：`{"max_joint_velocity_utilization": 1.1063050270080566, "max_tilt": 0.18240498006343842, "termination_rate": 0.0, "tracking_xy_rmse": 0.11288386706853243, "tracking_yaw_rmse": 0.1642199024432384}`
- `archive-turn-a01` 命令调度：`[{"command": [0, 0, 0], "end_step": 49, "start_step": 0}, {"command": [0, 0, 0.35], "end_step": 249, "start_step": 50}]`；训练配置覆盖：`{}`。

## 观察与限制

- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据


## 建议与待授权事项

- 按批次报告检查失败项和动作表现；复测使用新的 batch_id 与 attempt_id。
