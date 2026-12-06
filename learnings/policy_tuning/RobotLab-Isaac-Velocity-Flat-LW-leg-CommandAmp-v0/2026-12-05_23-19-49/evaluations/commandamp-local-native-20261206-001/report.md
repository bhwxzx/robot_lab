# 评估批次 commandamp-local-native-20261206-001

任务：`RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0`；训练：`2026-12-05_23-19-49`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| natural-42-local-a01 | completed | natural-42-local，2000 / 64 / 42 | complete | [结果](<raw/natural-42-local-a01/result.json>) / [日志](<raw/natural-42-local-a01/console.log>) |
| archive-turn-a01 | completed | archive-turn，250 / 16 / 42 | complete | [结果](<raw/archive-turn-a01/result.json>) / [日志](<raw/archive-turn-a01/console.log>) |

## 策略与场景

- checkpoint SHA-256：`b87a933f5740bc13457562113b35150ef498a35cae36e02b5aac9a34c711d16a`；runner：`OnPolicyRunnerAmp`。
- [场景来源 scenario-95201351022048a3714f89ec60985f888dca7d717e7f943db22aa17290801fdc.json](<../../provenance/scenario-95201351022048a3714f89ec60985f888dca7d717e7f943db22aa17290801fdc.json>)
- [场景来源 scenario-ced4dc4f2f397434aca1b6f9678a46276f28f6e8a44b9d9e7d655bbb833a0569.json](<../../provenance/scenario-ced4dc4f2f397434aca1b6f9678a46276f28f6e8a44b9d9e7d655bbb833a0569.json>)
- [训练上下文 context-b50a304957fdab8f4bea595fcd3fca9e08f5c120a4b7204b95ef8c9bb6d0c5ed.json](<../../provenance/context-b50a304957fdab8f4bea595fcd3fca9e08f5c120a4b7204b95ef8c9bb6d0c5ed.json>)
- [训练有效配置 config-b1ea66c01cb36475636df70d719595999c0f0c3e5962ee4a3dfbfdbd27cca176.json](<../../provenance/config-b1ea66c01cb36475636df70d719595999c0f0c3e5962ee4a3dfbfdbd27cca176.json>)

- `natural-42-local-a01` 指标：`{"max_joint_velocity_utilization": 3.7665225982666017, "max_tilt": 0.847149670124054, "termination_rate": 7.8125e-06, "tracking_xy_rmse": 0.2887255498271893, "tracking_yaw_rmse": 0.2328853535091549}`
- `natural-42-local-a01` 命令调度：`[]`；训练配置覆盖：`{}`。
- `archive-turn-a01` 指标：`{"max_joint_velocity_utilization": 1.0699719429016112, "max_tilt": 0.1614890694618225, "termination_rate": 0.0, "tracking_xy_rmse": 0.24459244035804523, "tracking_yaw_rmse": 0.2366832978122687}`
- `archive-turn-a01` 命令调度：`[{"command": [0, 0, 0], "end_step": 49, "start_step": 0}, {"command": [0, 0, 0.35], "end_step": 249, "start_step": 50}]`；训练配置覆盖：`{}`。

## 观察与限制

- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据


## 建议与待授权事项

- 按批次报告检查失败项和动作表现；复测使用新的 batch_id 与 attempt_id。
