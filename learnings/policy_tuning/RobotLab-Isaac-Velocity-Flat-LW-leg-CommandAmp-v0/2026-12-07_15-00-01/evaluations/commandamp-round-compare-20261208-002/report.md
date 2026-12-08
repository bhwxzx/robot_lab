# 评估批次 commandamp-round-compare-20261208-002

任务：`RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0`；训练：`2026-12-07_15-00-01`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| native-natural-42-a02 | completed | natural-42-local，2000 / 64 / 42 | complete | [结果](<raw/native-natural-42-a02/result.json>) / [日志](<raw/native-natural-42-a02/console.log>) |
| native-turn-42-a02 | completed | archive-turn，250 / 16 / 42 | complete | [结果](<raw/native-turn-42-a02/result.json>) / [日志](<raw/native-turn-42-a02/console.log>) |

## 策略与场景

- checkpoint SHA-256：`84f0e4068900ce4c6e05945f4436b41b1e3c125dbb44880c2371eb7c09ee25a9`；runner：`OnPolicyRunnerAmp`。
- [场景来源 scenario-7e7870ab89872540137c0f90b5c72604b17c1be09448ff424c487b803a102927.json](<../../provenance/scenario-7e7870ab89872540137c0f90b5c72604b17c1be09448ff424c487b803a102927.json>)
- [场景来源 scenario-abd34f1d5a4d97fc1874951fadac7d8ead5ba9720461e35e65b699ffa942d5a2.json](<../../provenance/scenario-abd34f1d5a4d97fc1874951fadac7d8ead5ba9720461e35e65b699ffa942d5a2.json>)
- [训练上下文 context-390b6adecb1008fd28af4a5ec26e86c8a2108cb9db1f4975535be1aeb6da7b5e.json](<../../provenance/context-390b6adecb1008fd28af4a5ec26e86c8a2108cb9db1f4975535be1aeb6da7b5e.json>)
- [训练有效配置 config-15edb95b1d8cf5169bd5c1518aea2d0ca089b22bb9c366b1c7191355dfee9397.json](<../../provenance/config-15edb95b1d8cf5169bd5c1518aea2d0ca089b22bb9c366b1c7191355dfee9397.json>)

- `native-natural-42-a02` 指标：`{"max_joint_velocity_utilization": 2.139064407348633, "max_tilt": 0.40801480412483215, "termination_rate": 0.0, "tracking_xy_rmse": 0.2531620342529566, "tracking_yaw_rmse": 0.19746564632634586}`
- `native-natural-42-a02` 命令调度：`[]`；训练配置覆盖：`{}`。
- `native-turn-42-a02` 指标：`{"max_joint_velocity_utilization": 1.0448402404785155, "max_tilt": 0.18215465545654297, "termination_rate": 0.0, "tracking_xy_rmse": 0.13140416006309832, "tracking_yaw_rmse": 0.20791002956349453}`
- `native-turn-42-a02` 命令调度：`[{"command": [0, 0, 0], "end_step": 49, "start_step": 0}, {"command": [0, 0, 0.35], "end_step": 249, "start_step": 50}]`；训练配置覆盖：`{}`。

## 观察与限制

- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据


## 建议与待授权事项

- 按批次报告检查失败项和动作表现；复测使用新的 batch_id 与 attempt_id。
