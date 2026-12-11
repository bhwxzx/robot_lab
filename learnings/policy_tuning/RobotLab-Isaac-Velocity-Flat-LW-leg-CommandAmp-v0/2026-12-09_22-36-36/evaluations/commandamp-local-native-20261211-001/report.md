# 评估批次 commandamp-local-native-20261211-001

任务：`RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0`；训练：`2026-12-09_22-36-36`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| natural-42-local-a01 | completed | natural-42-local，2000 / 64 / 42 | complete | [结果](<raw/natural-42-local-a01/result.json>) / [日志](<raw/natural-42-local-a01/console.log>) |
| archive-turn-a01 | completed | archive-turn，250 / 16 / 42 | complete | [结果](<raw/archive-turn-a01/result.json>) / [日志](<raw/archive-turn-a01/console.log>) |

## 策略与场景

- checkpoint SHA-256：`2c1a6190e5eaa45e1ea1f46aacb861bb25004f184eeb2a3572c9d42003b73327`；runner：`OnPolicyRunnerAmp`。
- [场景来源 scenario-5cf3c6529a0f714c0d551b8f94138496173c781f919a807946af4de7b5562942.json](<../../provenance/scenario-5cf3c6529a0f714c0d551b8f94138496173c781f919a807946af4de7b5562942.json>)
- [场景来源 scenario-6cbcab8a213c265688e77d21120d2126315ef0dca13aab5b3035981a0f703822.json](<../../provenance/scenario-6cbcab8a213c265688e77d21120d2126315ef0dca13aab5b3035981a0f703822.json>)
- [训练上下文 context-0a47269d0778951e4a5ee9d6d8c6725358188c1ca4b86b2cc11077b1a801b04f.json](<../../provenance/context-0a47269d0778951e4a5ee9d6d8c6725358188c1ca4b86b2cc11077b1a801b04f.json>)
- [训练有效配置 config-a18bf89a16780a47037a8d13fb1d9a59750b2f0a2d795f734aa156a207882ebf.json](<../../provenance/config-a18bf89a16780a47037a8d13fb1d9a59750b2f0a2d795f734aa156a207882ebf.json>)

- `natural-42-local-a01` 指标：`{"max_joint_velocity_utilization": 1.8069318771362304, "max_tilt": 0.6242468357086182, "termination_rate": 0.0, "tracking_xy_rmse": 0.2570357193601744, "tracking_yaw_rmse": 0.2187639397113563}`
- `natural-42-local-a01` 命令调度：`[]`；训练配置覆盖：`{}`。
- `archive-turn-a01` 指标：`{"max_joint_velocity_utilization": 1.0000000953674317, "max_tilt": 0.16857345402240753, "termination_rate": 0.0, "tracking_xy_rmse": 0.12273498884245748, "tracking_yaw_rmse": 0.1823925647964346}`
- `archive-turn-a01` 命令调度：`[{"command": [0, 0, 0], "end_step": 49, "start_step": 0}, {"command": [0, 0, 0.35], "end_step": 249, "start_step": 50}]`；训练配置覆盖：`{}`。

## 观察与限制

- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据


## 建议与待授权事项

- 按批次报告检查失败项和动作表现；复测使用新的 batch_id 与 attempt_id。
