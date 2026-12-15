# 评估批次 wheel-to-leg-49999-20261215-001

任务：`RobotLab-Isaac-BeyondMimic-Flat-LW-wheel-v0`；训练：`2026-12-15_10-20-22`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| fixed-start-nominal-a01 | completed | fixed-start-nominal，2000 / 1 / 42 | complete | [结果](<raw/fixed-start-nominal-a01/result.json>) / [日志](<raw/fixed-start-nominal-a01/console.log>) |
| fixed-start-randomized-a01 | completed | fixed-start-randomized，2000 / 1 / 42 | complete | [结果](<raw/fixed-start-randomized-a01/result.json>) / [日志](<raw/fixed-start-randomized-a01/console.log>) |

## 策略与场景

- checkpoint SHA-256：`79872bcbb987d14968919264761f08bc825d947997e6f067ba4324e821d2c163`；runner：`OnPolicyRunner`。
- [场景来源 scenario-0d2ae3f57031529fbae6cb20049de1532e4d274328235ec54b83eb6df50b7ad6.json](<../../provenance/scenario-0d2ae3f57031529fbae6cb20049de1532e4d274328235ec54b83eb6df50b7ad6.json>)
- [场景来源 scenario-d4f70cd1a0090fdf2b28551ae053663cb24212fd560134554097508c22c2908a.json](<../../provenance/scenario-d4f70cd1a0090fdf2b28551ae053663cb24212fd560134554097508c22c2908a.json>)
- [训练上下文 context-e7f4398ab1f722bf3e1b56f7b57ab2f9aa2a30c694d7e5330cea1a6868c0fc00.json](<../../provenance/context-e7f4398ab1f722bf3e1b56f7b57ab2f9aa2a30c694d7e5330cea1a6868c0fc00.json>)
- [训练有效配置 config-fe851280af2852213d8bf0a5e58f3fed07136c065414389430acf7e118d499f5.json](<../../provenance/config-fe851280af2852213d8bf0a5e58f3fed07136c065414389430acf7e118d499f5.json>)

- `fixed-start-nominal-a01` 指标：`{"max_joint_velocity_utilization": "unavailable", "max_tilt": "unavailable", "termination_rate": "unavailable", "tracking_xy_rmse": "unavailable", "tracking_yaw_rmse": "unavailable"}`
- `fixed-start-nominal-a01` 命令调度：`[]`；训练配置覆盖：`{"evaluation.motion_ground_contacts": true, "evaluation.motion_mode": "nominal_start", "evaluation.motion_physics_window": [0, 169], "evaluation.motion_sha256": "8ffd6f093bdeacf2f8aec5fa0ccf0c660a51d0fdc6e073ecc7bc0ffe6fa5da03"}`。
- `fixed-start-randomized-a01` 指标：`{"max_joint_velocity_utilization": "unavailable", "max_tilt": "unavailable", "termination_rate": "unavailable", "tracking_xy_rmse": "unavailable", "tracking_yaw_rmse": "unavailable"}`
- `fixed-start-randomized-a01` 命令调度：`[]`；训练配置覆盖：`{"evaluation.motion_ground_contacts": true, "evaluation.motion_mode": "randomized_start", "evaluation.motion_physics_window": [0, 169], "evaluation.motion_sha256": "8ffd6f093bdeacf2f8aec5fa0ccf0c660a51d0fdc6e073ecc7bc0ffe6fa5da03"}`。

## 观察与限制

- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据


## 建议与待授权事项

- 按批次报告检查失败项和动作表现；复测使用新的 batch_id 与 attempt_id。
