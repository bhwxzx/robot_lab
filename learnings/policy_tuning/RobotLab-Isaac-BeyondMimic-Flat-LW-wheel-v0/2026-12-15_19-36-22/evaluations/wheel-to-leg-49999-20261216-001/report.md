# 评估批次 wheel-to-leg-49999-20261216-001

任务：`RobotLab-Isaac-BeyondMimic-Flat-LW-wheel-v0`；训练：`2026-12-15_19-36-22`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| fixed-start-nominal-20261216-a01 | completed | fixed-start-nominal，2000 / 1 / 42 | complete | [结果](<raw/fixed-start-nominal-20261216-a01/result.json>) / [日志](<raw/fixed-start-nominal-20261216-a01/console.log>) |
| fixed-start-randomized-20261216-a01 | completed | fixed-start-randomized，2000 / 1 / 42 | complete | [结果](<raw/fixed-start-randomized-20261216-a01/result.json>) / [日志](<raw/fixed-start-randomized-20261216-a01/console.log>) |

## 策略与场景

- checkpoint SHA-256：`df80477c58d44dfbc5ff2af9fb7d4148ddec9e217083ad50bf9d064b41e8b31b`；runner：`OnPolicyRunner`。
- [场景来源 scenario-1df9baa77e57058115561812a7d55b3e453ad555d86569ca75ec8c8a5b33b34d.json](<../../provenance/scenario-1df9baa77e57058115561812a7d55b3e453ad555d86569ca75ec8c8a5b33b34d.json>)
- [场景来源 scenario-ffc6b5076c2ba3bcae36e5dfb54d5935177e02114937a4e2e54c5965d703897f.json](<../../provenance/scenario-ffc6b5076c2ba3bcae36e5dfb54d5935177e02114937a4e2e54c5965d703897f.json>)
- [训练上下文 context-a7b0076ae52ebf121758da000eb148cdabe6d027c8c393e46888f1fbe11c95e0.json](<../../provenance/context-a7b0076ae52ebf121758da000eb148cdabe6d027c8c393e46888f1fbe11c95e0.json>)
- [训练有效配置 config-652b5fce7e360201089c930ff1df48c990f788171610d6b6732d01c67e8cc13b.json](<../../provenance/config-652b5fce7e360201089c930ff1df48c990f788171610d6b6732d01c67e8cc13b.json>)

- `fixed-start-nominal-20261216-a01` 指标：`{"max_joint_velocity_utilization": "unavailable", "max_tilt": "unavailable", "termination_rate": "unavailable", "tracking_xy_rmse": "unavailable", "tracking_yaw_rmse": "unavailable"}`
- `fixed-start-nominal-20261216-a01` 命令调度：`[]`；训练配置覆盖：`{"evaluation.motion_ground_contacts": true, "evaluation.motion_mode": "nominal_start", "evaluation.motion_physics_window": [0, 169], "evaluation.motion_sha256": "8ffd6f093bdeacf2f8aec5fa0ccf0c660a51d0fdc6e073ecc7bc0ffe6fa5da03"}`。
- `fixed-start-randomized-20261216-a01` 指标：`{"max_joint_velocity_utilization": "unavailable", "max_tilt": "unavailable", "termination_rate": "unavailable", "tracking_xy_rmse": "unavailable", "tracking_yaw_rmse": "unavailable"}`
- `fixed-start-randomized-20261216-a01` 命令调度：`[]`；训练配置覆盖：`{"evaluation.motion_ground_contacts": true, "evaluation.motion_mode": "randomized_start", "evaluation.motion_physics_window": [0, 169], "evaluation.motion_sha256": "8ffd6f093bdeacf2f8aec5fa0ccf0c660a51d0fdc6e073ecc7bc0ffe6fa5da03"}`。

## 观察与限制

- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据


## 建议与待授权事项

- 按批次报告检查失败项和动作表现；复测使用新的 batch_id 与 attempt_id。
