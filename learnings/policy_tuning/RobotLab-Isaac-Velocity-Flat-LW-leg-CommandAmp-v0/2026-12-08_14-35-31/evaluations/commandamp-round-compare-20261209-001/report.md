# 评估批次 commandamp-round-compare-20261209-001

任务：`RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0`；训练：`2026-12-08_14-35-31`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| native-natural-42-a01 | completed | natural-42-local，2000 / 64 / 42 | complete | [结果](<raw/native-natural-42-a01/result.json>) / [日志](<raw/native-natural-42-a01/console.log>) |
| native-turn-42-a01 | completed | archive-turn，250 / 16 / 42 | complete | [结果](<raw/native-turn-42-a01/result.json>) / [日志](<raw/native-turn-42-a01/console.log>) |

## 策略与场景

- checkpoint SHA-256：`b40bcb61fc72c58aadee5f37067ff11f95b6ebdfea64d10d5973769846db3388`；runner：`OnPolicyRunnerAmp`。
- [场景来源 scenario-a1eefb2f2a3c95fcb0cdd8a2542d19d0530c4160708f7dad54125e45945c2029.json](<../../provenance/scenario-a1eefb2f2a3c95fcb0cdd8a2542d19d0530c4160708f7dad54125e45945c2029.json>)
- [场景来源 scenario-c381bc264eb13efc65ad209af0767ee495e2a4907c83bd3145284acb48d7c3cc.json](<../../provenance/scenario-c381bc264eb13efc65ad209af0767ee495e2a4907c83bd3145284acb48d7c3cc.json>)
- [训练上下文 context-dddfe9f8989c990cc763bfbba045fbe42f488e789eb3f6dfb2d6fb1239c015c3.json](<../../provenance/context-dddfe9f8989c990cc763bfbba045fbe42f488e789eb3f6dfb2d6fb1239c015c3.json>)
- [训练有效配置 config-a7b370e090b09862719b0be3c90cb4bc86b469a18d575db44409bdb69db55ebc.json](<../../provenance/config-a7b370e090b09862719b0be3c90cb4bc86b469a18d575db44409bdb69db55ebc.json>)

- `native-natural-42-a01` 指标：`{"max_joint_velocity_utilization": 1.7730802536010741, "max_tilt": 0.48438337445259094, "termination_rate": 0.0, "tracking_xy_rmse": 0.22051191315689928, "tracking_yaw_rmse": 0.18290295161800105}`
- `native-natural-42-a01` 命令调度：`[]`；训练配置覆盖：`{}`。
- `native-turn-42-a01` 指标：`{"max_joint_velocity_utilization": 1.0918340682983398, "max_tilt": 0.20902562141418457, "termination_rate": 0.0, "tracking_xy_rmse": 0.12419426776485923, "tracking_yaw_rmse": 0.19033377593815443}`
- `native-turn-42-a01` 命令调度：`[{"command": [0, 0, 0], "end_step": 49, "start_step": 0}, {"command": [0, 0, 0.35], "end_step": 249, "start_step": 50}]`；训练配置覆盖：`{}`。

## 观察与限制

- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据


## 建议与待授权事项

- 按批次报告检查失败项和动作表现；复测使用新的 batch_id 与 attempt_id。
