# 评估批次 commandamp-local-round-native-20261205-001

任务：`RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0`；训练：`2026-12-03_21-38-57`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| natural-42-local-a01 | completed | natural-42-local，2000 / 64 / 42 | complete | [结果](<raw/natural-42-local-a01/result.json>) / [日志](<raw/natural-42-local-a01/console.log>) |
| archive-turn-a01 | completed | archive-turn，250 / 16 / 42 | complete | [结果](<raw/archive-turn-a01/result.json>) / [日志](<raw/archive-turn-a01/console.log>) |

## 策略与场景

- checkpoint SHA-256：`ca39cfbb50975d270852d84c2c7094204318b778435fb6e685ef98facc7aa5ef`；runner：`OnPolicyRunnerAmp`。
- [场景来源 scenario-2b26b826917741fc2a8e18abb7a1ceba46b782a6ca1e7e1240141368a48396e2.json](<../../provenance/scenario-2b26b826917741fc2a8e18abb7a1ceba46b782a6ca1e7e1240141368a48396e2.json>)
- [场景来源 scenario-35d08b84a88137a37f079ccdb2fbe8afef1f25883d53b06a690ef23c65187e16.json](<../../provenance/scenario-35d08b84a88137a37f079ccdb2fbe8afef1f25883d53b06a690ef23c65187e16.json>)
- [训练上下文 context-6749ec7d46d34bd15b78f6192359e4792b726e466451ab7fa13b5be75b86ed10.json](<../../provenance/context-6749ec7d46d34bd15b78f6192359e4792b726e466451ab7fa13b5be75b86ed10.json>)
- [训练有效配置 config-93c64db5d10bedcd3730b6d4f65d46e8b12c7fc91c15dd3cccdad2d1ef47104e.json](<../../provenance/config-93c64db5d10bedcd3730b6d4f65d46e8b12c7fc91c15dd3cccdad2d1ef47104e.json>)

- `natural-42-local-a01` 指标：`{"max_joint_velocity_utilization": 2.2264400482177735, "max_tilt": 0.49999070167541504, "termination_rate": 0.0, "tracking_xy_rmse": 0.23426998228729187, "tracking_yaw_rmse": 0.1959389779284303}`
- `natural-42-local-a01` 命令调度：`[]`；训练配置覆盖：`{}`。
- `archive-turn-a01` 指标：`{"max_joint_velocity_utilization": 0.9928197860717773, "max_tilt": 0.18846552073955536, "termination_rate": 0.0, "tracking_xy_rmse": 0.11928691789827973, "tracking_yaw_rmse": 0.16681562004578504}`
- `archive-turn-a01` 命令调度：`[{"start_step": 0, "end_step": 49, "command": [0, 0, 0]}, {"start_step": 50, "end_step": 249, "command": [0, 0, 0.35]}]`；训练配置覆盖：`{}`。

## 观察与限制

- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据


## 建议与待授权事项

- 按批次报告检查失败项和动作表现；复测使用新的 batch_id 与 attempt_id。
