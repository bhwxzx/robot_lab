# 评估批次 commandamp-motion-20261213-001

任务：`RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0`；训练：`2026-12-12_22-24-22`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| native-natural-42-a01 | completed | natural-42-local，2000 / 64 / 42 | complete | [结果](<raw/native-natural-42-a01/result.json>) / [日志](<raw/native-natural-42-a01/console.log>) |
| native-turn-42-a01 | completed | archive-turn，250 / 16 / 42 | complete | [结果](<raw/native-turn-42-a01/result.json>) / [日志](<raw/native-turn-42-a01/console.log>) |
| native-reversal-42-a01 | completed | forward-reverse-stop-yaw，990 / 32 / 42 | complete | [结果](<raw/native-reversal-42-a01/result.json>) / [日志](<raw/native-reversal-42-a01/console.log>) |

## 策略与场景

- checkpoint SHA-256：`b9418c91eaa0fb3faca1c96e1c0d1dc970918252311b18956a75223cdcc76735`；runner：`OnPolicyRunnerAmp`。
- [场景来源 scenario-b39096bd67a8c84ca7398c6ab5c4e94947445aa7de196c5b386ae8f23e891f45.json](<../../provenance/scenario-b39096bd67a8c84ca7398c6ab5c4e94947445aa7de196c5b386ae8f23e891f45.json>)
- [场景来源 scenario-c44401a95c3d48157fa673c28a612439a156471370fa9b843a326ed45d6055c9.json](<../../provenance/scenario-c44401a95c3d48157fa673c28a612439a156471370fa9b843a326ed45d6055c9.json>)
- [场景来源 scenario-e45d40267acb506ef4900186edf774a0ee9f004f5827ac2c97c42904bf070e87.json](<../../provenance/scenario-e45d40267acb506ef4900186edf774a0ee9f004f5827ac2c97c42904bf070e87.json>)
- [训练上下文 context-b00ad8864182a8bbf75f84c8157b0862d1b86f2bde617128a04b48a2018b5092.json](<../../provenance/context-b00ad8864182a8bbf75f84c8157b0862d1b86f2bde617128a04b48a2018b5092.json>)
- [训练有效配置 config-66e8129ebf0c6b65e124064c1ad6adcce934eebdad2c2b71294100bd124c9db7.json](<../../provenance/config-66e8129ebf0c6b65e124064c1ad6adcce934eebdad2c2b71294100bd124c9db7.json>)

- `native-natural-42-a01` 指标：`{"max_joint_velocity_utilization": 2.0185699462890625, "max_tilt": 0.9890267848968506, "termination_rate": 1.5625e-05, "tracking_xy_rmse": 0.17962853869071543, "tracking_yaw_rmse": 0.1869530124438302}`
- `native-natural-42-a01` 命令调度：`[]`；训练配置覆盖：`{}`。
- `native-turn-42-a01` 指标：`{"max_joint_velocity_utilization": 1.506608009338379, "max_tilt": 0.22005996108055115, "termination_rate": 0.0, "tracking_xy_rmse": 0.10177086628345078, "tracking_yaw_rmse": 0.1652673518332503}`
- `native-turn-42-a01` 命令调度：`[{"command": [0, 0, 0], "end_step": 49, "start_step": 0}, {"command": [0, 0, 0.35], "end_step": 249, "start_step": 50}]`；训练配置覆盖：`{}`。
- `native-reversal-42-a01` 指标：`{"max_joint_velocity_utilization": 2.375757026672363, "max_tilt": 0.3238251507282257, "termination_rate": 0.0, "tracking_xy_rmse": 0.18540380180164323, "tracking_yaw_rmse": 0.1633316090630496}`
- `native-reversal-42-a01` 命令调度：`[{"start_step": 0, "end_step": 99, "command": [0, 0, 0]}, {"start_step": 100, "end_step": 299, "command": [0.6, 0, 0]}, {"start_step": 300, "end_step": 499, "command": [-0.6, 0, 0]}, {"start_step": 500, "end_step": 599, "command": [0, 0, 0]}, {"start_step": 600, "end_step": 749, "command": [0, 0, 0.35]}, {"start_step": 750, "end_step": 899, "command": [0, 0, -0.35]}, {"start_step": 900, "end_step": 989, "command": [0, 0, 0]}]`；训练配置覆盖：`{}`。

## 观察与限制

- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据


## 建议与待授权事项

- 按批次报告检查失败项和动作表现；复测使用新的 batch_id 与 attempt_id。
