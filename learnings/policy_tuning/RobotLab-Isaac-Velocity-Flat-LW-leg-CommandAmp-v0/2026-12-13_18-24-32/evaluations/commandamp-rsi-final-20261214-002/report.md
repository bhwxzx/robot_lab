# 评估批次 commandamp-rsi-final-20261214-002

任务：`RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0`；训练：`2026-12-13_18-24-32`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| final-solo-42-a01 | completed | ordinary-start-speed-sweep，1990 / 1 / 42 | complete | [结果](<raw/final-solo-42-a01/result.json>) / [日志](<raw/final-solo-42-a01/console.log>) |
| final-natural-42-a01 | completed | natural-42-local，2000 / 64 / 42 | complete | [结果](<raw/final-natural-42-a01/result.json>) / [日志](<raw/final-natural-42-a01/console.log>) |
| final-turn-42-a01 | completed | archive-turn，250 / 16 / 42 | complete | [结果](<raw/final-turn-42-a01/result.json>) / [日志](<raw/final-turn-42-a01/console.log>) |
| final-reversal-42-a01 | completed | forward-reverse-stop-yaw，990 / 32 / 42 | complete | [结果](<raw/final-reversal-42-a01/result.json>) / [日志](<raw/final-reversal-42-a01/console.log>) |

## 策略与场景

- checkpoint SHA-256：`5900c86d18b9c71d78aaa6ef8bc008f072a019cf08efba40d4fb8e668c64e058`；runner：`OnPolicyRunnerAmp`。
- [场景来源 scenario-28ce059132a1f4c28b634fb1d3485cdf21bb60235d6f46f6eed024f0a308db41.json](<../../provenance/scenario-28ce059132a1f4c28b634fb1d3485cdf21bb60235d6f46f6eed024f0a308db41.json>)
- [场景来源 scenario-4f094e610ed6b3b42d5906e9c710d13efb5c7d4934a037fe524a0c3e61123db2.json](<../../provenance/scenario-4f094e610ed6b3b42d5906e9c710d13efb5c7d4934a037fe524a0c3e61123db2.json>)
- [场景来源 scenario-a4ac27d6c1d0824de4a32b243f33a8660329b7b429c2cbab74ecf4febe7b2c32.json](<../../provenance/scenario-a4ac27d6c1d0824de4a32b243f33a8660329b7b429c2cbab74ecf4febe7b2c32.json>)
- [场景来源 scenario-a610a3c66cf11b400e919ffd1a6857ebb8e0b8e31de418910198ab1123194ae7.json](<../../provenance/scenario-a610a3c66cf11b400e919ffd1a6857ebb8e0b8e31de418910198ab1123194ae7.json>)
- [训练上下文 context-72467100608667d9dc508f3b54f92bfeb899675f37f1312a5137f68994becf54.json](<../../provenance/context-72467100608667d9dc508f3b54f92bfeb899675f37f1312a5137f68994becf54.json>)
- [训练有效配置 config-131d8f85265a3db5aa14d0dfe3d5d3a89970937cabd3ccc4f7d70851e89e747d.json](<../../provenance/config-131d8f85265a3db5aa14d0dfe3d5d3a89970937cabd3ccc4f7d70851e89e747d.json>)

- `final-solo-42-a01` 指标：`{"max_joint_velocity_utilization": 0.9999645233154297, "max_tilt": 0.1237063929438591, "termination_rate": 0.0, "tracking_xy_rmse": 0.19201012243518623, "tracking_yaw_rmse": 0.10152540866530034}`
- `final-solo-42-a01` 命令调度：`[{"command": [0, 0, 0], "end_step": 99, "start_step": 0}, {"command": [0.2, 0, 0], "end_step": 249, "start_step": 100}, {"command": [0.4, 0, 0], "end_step": 399, "start_step": 250}, {"command": [0.8, 0, 0], "end_step": 549, "start_step": 400}, {"command": [-0.8, 0, 0], "end_step": 699, "start_step": 550}, {"command": [0, 0, 0], "end_step": 799, "start_step": 700}, {"command": [0, 0, 0.35], "end_step": 989, "start_step": 800}, {"command": [0, 0, 0], "end_step": 1099, "start_step": 990}, {"command": [0.4, 0, 0], "end_step": 1409, "start_step": 1100}, {"command": [0.2, 0, 0], "end_step": 1634, "start_step": 1410}, {"command": [0, 0, 0], "end_step": 1709, "start_step": 1635}, {"command": [-0.4, 0, 0], "end_step": 1929, "start_step": 1710}, {"command": [0, 0, 0], "end_step": 1989, "start_step": 1930}]`；训练配置覆盖：`{"events.randomize_actuator_gains": null, "events.randomize_push_robot": null, "scene.replicate_physics": true}`。
- `final-natural-42-a01` 指标：`{"max_joint_velocity_utilization": 2.739002990722656, "max_tilt": 0.5717709064483643, "termination_rate": 0.0, "tracking_xy_rmse": 0.1998820463031295, "tracking_yaw_rmse": 0.18265356543627448}`
- `final-natural-42-a01` 命令调度：`[]`；训练配置覆盖：`{}`。
- `final-turn-42-a01` 指标：`{"max_joint_velocity_utilization": 1.0363453865051269, "max_tilt": 0.18400509655475616, "termination_rate": 0.0, "tracking_xy_rmse": 0.10270480754165937, "tracking_yaw_rmse": 0.16781582703013248}`
- `final-turn-42-a01` 命令调度：`[{"command": [0, 0, 0], "end_step": 49, "start_step": 0}, {"command": [0, 0, 0.35], "end_step": 249, "start_step": 50}]`；训练配置覆盖：`{}`。
- `final-reversal-42-a01` 指标：`{"max_joint_velocity_utilization": 1.8025495529174804, "max_tilt": 0.2559737265110016, "termination_rate": 0.0, "tracking_xy_rmse": 0.20146620075037522, "tracking_yaw_rmse": 0.15338761654399138}`
- `final-reversal-42-a01` 命令调度：`[{"command": [0, 0, 0], "end_step": 99, "start_step": 0}, {"command": [0.6, 0, 0], "end_step": 299, "start_step": 100}, {"command": [-0.6, 0, 0], "end_step": 499, "start_step": 300}, {"command": [0, 0, 0], "end_step": 599, "start_step": 500}, {"command": [0, 0, 0.35], "end_step": 749, "start_step": 600}, {"command": [0, 0, -0.35], "end_step": 899, "start_step": 750}, {"command": [0, 0, 0], "end_step": 989, "start_step": 900}]`；训练配置覆盖：`{}`。

## 观察与限制

- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据


## 建议与待授权事项

- 按批次报告检查失败项和动作表现；复测使用新的 batch_id 与 attempt_id。
