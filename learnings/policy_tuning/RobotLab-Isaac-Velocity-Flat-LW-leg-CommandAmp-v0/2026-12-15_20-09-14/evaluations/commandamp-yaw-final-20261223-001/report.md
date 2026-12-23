# 评估批次 commandamp-yaw-final-20261223-001

任务：`RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0`；训练：`2026-12-15_20-09-14`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| yaw-solo-42-a01 | completed | ordinary-start-speed-sweep，1990 / 1 / 42 | complete | [结果](<raw/yaw-solo-42-a01/result.json>) / [日志](<raw/yaw-solo-42-a01/console.log>) |
| yaw-natural-42-a01 | completed | natural-42-local，2000 / 64 / 42 | complete | [结果](<raw/yaw-natural-42-a01/result.json>) / [日志](<raw/yaw-natural-42-a01/console.log>) |
| yaw-turn-42-a01 | completed | archive-turn，250 / 16 / 42 | complete | [结果](<raw/yaw-turn-42-a01/result.json>) / [日志](<raw/yaw-turn-42-a01/console.log>) |
| yaw-reversal-42-a01 | completed | forward-reverse-stop-yaw，990 / 32 / 42 | complete | [结果](<raw/yaw-reversal-42-a01/result.json>) / [日志](<raw/yaw-reversal-42-a01/console.log>) |

## 策略与场景

- checkpoint SHA-256：`cffeb55b54665f810d985ac7f57880a499af0abb42aa5e106f2b6251877a3189`；runner：`OnPolicyRunnerAmp`。
- [场景来源 scenario-2126ff5b620419d297caa70d6c1a1db0a5c6e50e546253a3a0f4eacfff8ae6fc.json](<../../provenance/scenario-2126ff5b620419d297caa70d6c1a1db0a5c6e50e546253a3a0f4eacfff8ae6fc.json>)
- [场景来源 scenario-4e880bbd84214881952430791b66b45728fd13e1ff6b5f360f431d2b852f43b9.json](<../../provenance/scenario-4e880bbd84214881952430791b66b45728fd13e1ff6b5f360f431d2b852f43b9.json>)
- [场景来源 scenario-cdd4cfafe5eaed5b4832b6e235502f27423b9afe4c068ce73ca044c55f8f9110.json](<../../provenance/scenario-cdd4cfafe5eaed5b4832b6e235502f27423b9afe4c068ce73ca044c55f8f9110.json>)
- [场景来源 scenario-e6f2e146b2367e9f58ce862708404235cc284bba30f509acdcb69e1b23f94106.json](<../../provenance/scenario-e6f2e146b2367e9f58ce862708404235cc284bba30f509acdcb69e1b23f94106.json>)
- [训练上下文 context-b750eb8702bff1bfa94afdfc782ca1fe928eb223d4b7954b9adbfcae98c7902a.json](<../../provenance/context-b750eb8702bff1bfa94afdfc782ca1fe928eb223d4b7954b9adbfcae98c7902a.json>)
- [训练有效配置 config-96fe8ef7ca860f0b849c4d3b7dac84509d35d8f3fffb33d8240cad40b5c2c5ec.json](<../../provenance/config-96fe8ef7ca860f0b849c4d3b7dac84509d35d8f3fffb33d8240cad40b5c2c5ec.json>)

- `yaw-solo-42-a01` 指标：`{"max_joint_velocity_utilization": 0.9595737457275391, "max_tilt": 0.1491500288248062, "termination_rate": 0.0, "tracking_xy_rmse": 0.22737920145841906, "tracking_yaw_rmse": 0.12709025372186003}`
- `yaw-solo-42-a01` 命令调度：`[{"command": [0, 0, 0], "end_step": 99, "start_step": 0}, {"command": [0.2, 0, 0], "end_step": 249, "start_step": 100}, {"command": [0.4, 0, 0], "end_step": 399, "start_step": 250}, {"command": [0.8, 0, 0], "end_step": 549, "start_step": 400}, {"command": [-0.8, 0, 0], "end_step": 699, "start_step": 550}, {"command": [0, 0, 0], "end_step": 799, "start_step": 700}, {"command": [0, 0, 0.35], "end_step": 989, "start_step": 800}, {"command": [0, 0, 0], "end_step": 1099, "start_step": 990}, {"command": [0.4, 0, 0], "end_step": 1409, "start_step": 1100}, {"command": [0.2, 0, 0], "end_step": 1634, "start_step": 1410}, {"command": [0, 0, 0], "end_step": 1709, "start_step": 1635}, {"command": [-0.4, 0, 0], "end_step": 1929, "start_step": 1710}, {"command": [0, 0, 0], "end_step": 1989, "start_step": 1930}]`；训练配置覆盖：`{"events.randomize_actuator_gains": null, "events.randomize_push_robot": null, "scene.replicate_physics": true}`。
- `yaw-natural-42-a01` 指标：`{"max_joint_velocity_utilization": 2.2277997970581054, "max_tilt": 0.4212476909160614, "termination_rate": 0.0, "tracking_xy_rmse": 0.2510827916572375, "tracking_yaw_rmse": 0.22295275636281653}`
- `yaw-natural-42-a01` 命令调度：`[]`；训练配置覆盖：`{}`。
- `yaw-turn-42-a01` 指标：`{"max_joint_velocity_utilization": 1.1081757545471191, "max_tilt": 0.18046176433563232, "termination_rate": 0.0, "tracking_xy_rmse": 0.11665390748254982, "tracking_yaw_rmse": 0.1847692058501157}`
- `yaw-turn-42-a01` 命令调度：`[{"command": [0, 0, 0], "end_step": 49, "start_step": 0}, {"command": [0, 0, 0.35], "end_step": 249, "start_step": 50}]`；训练配置覆盖：`{}`。
- `yaw-reversal-42-a01` 指标：`{"max_joint_velocity_utilization": 1.2860799789428712, "max_tilt": 0.326456755399704, "termination_rate": 0.0, "tracking_xy_rmse": 0.22926450550172695, "tracking_yaw_rmse": 0.18073256790536849}`
- `yaw-reversal-42-a01` 命令调度：`[{"command": [0, 0, 0], "end_step": 99, "start_step": 0}, {"command": [0.6, 0, 0], "end_step": 299, "start_step": 100}, {"command": [-0.6, 0, 0], "end_step": 499, "start_step": 300}, {"command": [0, 0, 0], "end_step": 599, "start_step": 500}, {"command": [0, 0, 0.35], "end_step": 749, "start_step": 600}, {"command": [0, 0, -0.35], "end_step": 899, "start_step": 750}, {"command": [0, 0, 0], "end_step": 989, "start_step": 900}]`；训练配置覆盖：`{}`。

## 观察与限制

- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据


## 建议与待授权事项

- 按批次报告检查失败项和动作表现；复测使用新的 batch_id 与 attempt_id。
