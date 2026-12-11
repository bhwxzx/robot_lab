# 评估批次 commandamp-round-compare-20261211-001

任务：`RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0`；训练：`2026-12-10_12-58-44`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| native-natural-42-a01 | completed | natural-42-local，2000 / 64 / 42 | complete | [结果](<raw/native-natural-42-a01/result.json>) / [日志](<raw/native-natural-42-a01/console.log>) |
| native-turn-42-a01 | completed | archive-turn，250 / 16 / 42 | complete | [结果](<raw/native-turn-42-a01/result.json>) / [日志](<raw/native-turn-42-a01/console.log>) |

## 策略与场景

- checkpoint SHA-256：`1ac32959b5593274de2963dfc233bbb16389f8a4cc1ec819d580bcf1af77e410`；runner：`OnPolicyRunnerAmp`。
- [场景来源 scenario-ac4abadb203d27f9a1ce484c2c3fdcc9339a937e63ad895b81195a43a7ea8e08.json](<../../provenance/scenario-ac4abadb203d27f9a1ce484c2c3fdcc9339a937e63ad895b81195a43a7ea8e08.json>)
- [场景来源 scenario-dbaa391cf23f1aca69207c9c458a7f27c64d07928de7a1173af1bdea3d092191.json](<../../provenance/scenario-dbaa391cf23f1aca69207c9c458a7f27c64d07928de7a1173af1bdea3d092191.json>)
- [训练上下文 context-3c599001282b33ee474dc4aa6f479101674b61b5ccdfc1ac467faa23ef8e40ea.json](<../../provenance/context-3c599001282b33ee474dc4aa6f479101674b61b5ccdfc1ac467faa23ef8e40ea.json>)
- [训练有效配置 config-d11da4a1fe94188ae451cc13a38aa0ee36750fde037dfceb107830f00b461c69.json](<../../provenance/config-d11da4a1fe94188ae451cc13a38aa0ee36750fde037dfceb107830f00b461c69.json>)

- `native-natural-42-a01` 指标：`{"max_joint_velocity_utilization": 1.9741634368896483, "max_tilt": 0.595003068447113, "termination_rate": 0.0, "tracking_xy_rmse": 0.19748051978067127, "tracking_yaw_rmse": 0.1748008867441982}`
- `native-natural-42-a01` 命令调度：`[]`；训练配置覆盖：`{}`。
- `native-turn-42-a01` 指标：`{"max_joint_velocity_utilization": 1.0467116355895996, "max_tilt": 0.212931826710701, "termination_rate": 0.0, "tracking_xy_rmse": 0.09846631542529997, "tracking_yaw_rmse": 0.15703964966222086}`
- `native-turn-42-a01` 命令调度：`[{"command": [0, 0, 0], "end_step": 49, "start_step": 0}, {"command": [0, 0, 0.35], "end_step": 249, "start_step": 50}]`；训练配置覆盖：`{}`。

## 观察与限制

- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据


## 建议与待授权事项

- 按批次报告检查失败项和动作表现；复测使用新的 batch_id 与 attempt_id。
