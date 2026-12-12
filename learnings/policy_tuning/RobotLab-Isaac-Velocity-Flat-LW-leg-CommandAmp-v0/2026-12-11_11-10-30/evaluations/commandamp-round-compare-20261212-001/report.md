# 评估批次 commandamp-round-compare-20261212-001

任务：`RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0`；训练：`2026-12-11_11-10-30`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| native-natural-42-a01 | completed | natural-42-local，2000 / 64 / 42 | complete | [结果](<raw/native-natural-42-a01/result.json>) / [日志](<raw/native-natural-42-a01/console.log>) |
| native-turn-42-a01 | completed | archive-turn，250 / 16 / 42 | complete | [结果](<raw/native-turn-42-a01/result.json>) / [日志](<raw/native-turn-42-a01/console.log>) |

## 策略与场景

- checkpoint SHA-256：`576da9720451b97b0cfa0cd8520dfbe37dd9048b5566243ea87b5c0fa05c195a`；runner：`OnPolicyRunnerAmp`。
- [场景来源 scenario-2af06a25ea2671059db4263657f338ed8d1c8fd619b4c43e3eb4ce54af40948c.json](<../../provenance/scenario-2af06a25ea2671059db4263657f338ed8d1c8fd619b4c43e3eb4ce54af40948c.json>)
- [场景来源 scenario-68cdf38afc39ecb41ae359f0e2d1cde673f605eab6bd746fed58ca02c8cb387d.json](<../../provenance/scenario-68cdf38afc39ecb41ae359f0e2d1cde673f605eab6bd746fed58ca02c8cb387d.json>)
- [训练上下文 context-885367f817141882e258db5864030efc784950adccae2d947c080ba99eae519f.json](<../../provenance/context-885367f817141882e258db5864030efc784950adccae2d947c080ba99eae519f.json>)
- [训练有效配置 config-fd69e67d2c002a94b55552a8d8860166665cb74719c29c58a8c0e4bd01964048.json](<../../provenance/config-fd69e67d2c002a94b55552a8d8860166665cb74719c29c58a8c0e4bd01964048.json>)

- `native-natural-42-a01` 指标：`{"max_joint_velocity_utilization": 2.6468008041381834, "max_tilt": 0.49327245354652405, "termination_rate": 0.0, "tracking_xy_rmse": 0.2372724186911767, "tracking_yaw_rmse": 0.1915635823599231}`
- `native-natural-42-a01` 命令调度：`[]`；训练配置覆盖：`{}`。
- `native-turn-42-a01` 指标：`{"max_joint_velocity_utilization": 1.1066952705383302, "max_tilt": 0.16689151525497437, "termination_rate": 0.0, "tracking_xy_rmse": 0.11311848432531733, "tracking_yaw_rmse": 0.18141890542562034}`
- `native-turn-42-a01` 命令调度：`[{"command": [0, 0, 0], "end_step": 49, "start_step": 0}, {"command": [0, 0, 0.35], "end_step": 249, "start_step": 50}]`；训练配置覆盖：`{}`。

## 观察与限制

- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据


## 建议与待授权事项

- 按批次报告检查失败项和动作表现；复测使用新的 batch_id 与 attempt_id。
