# 评估批次 commandamp-local-native-20261212-001

任务：`RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0`；训练：`2026-12-11_10-48-54`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| natural-42-local-a01 | completed | natural-42-local，2000 / 64 / 42 | complete | [结果](<raw/natural-42-local-a01/result.json>) / [日志](<raw/natural-42-local-a01/console.log>) |
| archive-turn-a01 | completed | archive-turn，250 / 16 / 42 | complete | [结果](<raw/archive-turn-a01/result.json>) / [日志](<raw/archive-turn-a01/console.log>) |

## 策略与场景

- checkpoint SHA-256：`37eabdadb2c0bf550f8659ba39c4530921126ce519a3e34205f146ffa96bb02c`；runner：`OnPolicyRunnerAmp`。
- [场景来源 scenario-487bb0be429966e0b9d6bc08a3fd2baf84b26008dcf1cdec0e4a76307ad8f31d.json](<../../provenance/scenario-487bb0be429966e0b9d6bc08a3fd2baf84b26008dcf1cdec0e4a76307ad8f31d.json>)
- [场景来源 scenario-875d68e343806c0585c00c55d1d28a8e03fa22b40e3ff0d878ed5cd1408e283e.json](<../../provenance/scenario-875d68e343806c0585c00c55d1d28a8e03fa22b40e3ff0d878ed5cd1408e283e.json>)
- [训练上下文 context-881d04fe288562e7bed5b5dd43e020f1f46a02cf238f8bd89c7d3f049e786a94.json](<../../provenance/context-881d04fe288562e7bed5b5dd43e020f1f46a02cf238f8bd89c7d3f049e786a94.json>)
- [训练有效配置 config-9e5b2d40af712a0d1839628072c9c739b04d7338c192e9783e812942df4fbf0d.json](<../../provenance/config-9e5b2d40af712a0d1839628072c9c739b04d7338c192e9783e812942df4fbf0d.json>)

- `natural-42-local-a01` 指标：`{"max_joint_velocity_utilization": 2.4331571578979494, "max_tilt": 0.3749314546585083, "termination_rate": 0.0, "tracking_xy_rmse": 0.21851055826643667, "tracking_yaw_rmse": 0.18171256592799845}`
- `natural-42-local-a01` 命令调度：`[]`；训练配置覆盖：`{}`。
- `archive-turn-a01` 指标：`{"max_joint_velocity_utilization": 1.1934438705444337, "max_tilt": 0.21713681519031525, "termination_rate": 0.0, "tracking_xy_rmse": 0.10226303808198421, "tracking_yaw_rmse": 0.16323012776935092}`
- `archive-turn-a01` 命令调度：`[{"command": [0, 0, 0], "end_step": 49, "start_step": 0}, {"command": [0, 0, 0.35], "end_step": 249, "start_step": 50}]`；训练配置覆盖：`{}`。

## 观察与限制

- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据


## 建议与待授权事项

- 按批次报告检查失败项和动作表现；复测使用新的 batch_id 与 attempt_id。
