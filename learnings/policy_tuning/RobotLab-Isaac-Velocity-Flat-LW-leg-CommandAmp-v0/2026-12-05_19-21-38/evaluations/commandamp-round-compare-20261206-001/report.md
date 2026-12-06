# 评估批次 commandamp-round-compare-20261206-001

任务：`RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0`；训练：`2026-12-05_19-21-38`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| native-natural-42-a01 | completed | natural-42-local，2000 / 64 / 42 | complete | [结果](<raw/native-natural-42-a01/result.json>) / [日志](<raw/native-natural-42-a01/console.log>) |
| native-turn-42-a01 | completed | archive-turn，250 / 16 / 42 | complete | [结果](<raw/native-turn-42-a01/result.json>) / [日志](<raw/native-turn-42-a01/console.log>) |

## 策略与场景

- checkpoint SHA-256：`9bc94dc24d676051b595251ad235526a110d3b5e9d1a212f3a7474b8894b3ec3`；runner：`OnPolicyRunnerAmp`。
- [场景来源 scenario-3a39ba5696dc401c4a754e328e2d14535cbe4a1320d581fb61a5bb4d57c53790.json](<../../provenance/scenario-3a39ba5696dc401c4a754e328e2d14535cbe4a1320d581fb61a5bb4d57c53790.json>)
- [场景来源 scenario-ecccbb9c270b6b40f28a8617783084a176eeae2490f82936b135b687fa0e51ab.json](<../../provenance/scenario-ecccbb9c270b6b40f28a8617783084a176eeae2490f82936b135b687fa0e51ab.json>)
- [训练上下文 context-901efb873aa6b7d0f0ff1ee88da5e0444a65caa997cb58a23bbdf059d97ceffd.json](<../../provenance/context-901efb873aa6b7d0f0ff1ee88da5e0444a65caa997cb58a23bbdf059d97ceffd.json>)
- [训练有效配置 config-74eb1cc030ed1716c2dda907728397484217c2657c4fc88f9a067b57e6b380e8.json](<../../provenance/config-74eb1cc030ed1716c2dda907728397484217c2657c4fc88f9a067b57e6b380e8.json>)

- `native-natural-42-a01` 指标：`{"max_joint_velocity_utilization": 3.3849407196044923, "max_tilt": 0.6724358797073364, "termination_rate": 7.8125e-06, "tracking_xy_rmse": 0.240862547923229, "tracking_yaw_rmse": 0.18798292311674172}`
- `native-natural-42-a01` 命令调度：`[]`；训练配置覆盖：`{}`。
- `native-turn-42-a01` 指标：`{"max_joint_velocity_utilization": 1.0534905433654784, "max_tilt": 0.22927626967430115, "termination_rate": 0.0, "tracking_xy_rmse": 0.12487980452441809, "tracking_yaw_rmse": 0.17614852713621088}`
- `native-turn-42-a01` 命令调度：`[{"command": [0, 0, 0], "end_step": 49, "start_step": 0}, {"command": [0, 0, 0.35], "end_step": 249, "start_step": 50}]`；训练配置覆盖：`{}`。

## 观察与限制

- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据


## 建议与待授权事项

- 按批次报告检查失败项和动作表现；复测使用新的 batch_id 与 attempt_id。
