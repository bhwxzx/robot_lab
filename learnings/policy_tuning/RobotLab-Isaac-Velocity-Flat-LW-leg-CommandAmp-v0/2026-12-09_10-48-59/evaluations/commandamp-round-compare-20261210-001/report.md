# 评估批次 commandamp-round-compare-20261210-001

任务：`RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0`；训练：`2026-12-09_10-48-59`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| native-natural-42-a01 | completed | natural-42-local，2000 / 64 / 42 | complete | [结果](<raw/native-natural-42-a01/result.json>) / [日志](<raw/native-natural-42-a01/console.log>) |
| native-turn-42-a01 | completed | archive-turn，250 / 16 / 42 | complete | [结果](<raw/native-turn-42-a01/result.json>) / [日志](<raw/native-turn-42-a01/console.log>) |

## 策略与场景

- checkpoint SHA-256：`f18769ea66d8a0b813d1729086832f9a9bc05f2392b9d12c0eb4af778b65ce8e`；runner：`OnPolicyRunnerAmp`。
- [场景来源 scenario-4ca8946864c8baf094339a2be8835a9844f597d0e85571bc365cac16f85a8236.json](<../../provenance/scenario-4ca8946864c8baf094339a2be8835a9844f597d0e85571bc365cac16f85a8236.json>)
- [场景来源 scenario-faa6722bf9c4c8ed4968679c3e9bf21b1099edde3cd5130a9abe7f62ac32df73.json](<../../provenance/scenario-faa6722bf9c4c8ed4968679c3e9bf21b1099edde3cd5130a9abe7f62ac32df73.json>)
- [训练上下文 context-8758a41b3128f7c3dc260db5bcb3b88c57c6ea67d439434ded269eef072a0aff.json](<../../provenance/context-8758a41b3128f7c3dc260db5bcb3b88c57c6ea67d439434ded269eef072a0aff.json>)
- [训练有效配置 config-59a51e49def219fa22ca19b568428f4353cc86c60409e40d48bf4311d24a5ed4.json](<../../provenance/config-59a51e49def219fa22ca19b568428f4353cc86c60409e40d48bf4311d24a5ed4.json>)

- `native-natural-42-a01` 指标：`{"max_joint_velocity_utilization": 2.9897308349609375, "max_tilt": 0.4582143723964691, "termination_rate": 0.0, "tracking_xy_rmse": 0.18346463195350696, "tracking_yaw_rmse": 0.1674945183872179}`
- `native-natural-42-a01` 命令调度：`[]`；训练配置覆盖：`{}`。
- `native-turn-42-a01` 指标：`{"max_joint_velocity_utilization": 1.0835792541503906, "max_tilt": 0.22847679257392883, "termination_rate": 0.0, "tracking_xy_rmse": 0.0989231868735088, "tracking_yaw_rmse": 0.1547034678720311}`
- `native-turn-42-a01` 命令调度：`[{"command": [0, 0, 0], "end_step": 49, "start_step": 0}, {"command": [0, 0, 0.35], "end_step": 249, "start_step": 50}]`；训练配置覆盖：`{}`。

## 观察与限制

- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据


## 建议与待授权事项

- 按批次报告检查失败项和动作表现；复测使用新的 batch_id 与 attempt_id。
