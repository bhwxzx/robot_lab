# 评估批次 commandamp-round-compare-20261207-001

任务：`RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0`；训练：`2026-12-06_18-00-36`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| native-natural-42-a01 | completed | natural-42-local，2000 / 64 / 42 | complete | [结果](<raw/native-natural-42-a01/result.json>) / [日志](<raw/native-natural-42-a01/console.log>) |
| native-turn-42-a01 | completed | archive-turn，250 / 16 / 42 | complete | [结果](<raw/native-turn-42-a01/result.json>) / [日志](<raw/native-turn-42-a01/console.log>) |

## 策略与场景

- checkpoint SHA-256：`5499b18ba25204480a6ece9ed41208500f9bc8706e0f1ce78f56a6bdbc6ce07e`；runner：`OnPolicyRunnerAmp`。
- [场景来源 scenario-76a0a837b32a8dde95324d252283eb1abe3d7f1965db1b4eda25d925bb054eb2.json](<../../provenance/scenario-76a0a837b32a8dde95324d252283eb1abe3d7f1965db1b4eda25d925bb054eb2.json>)
- [场景来源 scenario-f9ec6474205f03c77e5429403e6593a705bef745ef5138efd6d0e771bb758e6a.json](<../../provenance/scenario-f9ec6474205f03c77e5429403e6593a705bef745ef5138efd6d0e771bb758e6a.json>)
- [训练上下文 context-be2152c7970ff1f76b7d02f467e6d7b4207dbd63d8dab50d286fc879e8cc4450.json](<../../provenance/context-be2152c7970ff1f76b7d02f467e6d7b4207dbd63d8dab50d286fc879e8cc4450.json>)
- [训练有效配置 config-803b2d3e7563319fa85919a3c49b2bdffbf51ba83a8af98bdb1fdd8486b40859.json](<../../provenance/config-803b2d3e7563319fa85919a3c49b2bdffbf51ba83a8af98bdb1fdd8486b40859.json>)

- `native-natural-42-a01` 指标：`{"max_joint_velocity_utilization": 2.3090660095214846, "max_tilt": 0.42669594287872314, "termination_rate": 0.0, "tracking_xy_rmse": 0.27551227472532636, "tracking_yaw_rmse": 0.20754986350813082}`
- `native-natural-42-a01` 命令调度：`[]`；训练配置覆盖：`{}`。
- `native-turn-42-a01` 指标：`{"max_joint_velocity_utilization": 1.1144474983215331, "max_tilt": 0.20603783428668976, "termination_rate": 0.0, "tracking_xy_rmse": 0.2369490971275573, "tracking_yaw_rmse": 0.22638174393083474}`
- `native-turn-42-a01` 命令调度：`[{"command": [0, 0, 0], "end_step": 49, "start_step": 0}, {"command": [0, 0, 0.35], "end_step": 249, "start_step": 50}]`；训练配置覆盖：`{}`。

## 观察与限制

- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据


## 建议与待授权事项

- 按批次报告检查失败项和动作表现；复测使用新的 batch_id 与 attempt_id。
