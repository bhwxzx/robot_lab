# 评估批次 commandamp-local-native-20261207-001

任务：`RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0`；训练：`2026-12-06_23-38-37`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| natural-42-local-a01 | completed | natural-42-local，2000 / 64 / 42 | complete | [结果](<raw/natural-42-local-a01/result.json>) / [日志](<raw/natural-42-local-a01/console.log>) |
| archive-turn-a01 | completed | archive-turn，250 / 16 / 42 | complete | [结果](<raw/archive-turn-a01/result.json>) / [日志](<raw/archive-turn-a01/console.log>) |

## 策略与场景

- checkpoint SHA-256：`d821a13de8c7357b0da88c3f51abfe958affc98af18bfb54dfb71a3236a74c6c`；runner：`OnPolicyRunnerAmp`。
- [场景来源 scenario-0f56817f0eb911ef22792e0e2e62ed3e39ac4929dee039215cfa942c25872841.json](<../../provenance/scenario-0f56817f0eb911ef22792e0e2e62ed3e39ac4929dee039215cfa942c25872841.json>)
- [场景来源 scenario-89dd80ee0fffb186d9fb81415a0018b5fc0c0bf895b6f13b2221fff1cae89aa1.json](<../../provenance/scenario-89dd80ee0fffb186d9fb81415a0018b5fc0c0bf895b6f13b2221fff1cae89aa1.json>)
- [训练上下文 context-9f15bcb1634084fe7343ed481fdae11c53aec8244e01555887a4852d02533573.json](<../../provenance/context-9f15bcb1634084fe7343ed481fdae11c53aec8244e01555887a4852d02533573.json>)
- [训练有效配置 config-d5dac448fa6644b561dee5e17d0d64eaab1dcdbc44b03a6954f94da09316a8fc.json](<../../provenance/config-d5dac448fa6644b561dee5e17d0d64eaab1dcdbc44b03a6954f94da09316a8fc.json>)

- `natural-42-local-a01` 指标：`{"max_joint_velocity_utilization": 2.6501754760742187, "max_tilt": 0.34119105339050293, "termination_rate": 0.0, "tracking_xy_rmse": 0.28184869862089407, "tracking_yaw_rmse": 0.20840105457771985}`
- `natural-42-local-a01` 命令调度：`[]`；训练配置覆盖：`{}`。
- `archive-turn-a01` 指标：`{"max_joint_velocity_utilization": 1.121797466278076, "max_tilt": 0.1584727019071579, "termination_rate": 0.0, "tracking_xy_rmse": 0.23532300862148597, "tracking_yaw_rmse": 0.23324432501119322}`
- `archive-turn-a01` 命令调度：`[{"command": [0, 0, 0], "end_step": 49, "start_step": 0}, {"command": [0, 0, 0.35], "end_step": 249, "start_step": 50}]`；训练配置覆盖：`{}`。

## 观察与限制

- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据


## 建议与待授权事项

- 按批次报告检查失败项和动作表现；复测使用新的 batch_id 与 attempt_id。
