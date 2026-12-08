# 评估批次 commandamp-round-compare-20261208-001

任务：`RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0`；训练：`2026-12-07_15-00-01`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| native-natural-42-a01 | failed | natural-42-local，2000 / 64 / 42 | — | — / [日志](<raw/native-natural-42-a01/console.log>) |
| native-turn-42-a01 | failed | archive-turn，250 / 16 / 42 | — | — / [日志](<raw/native-turn-42-a01/console.log>) |

## 策略与场景


- `native-natural-42-a01` 命令调度：`[]`；训练配置覆盖：`{}`。
- `native-natural-42-a01` 未完成原因：evaluation exit=-11; see console log
- `native-turn-42-a01` 命令调度：`[{"command": [0, 0, 0], "end_step": 49, "start_step": 0}, {"command": [0, 0, 0.35], "end_step": 249, "start_step": 50}]`；训练配置覆盖：`{}`。
- `native-turn-42-a01` 未完成原因：evaluation exit=-11; see console log

## 观察与限制

- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据


## 建议与待授权事项

- 按批次报告检查失败项和动作表现；复测使用新的 batch_id 与 attempt_id。
