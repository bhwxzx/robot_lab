# 评估批次 commandamp-round-compare-20261205-001

任务：`RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0`；训练：`2026-12-04_21-30-18`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| native-natural-42-a01 | completed | natural-42-local，2000 / 64 / 42 | complete | [结果](<raw/native-natural-42-a01/result.json>) / [日志](<raw/native-natural-42-a01/console.log>) |
| native-turn-42-a01 | completed | archive-turn，250 / 16 / 42 | complete | [结果](<raw/native-turn-42-a01/result.json>) / [日志](<raw/native-turn-42-a01/console.log>) |

## 策略与场景

- checkpoint SHA-256：`a5cfd518892b1a42ae7f681fd9c70e301e1315f3bb2d756a3189ee9010f6485a`；runner：`OnPolicyRunnerAmp`。
- [场景来源 scenario-67abd40c0015cf64e05c8846c7bb3b7cf58f77213a3e06931cac53b90dbca0cc.json](<../../provenance/scenario-67abd40c0015cf64e05c8846c7bb3b7cf58f77213a3e06931cac53b90dbca0cc.json>)
- [场景来源 scenario-ad24a0e353bddc9a380e9a44df5aa39b081482faeaf330b6437df0f331938a1e.json](<../../provenance/scenario-ad24a0e353bddc9a380e9a44df5aa39b081482faeaf330b6437df0f331938a1e.json>)
- [训练上下文 context-1235a002ae87b348d5210d79e72c470665bf54a6af9aff550fe980e52eadf8e8.json](<../../provenance/context-1235a002ae87b348d5210d79e72c470665bf54a6af9aff550fe980e52eadf8e8.json>)
- [训练有效配置 config-b653d96f234ef0610e8ec659da074ffab1aa0c6f17c711c2d55387efaaf7565f.json](<../../provenance/config-b653d96f234ef0610e8ec659da074ffab1aa0c6f17c711c2d55387efaaf7565f.json>)

- `native-natural-42-a01` 指标：`{"max_joint_velocity_utilization": 2.250684928894043, "max_tilt": 0.4291354715824127, "termination_rate": 0.0, "tracking_xy_rmse": 0.22694482301884922, "tracking_yaw_rmse": 0.18043759290054553}`
- `native-natural-42-a01` 命令调度：`[]`；训练配置覆盖：`{}`。
- `native-turn-42-a01` 指标：`{"max_joint_velocity_utilization": 1.053672981262207, "max_tilt": 0.1859009861946106, "termination_rate": 0.0, "tracking_xy_rmse": 0.10777410657399515, "tracking_yaw_rmse": 0.16217980943216442}`
- `native-turn-42-a01` 命令调度：`[{"command": [0, 0, 0], "end_step": 49, "start_step": 0}, {"command": [0, 0, 0.35], "end_step": 249, "start_step": 50}]`；训练配置覆盖：`{}`。

## 观察与限制

- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据


## 建议与待授权事项

- 按批次报告检查失败项和动作表现；复测使用新的 batch_id 与 attempt_id。
