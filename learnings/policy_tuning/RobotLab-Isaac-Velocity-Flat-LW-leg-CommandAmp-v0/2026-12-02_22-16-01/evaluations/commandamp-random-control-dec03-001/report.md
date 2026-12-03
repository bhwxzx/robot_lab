# 评估批次 commandamp-random-control-dec03-001

任务：`RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0`；训练：`2026-12-02_22-16-01`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| natural-42-local-a01 | completed | natural-42-local，2000 / 64 / 42 | complete | [结果](<raw/natural-42-local-a01/result.json>) / [日志](<raw/natural-42-local-a01/console.log>) |

## 策略与场景

- checkpoint SHA-256：`5caa6645a660cf0b96657083d42d742a00af4e77a2d31984a416085fbd10f5ce`；runner：`OnPolicyRunnerAmp`。
- [场景来源 scenario-0a67fa4617bf7bdb61a221018bd08b83f812f8b36ce5483c6d7d1a5a548facf4.json](<../../provenance/scenario-0a67fa4617bf7bdb61a221018bd08b83f812f8b36ce5483c6d7d1a5a548facf4.json>)
- [训练上下文 context-f959c192675ee5800750b1472ba263dddceeab06b34f0bb6305386284607b193.json](<../../provenance/context-f959c192675ee5800750b1472ba263dddceeab06b34f0bb6305386284607b193.json>)
- [训练有效配置 config-e7a6ec5b20ea63cdb3efaa860b9ffbd1b57c38fc732dfed9c26af439a780350a.json](<../../provenance/config-e7a6ec5b20ea63cdb3efaa860b9ffbd1b57c38fc732dfed9c26af439a780350a.json>)

- `natural-42-local-a01` 指标：`{"max_joint_velocity_utilization": 3.773455810546875, "max_tilt": 0.4491764307022095, "termination_rate": 0.0, "tracking_xy_rmse": 0.29108342959738615, "tracking_yaw_rmse": 0.24702958655091362}`
- `natural-42-local-a01` 命令调度：`[]`；训练配置覆盖：`{}`。

## 观察与限制

- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据


## 建议与待授权事项

- 按批次报告检查失败项和动作表现；复测使用新的 batch_id 与 attempt_id。
