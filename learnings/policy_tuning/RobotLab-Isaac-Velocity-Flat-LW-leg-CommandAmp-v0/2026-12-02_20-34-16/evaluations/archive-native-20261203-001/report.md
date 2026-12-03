# 评估批次 archive-native-20261203-001

任务：`RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0`；训练：`2026-12-02_20-34-16`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| archive-turn-a01 | completed | archive-turn，250 / 16 / 42 | complete | [结果](<raw/archive-turn-a01/result.json>) / [日志](<raw/archive-turn-a01/console.log>) |

## 策略与场景

- checkpoint SHA-256：`81bc67d22b738b3e7a449cc55fc430edccce0132ac8fab2d19ef2748a8cf6041`；runner：`OnPolicyRunnerAmp`。
- [场景来源 scenario-cf76b80ecb04f2c8d018cfccde1bccb2d9f570dcb502ed5882fa1fc839425bae.json](<../../provenance/scenario-cf76b80ecb04f2c8d018cfccde1bccb2d9f570dcb502ed5882fa1fc839425bae.json>)
- [训练上下文 context-63c628d76de16c092760ab48111bfcc6778556376f17110fad0077a9baffef87.json](<../../provenance/context-63c628d76de16c092760ab48111bfcc6778556376f17110fad0077a9baffef87.json>)
- [训练有效配置 config-55b7a90d97313dcebefedae21ad4236b68f8d6b1924d0c0cefa78ad967793729.json](<../../provenance/config-55b7a90d97313dcebefedae21ad4236b68f8d6b1924d0c0cefa78ad967793729.json>)

- `archive-turn-a01` 指标：`{"max_joint_velocity_utilization": 0.999960994720459, "max_tilt": 0.14022259414196014, "termination_rate": 0.0, "tracking_xy_rmse": 0.11788265783788952, "tracking_yaw_rmse": 0.17288752849676683}`
- `archive-turn-a01` 命令调度：`[{"start_step": 0, "end_step": 49, "command": [0, 0, 0]}, {"start_step": 50, "end_step": 249, "command": [0, 0, 0.35]}]`；训练配置覆盖：`{}`。

## 观察与限制

- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据


## 建议与待授权事项

- 按批次报告检查失败项和动作表现；复测使用新的 batch_id 与 attempt_id。
