# 评估批次 archive-native-20261213-001

任务：`RobotLab-Isaac-BeyondMimic-Flat-LW-leg-v0`；训练：`2026-12-12_22-34-20`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| nominal-start-20261213-a01 | completed | nominal-start，2000 / 1 / 42 | complete | [结果](<raw/nominal-start-20261213-a01/result.json>) / [日志](<raw/nominal-start-20261213-a01/console.log>) |

## 策略与场景

- checkpoint SHA-256：`465b89c68beec6bdcd028e112c51e6df1a94a964922021ec61072acf24a289c5`；runner：`OnPolicyRunner`。
- [场景来源 scenario-8626265ec0357059c22ba2f167468b1d5f0e9208bdadf3e180308cc03655c64a.json](<../../provenance/scenario-8626265ec0357059c22ba2f167468b1d5f0e9208bdadf3e180308cc03655c64a.json>)
- [训练上下文 context-060889c238dcee1c77e77655c41f48c5d8716ab1fd6ff1ac5ee3f2bac57b1372.json](<../../provenance/context-060889c238dcee1c77e77655c41f48c5d8716ab1fd6ff1ac5ee3f2bac57b1372.json>)
- [训练有效配置 config-b2ff178a1cadbe41096e5de9544376384a33e52003e3dd551861874a08b59daa.json](<../../provenance/config-b2ff178a1cadbe41096e5de9544376384a33e52003e3dd551861874a08b59daa.json>)

- `nominal-start-20261213-a01` 指标：`{"max_joint_velocity_utilization": "unavailable", "max_tilt": "unavailable", "termination_rate": "unavailable", "tracking_xy_rmse": "unavailable", "tracking_yaw_rmse": "unavailable"}`
- `nominal-start-20261213-a01` 命令调度：`[]`；训练配置覆盖：`{"evaluation.motion_ground_contacts": true, "evaluation.motion_mode": "nominal_start", "evaluation.motion_physics_window": [0, 169], "evaluation.motion_sha256": "8f5dec53148b5229b28055b8af968d18dc757e873f1a04bd423b0e8bfc6b2a6b"}`。

## 观察与限制

- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据


## 建议与待授权事项

- 按批次报告检查失败项和动作表现；复测使用新的 batch_id 与 attempt_id。
