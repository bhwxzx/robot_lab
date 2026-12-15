# 评估批次 commandamp-window-final-20261215-001

任务：`RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0`；训练：`2026-12-14_13-36-18`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| window-solo-42-a01 | completed | ordinary-start-speed-sweep，1990 / 1 / 42 | complete | [结果](<raw/window-solo-42-a01/result.json>) / [日志](<raw/window-solo-42-a01/console.log>) |
| window-natural-42-a01 | completed | natural-42-local，2000 / 64 / 42 | complete | [结果](<raw/window-natural-42-a01/result.json>) / [日志](<raw/window-natural-42-a01/console.log>) |
| window-turn-42-a01 | completed | archive-turn，250 / 16 / 42 | complete | [结果](<raw/window-turn-42-a01/result.json>) / [日志](<raw/window-turn-42-a01/console.log>) |
| window-reversal-42-a01 | completed | forward-reverse-stop-yaw，990 / 32 / 42 | complete | [结果](<raw/window-reversal-42-a01/result.json>) / [日志](<raw/window-reversal-42-a01/console.log>) |

## 策略与场景

- checkpoint SHA-256：`f0066c33927b62db3cb1a70821c28e0f87e615a2f008e1e22c0e627c4ad985e7`；runner：`OnPolicyRunnerAmp`。
- [场景来源 scenario-75be5f09caa75e6399980841647b7ae14a52ec6bfa7ae09b9d92f285a4735952.json](<../../provenance/scenario-75be5f09caa75e6399980841647b7ae14a52ec6bfa7ae09b9d92f285a4735952.json>)
- [场景来源 scenario-ce8f35409a85a9ac7f449f8b48743034d601ae11c49ecd04f3f0011e510c7058.json](<../../provenance/scenario-ce8f35409a85a9ac7f449f8b48743034d601ae11c49ecd04f3f0011e510c7058.json>)
- [场景来源 scenario-d68946552db30c32d66479c81bbdb027d409a19007fa35b5e91119b96bf2e804.json](<../../provenance/scenario-d68946552db30c32d66479c81bbdb027d409a19007fa35b5e91119b96bf2e804.json>)
- [场景来源 scenario-de715d40de83729c6a5e86582b15d62c2d7b5e8f4c6bade4ade862b93fb425b8.json](<../../provenance/scenario-de715d40de83729c6a5e86582b15d62c2d7b5e8f4c6bade4ade862b93fb425b8.json>)
- [训练上下文 context-a83ec28f554a402acf42200fc596e3ce0fb73ad943e1b40ef4064906ab669909.json](<../../provenance/context-a83ec28f554a402acf42200fc596e3ce0fb73ad943e1b40ef4064906ab669909.json>)
- [训练有效配置 config-0745a91144dd2735fb167050cac17fa91619841a47432446bb1d581e95c87aa2.json](<../../provenance/config-0745a91144dd2735fb167050cac17fa91619841a47432446bb1d581e95c87aa2.json>)

- `window-solo-42-a01` 指标：`{"max_joint_velocity_utilization": 0.9857254028320312, "max_tilt": 0.1404283344745636, "termination_rate": 0.0, "tracking_xy_rmse": 0.24275084489826557, "tracking_yaw_rmse": 0.11020168865894416}`
- `window-solo-42-a01` 命令调度：`[{"command": [0, 0, 0], "end_step": 99, "start_step": 0}, {"command": [0.2, 0, 0], "end_step": 249, "start_step": 100}, {"command": [0.4, 0, 0], "end_step": 399, "start_step": 250}, {"command": [0.8, 0, 0], "end_step": 549, "start_step": 400}, {"command": [-0.8, 0, 0], "end_step": 699, "start_step": 550}, {"command": [0, 0, 0], "end_step": 799, "start_step": 700}, {"command": [0, 0, 0.35], "end_step": 989, "start_step": 800}, {"command": [0, 0, 0], "end_step": 1099, "start_step": 990}, {"command": [0.4, 0, 0], "end_step": 1409, "start_step": 1100}, {"command": [0.2, 0, 0], "end_step": 1634, "start_step": 1410}, {"command": [0, 0, 0], "end_step": 1709, "start_step": 1635}, {"command": [-0.4, 0, 0], "end_step": 1929, "start_step": 1710}, {"command": [0, 0, 0], "end_step": 1989, "start_step": 1930}]`；训练配置覆盖：`{"events.randomize_actuator_gains": null, "events.randomize_push_robot": null, "scene.replicate_physics": true}`。
- `window-natural-42-a01` 指标：`{"max_joint_velocity_utilization": 1.8897756576538085, "max_tilt": 0.4555690586566925, "termination_rate": 0.0, "tracking_xy_rmse": 0.256613288962926, "tracking_yaw_rmse": 0.21664129426605525}`
- `window-natural-42-a01` 命令调度：`[]`；训练配置覆盖：`{}`。
- `window-turn-42-a01` 指标：`{"max_joint_velocity_utilization": 1.2701491355895995, "max_tilt": 0.1835893839597702, "termination_rate": 0.0, "tracking_xy_rmse": 0.12585352148945236, "tracking_yaw_rmse": 0.1804644288272969}`
- `window-turn-42-a01` 命令调度：`[{"command": [0, 0, 0], "end_step": 49, "start_step": 0}, {"command": [0, 0, 0.35], "end_step": 249, "start_step": 50}]`；训练配置覆盖：`{}`。
- `window-reversal-42-a01` 指标：`{"max_joint_velocity_utilization": 1.11854248046875, "max_tilt": 0.266443133354187, "termination_rate": 0.0, "tracking_xy_rmse": 0.2346427076357807, "tracking_yaw_rmse": 0.18176702603623857}`
- `window-reversal-42-a01` 命令调度：`[{"command": [0, 0, 0], "end_step": 99, "start_step": 0}, {"command": [0.6, 0, 0], "end_step": 299, "start_step": 100}, {"command": [-0.6, 0, 0], "end_step": 499, "start_step": 300}, {"command": [0, 0, 0], "end_step": 599, "start_step": 500}, {"command": [0, 0, 0.35], "end_step": 749, "start_step": 600}, {"command": [0, 0, -0.35], "end_step": 899, "start_step": 750}, {"command": [0, 0, 0], "end_step": 989, "start_step": 900}]`；训练配置覆盖：`{}`。

## 观察与限制

- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据


## 建议与待授权事项

- 按批次报告检查失败项和动作表现；复测使用新的 batch_id 与 attempt_id。
