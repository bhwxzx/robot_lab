# 评估批次 commandamp-reward-and-gait-20261213-001

任务：`RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0`；训练：`2026-12-12_22-24-22`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| native-natural-42-a01 | completed | natural-42-local，2000 / 64 / 42 | complete | [结果](<../commandamp-motion-20261213-001/raw/native-natural-42-a01/result.json>) |
| native-reversal-42-a01 | completed | forward-reverse-stop-yaw，990 / 32 / 42 | complete | [结果](<../commandamp-motion-20261213-001/raw/native-reversal-42-a01/result.json>) |
| native-turn-42-a01 | completed | archive-turn，250 / 16 / 42 | complete | [结果](<../commandamp-motion-20261213-001/raw/native-turn-42-a01/result.json>) |

## 策略与场景

- checkpoint SHA-256：`b9418c91eaa0fb3faca1c96e1c0d1dc970918252311b18956a75223cdcc76735`；runner：`OnPolicyRunnerAmp`。
- [场景来源 scenario-b39096bd67a8c84ca7398c6ab5c4e94947445aa7de196c5b386ae8f23e891f45.json](<../../provenance/scenario-b39096bd67a8c84ca7398c6ab5c4e94947445aa7de196c5b386ae8f23e891f45.json>)
- [场景来源 scenario-c44401a95c3d48157fa673c28a612439a156471370fa9b843a326ed45d6055c9.json](<../../provenance/scenario-c44401a95c3d48157fa673c28a612439a156471370fa9b843a326ed45d6055c9.json>)
- [场景来源 scenario-e45d40267acb506ef4900186edf774a0ee9f004f5827ac2c97c42904bf070e87.json](<../../provenance/scenario-e45d40267acb506ef4900186edf774a0ee9f004f5827ac2c97c42904bf070e87.json>)
- [训练上下文 context-b00ad8864182a8bbf75f84c8157b0862d1b86f2bde617128a04b48a2018b5092.json](<../../provenance/context-b00ad8864182a8bbf75f84c8157b0862d1b86f2bde617128a04b48a2018b5092.json>)
- [训练有效配置 config-66e8129ebf0c6b65e124064c1ad6adcce934eebdad2c2b71294100bd124c9db7.json](<../../provenance/config-66e8129ebf0c6b65e124064c1ad6adcce934eebdad2c2b71294100bd124c9db7.json>)

- `native-natural-42-a01` 指标：`{"max_joint_velocity_utilization": 2.0185699462890625, "max_tilt": 0.9890267848968506, "termination_rate": 1.5625e-05, "tracking_xy_rmse": 0.17962853869071543, "tracking_yaw_rmse": 0.1869530124438302}`
- `native-natural-42-a01` 命令调度：`[]`；训练配置覆盖：`{}`。
- `native-reversal-42-a01` 指标：`{"max_joint_velocity_utilization": 2.375757026672363, "max_tilt": 0.3238251507282257, "termination_rate": 0.0, "tracking_xy_rmse": 0.18540380180164323, "tracking_yaw_rmse": 0.1633316090630496}`
- `native-reversal-42-a01` 命令调度：`[{"command": [0, 0, 0], "end_step": 99, "start_step": 0}, {"command": [0.6, 0, 0], "end_step": 299, "start_step": 100}, {"command": [-0.6, 0, 0], "end_step": 499, "start_step": 300}, {"command": [0, 0, 0], "end_step": 599, "start_step": 500}, {"command": [0, 0, 0.35], "end_step": 749, "start_step": 600}, {"command": [0, 0, -0.35], "end_step": 899, "start_step": 750}, {"command": [0, 0, 0], "end_step": 989, "start_step": 900}]`；训练配置覆盖：`{}`。
- `native-turn-42-a01` 指标：`{"max_joint_velocity_utilization": 1.506608009338379, "max_tilt": 0.22005996108055115, "termination_rate": 0.0, "tracking_xy_rmse": 0.10177086628345078, "tracking_yaw_rmse": 0.1652673518332503}`
- `native-turn-42-a01` 命令调度：`[{"command": [0, 0, 0], "end_step": 49, "start_step": 0}, {"command": [0, 0, 0.35], "end_step": 249, "start_step": 50}]`；训练配置覆盖：`{}`。

## 观察与限制

- **主要结论**　该检查点能完成直行、换向和制动，低速几乎不起步。快速前进时身体上下起伏大，倒退时承重足滑移明显。现有结果不足以支持用它替换上一轮作为稳定行走基线。
- **测试范围**　使用 12 月 12 日 22:24 启动的 model_50000.pt。训练、评估源码均为 d4e3226a，策略输入 10 × 39，价值输入 10 × 48，保留速度估计器与专家相位均衡采样。完整记录见下方三张图和数据文件。三项原生测试的结果、遥测、必需信号均已校验。所有结果仅涵盖仿真。
- **训练走势**　TensorBoard 共 50,000 轮、54 个标量序列，均完整且有限。按每 5,000 轮统计，混合回报从首段 70.65 增至末段 82.12。最后两段为 81.86、82.12，增幅约 0.32%。同期 AMP 加权贡献从 4.65 增至 4.76，非法接触终止日志均值从 0.364% 降至 0.264%。末段平均回合长 998.85 步，上限为 1,000 步。
- **回报口径**　日志中的 mean_reward 等于原始任务回报。最后 5,000 轮的混合回报等于 0.3 × 257.85 + 4.76，AMP 项约占 5.8%。这一比例只表示回报构成。专家与策略的判别器平均输出约为 +0.811 与 −0.811。回放可用窗口约 96.7%，该比例不代表发放风格奖励的时间占比。
- **随机指令**　64 个环境各 2,000 步，共 128,000 个环境步。出现 126 次超时和 2 次非法接触提前终止。与 12 月 11 日 11:10 同轮次的历史评估相比，平面速度分量合计 RMSE 从 0.237 降至 0.180 m/s，机体偏航角速度 RMSE 从 0.192 降至 0.187 rad/s，垂向速度 RMS 从 0.119 升至 0.165 m/s。前后两轮的静站采样概率分别为 2% 和 10%，指令重采样由固定 10 秒改为 3–12 秒。两轮的资产、观测和奖励也有变化，随机指令均值无法单独说明相同目标下的表现。
- **关节限值**　在随机指令的 128 万个关节采样点中，474 个超过配置速度上限，其中 473 个发生于左右足关节。自然指令最高约为配置限速的 2.02 倍，定时换向最高约为 2.38 倍。观测到力矩触及上限。以上是 50 Hz 仿真采样，无法据此判断实际电机或全部物理子步的峰值。
- **固定指令**　使用两个种子 42 和 137，每个种子 18 档 × 32 个副本。关闭推扰和策略观测噪声，保留物理参数随机化。先静站 2 秒，随后给定指令 14 秒，再停车 2 秒。统计中间 14 秒的后 12 秒。1,152 条轨迹中 5 条发生过重置，其中 4 条发生在发出运动指令前，另 1 条发生在 −0.8 m/s 倒退中。速度和步态统计排除这 5 条，原始终止记录保留在 velocity-gait.json。
- **直线行走**　按机身朝向统计，+0.2、−0.2 m/s 对应的实际均速约为 +0.0003、−0.0011 m/s，127 个有效副本的时均速度绝对值均低于 0.05 m/s。上一轮相同指令约为 +0.156、−0.095 m/s。最新策略在 ±0.4 m/s 下实测 +0.252、−0.266 m/s，在 ±0.8 m/s 下实测 +0.670、−0.691 m/s。
- **双足接触**　单脚垂向力大于 5 N 记为承重。+0.4 m/s 时双脚同时承重从上一轮 18.7% 增至 80.3%。+0.8 m/s 时两脚同时低于或等于 5 N 占 11.8%，其中两脚还同时离地超过 1 cm 的帧占总帧数 4.0%。机身垂向速度 RMS 从 0.090 增至 0.260 m/s。两种子各自的单脚垂向力样本第 99 百分位取均值，由 569 增至 681 N。−0.8 m/s 时承重足接触点水平滑移速度均值为 0.172 m/s，前进同速时为 0.041 m/s。
- **转向与停车**　固定 ±0.15 rad/s 的净转向接近零，±0.35 rad/s 的净航向变化率为 +0.251、−0.269 rad/s。原生定时转向的第 0 个环境在 4 秒内转过 67.6°，目标为 80.2°。独立无推扰换向每个方向 16 个副本，+0.6 与 −0.6 m/s 互切后，以策略首次读到新指令至 0.2 秒滑动均值首次变号计，中位时间为 0.41、0.49 秒。这只衡量变号。下发零速后 3 秒净位移中位数约为 0.145、0.127 m。
- **奖励复算**　两个种子都出现相同的排序。把 +0.2 m/s 指令下近乎静止的片段，以及 +0.4 m/s 下实际均速 0.252 m/s 的迈步片段，都按目标 +0.2 m/s 离线重算。每秒已加权的平面跟踪项从 1.28 增至 1.39，其他任务项合计从 3.24 降至 3.02，AMP 项从 0.85 降至 0.42，混合回报从 5.37 降至 4.83。按目标 +0.4 m/s 复算，两组分别为 4.83 和 4.72。复算保持原有动作、状态和各自物理随机化条件，不能作为两种策略在同一初始条件下的因果对照。
- **判别器检查**　在种子 42，给定相同的 +0.4 m/s 条件，专家巡航、零速指令采到的静站、当前策略实际迈步的 AMP 加权分每秒约为 1.40、0.94、0.42。专家数据哈希与检查点记录相符。以当前模型看，静站片段获得的风格奖励高于现有步态。低速问题在稳态窗口中持续存在，单改换指令瞬间的奖励无法针对这一现象。
- **交叉验证与排除项**　使用带观测噪声的 Play 配置另测 16 档，每档 8 个环境，均无提前终止。训练和多环境评估均报告 PhysX 碰撞组复制错误。默认单环境 Play 未出现同类报错，+0.2 m/s 下仍仅测得 0.005 m/s。关闭物理复制的诊断中所有足底载荷均为零，整组排除。两次未能完成的补充采样尝试仅保留协议与日志。详见 switch-and-checks.json。
- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据

- [reward-curves.png](<../../evidence/training/reward-curves.png>)
- [motion-grid.png](<../../evidence/comparison/motion-grid.png>)
- [switch-and-reward.png](<../../evidence/comparison/switch-and-reward.png>)
- [reward-curves-500iter.csv](<../../evidence/training/reward-curves-500iter.csv>)
- [reward-windows.json](<../../evidence/training/reward-windows.json>)
- [source-identity.json](<../../evidence/training/source-identity.json>)
- [native-comparison.json](<../../evidence/comparison/native-comparison.json>)
- [velocity-gait.json](<../../evidence/comparison/velocity-gait.json>)
- [switch-and-checks.json](<../../evidence/comparison/switch-and-checks.json>)
- [matched-command-rescoring.json](<../../evidence/comparison/matched-command-rescoring.json>)
- [amp-command-scores.json](<../../evidence/comparison/amp-command-scores.json>)

## 建议与待授权事项

- 优先在相同低速指令下比较近静止和迈步的收益，检查低速跟踪奖励的区分度，并检查判别器在非零指令下对静站样本的评分。当前结果不足以把问题归因于相位删除，或支持直接提高全局 AMP 权重。
- 后续对照保持资产、指令、随机化和种子一致，逐项改动。除回报外，同时观察低速位移、双脚承重、前进垂向起伏、倒退足滑及足关节速度。未改训练代码，未启动训练。
