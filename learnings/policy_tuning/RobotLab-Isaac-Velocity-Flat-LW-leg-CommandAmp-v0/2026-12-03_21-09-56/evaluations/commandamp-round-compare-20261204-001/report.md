# 评估批次 commandamp-round-compare-20261204-001

任务：`RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0`；训练：`2026-12-03_21-09-56`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| native-natural-42-a01 | completed | natural-42-local，2000 / 64 / 42 | complete | [结果](<raw/native-natural-42-a01/result.json>) / [日志](<raw/native-natural-42-a01/console.log>) |
| native-turn-42-a01 | completed | archive-turn，250 / 16 / 42 | complete | [结果](<raw/native-turn-42-a01/result.json>) / [日志](<raw/native-turn-42-a01/console.log>) |

## 策略与场景

- checkpoint SHA-256：`1fafc911c7136691dd7d281cd087fe68192f0727cfa5f47486c5120ac797d18d`；runner：`OnPolicyRunnerAmp`。
- [场景来源 scenario-0e7b0a33a46d6af6558274ceaef282c524459e759462df8607f63727f13a529c.json](<../../provenance/scenario-0e7b0a33a46d6af6558274ceaef282c524459e759462df8607f63727f13a529c.json>)
- [场景来源 scenario-230534c8bf2c96fd6c92824414fdeebd0d532d57cfdfb75fa7799ac6089059fc.json](<../../provenance/scenario-230534c8bf2c96fd6c92824414fdeebd0d532d57cfdfb75fa7799ac6089059fc.json>)
- [训练上下文 context-da197d36c8054b85a1be95cf7890ebb7bfab6f6a628d03bdf56aa6564b389708.json](<../../provenance/context-da197d36c8054b85a1be95cf7890ebb7bfab6f6a628d03bdf56aa6564b389708.json>)
- [训练有效配置 config-c60a91288155db51fdcc69380d584a1321c68fdd7c514ef63a82144dc955ef07.json](<../../provenance/config-c60a91288155db51fdcc69380d584a1321c68fdd7c514ef63a82144dc955ef07.json>)

- `native-natural-42-a01` 指标：`{"max_joint_velocity_utilization": 2.1131008148193358, "max_tilt": 0.8854714035987854, "termination_rate": 0.0, "tracking_xy_rmse": 0.2702839339818362, "tracking_yaw_rmse": 0.2178595519054366}`
- `native-natural-42-a01` 命令调度：`[]`；训练配置覆盖：`{}`。
- `native-turn-42-a01` 指标：`{"max_joint_velocity_utilization": 1.0282781600952149, "max_tilt": 0.17490629851818085, "termination_rate": 0.0, "tracking_xy_rmse": 0.138283975888853, "tracking_yaw_rmse": 0.18138791175284166}`
- `native-turn-42-a01` 命令调度：`[{"command": [0, 0, 0], "end_step": 49, "start_step": 0}, {"command": [0, 0, 0.35], "end_step": 249, "start_step": 50}]`；训练配置覆盖：`{}`。

## 观察与限制

- 12 月 3 日 21:09 这版在 0.35 m/s 前进和中等幅度原地转向上优于本机 12 月 2 日 20:34 版。随机指令跟踪退步，弱转向仍常接近静止；行走高频横滚与上版接近。根据当前结果，按转向、平面跟踪和站稳三个目标分别选用对照。
- 训练来源已由操作者确认为 bash scripts/start_command_amp.sh，无附加参数。实际起点为 989f0adc 加一份未提交的配置差异；训练记录中的差异逐字等于 989f0adc 至本机评估提交 27a83363 的唯一变更。末次权重 SHA-256 为 1fafc911c7136691dd7d281cd087fe68192f0727cfa5f47486c5120ac797d18d。训练和主对照的策略网络、估计器、PPO/AMP、指令、域随机化配置一致。训练种子均为 42。
- 三个版本按本机 12 月 2 日 20:34、另一台机器 12 月 2 日 22:16、最新 12 月 3 日 21:09 排列。步态奖励权重依次为 1、2、2，摆动足净空为关、1、关，横滚与俯仰角速度平方和权重为 −0.1、−0.1、−0.2，足距指数 std 为 0.15、0.15、0.35。每次训练有多项改动，不能单独归因。
- 最新 TensorBoard 有 0–49,999 轮连续有限标量，控制台计数为 4,915,200,000 个环境步。任务回报按前 1,000、40,000–44,999、45,000–49,999 轮平均依次为 79.90、147.90、148.42。末 5,000 轮三个版本的任务回报为 162.65、154.90、148.42，混合回报为 54.93、54.56、52.06。混合回报包含 0.3 倍任务回报和本轮判别器的加权风格分。奖励定义随配置改变。最新平均回合 998.40/1000 步，训练末段增益较小。单个训练种子与当前证据不足以确认收敛。
- 两组独立仿真种子 42、137。每个固定指令每种子 32 个环境，18 组共 1,152 条 18 s 轨迹。前 2 s 站立、随后 14 s 给指令、末 2 s 松杆。按固定测量协议保留材质、质量、质心、执行器等随机化，并关闭外力、观测扰动。本机两版两个种子的七组初始位姿/速度/物理属性逐项哈希一致。固定速度取 4–10 s，yaw 取相同窗口的世界航向角变化率，12 s 走偏取 4–16 s。跨主机策略引用按原始校验表验证的封存测量，未在本机加载该版训练权重。
- 按上述三个版本排序，+0.35 m/s 前进实测 0.280、0.304、0.305 m/s。−0.20 m/s 后退实测 −0.071、−0.161、−0.071 m/s。±0.35 rad/s 指令的左右转实测分别为 +0.275/−0.294、+0.129/−0.133、+0.302/−0.326 rad/s；最新 ±0.15 只有 +0.005/−0.006。−0.80 m/s 倒走时 12 s 侧偏 P90 依次为 2.53、4.04、2.53 m，航向误差 P90 约 37.0°、61.2°、32.8°。最新在同一工况至少一侧髋内收超过 8° 的稳态帧占 9.4%，两个对照分别为 2.1% 和 4.0%。
- 保留默认观测噪声、指令采样与外部扰动。64 个环境各 2,000 步，两轮本机测试的全部 128,000 个逐帧指令及初态相同。三个版本的平面速度向量 RMSE 为 0.323、0.411、0.381 m/s，yaw RMSE 为 0.193、0.231、0.200 rad/s。本机横向 RMSE 从 0.260 升至 0.317 m/s。两版本机随机测试各有 128 次正常到时重置，非法接触为零。固定工况两版本机各有 1 次非法接触。最新固定工况的右踝单帧峰值 33.87 rad/s，执行器配置标称速度为 10 rad/s。单帧物理关节速度属于仿真量。
- 取 12 月 3 日实机遥控记录的 1,912 帧（38.24 s、50 Hz），在两个检查点上分别闭环回放，2 个种子各 32 台，共 64 对。完整行走段只输入前进指令，峰值 0.350 m/s。保留各自独立的传感器、位姿、动作和估计器。两版初态一致，重置后的第一帧沿用同种子的初始化观测，随后策略所见指令均滞后输入一个 20 ms 控制步。两版均无终止。
- 回放指令达到 0.25 m/s 的行走帧，本机旧版至最新横滚角速度 RMS 从 0.400 到 0.385 rad/s，俯仰从 0.352 到 0.348 rad/s。两段前进的 5–12 Hz 横滚 RMS 旧版为 0.229/0.248，最新为 0.231/0.249 rad/s；相同窗口的旧版真实机器人为 0.593/0.536 rad/s。总体角速度稍降，高频横滚仍在，且旧版实机振幅更大。
- 第一次松杆零指令持续 15.38 s。两个版本各记录到 70 次满足足载荷和位移定义的落步。最后 5 s 两版的 64 个环境都没有检出此类落步，平均平面残速从 0.0009 升至 0.0018 m/s。新版站稳后纵向估计误差绝对值 P99 从 0.033 降至 0.028 m/s。松杆全段俯仰峰峰值的 P90 为 4.21°、4.26°。本测试没有复现旧版实机静止后再抖动的现象，也无法判断估计突变是否为实机原因。检出落步要求足端垂向力不超过 5 N 持续至少 60 ms、前后两帧承重且水平移动至少 2 cm。
- 训练回报、固定指令和遥控回放的原始轨迹、计算方法、输入、图表及 SHA-256 见证据索引。固定工况的 20:34 版横滚和俯仰角速度取自另一台机器用相同旧策略所做的重复测量。遥控回放两版都使用本机原始训练权重和同一场景。首次补充测试进程在仿真器启动时退出，改用标准输入按原方案重跑通过；失败日志已保留。
- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据

- [reward-curves.png](<../../evidence/training/reward-curves.png>)
- [command-response.png](<../../evidence/comparison/command-response.png>)
- [stop-recovery.png](<../../evidence/handset-replay/stop-recovery.png>)
- [reward-windows.json](<../../evidence/training/reward-windows.json>)
- [reward-curves-500iter.csv](<../../evidence/training/reward-curves-500iter.csv>)
- [fixed-commands.csv](<../../evidence/comparison/fixed-commands.csv>)
- [native-comparison.json](<../../evidence/comparison/native-comparison.json>)
- [phase-metrics.csv](<../../evidence/handset-replay/phase-metrics.csv>)
- [phase-metrics.json](<../../evidence/handset-replay/phase-metrics.json>)
- [gyro-spectrum.json](<../../evidence/handset-replay/gyro-spectrum.json>)
- [training-origin-and-baselines.json](<../../evidence/source/training-origin-and-baselines.json>)
- [evidence-register.json](<../../evidence/evidence-register.json>)

## 建议与待授权事项

- 如需确定能否替换实机基线，优先在相同地面、同一输入下对比 0.35 m/s 前进后的长时间松杆，记录 IMU、足端接触、关节目标/反馈及速度估计，并核对真实加载的模型哈希。
