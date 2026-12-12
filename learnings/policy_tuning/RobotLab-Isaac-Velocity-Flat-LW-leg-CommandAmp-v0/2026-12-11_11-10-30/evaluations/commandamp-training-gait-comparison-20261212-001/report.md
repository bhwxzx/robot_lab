# 评估批次 commandamp-training-gait-comparison-20261212-001

任务：`RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0`；训练：`2026-12-11_11-10-30`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| native-natural-42-a01 | completed | natural-42-local，2000 / 64 / 42 | complete | [结果](<../commandamp-round-compare-20261212-001/raw/native-natural-42-a01/result.json>) |
| native-turn-42-a01 | completed | archive-turn，250 / 16 / 42 | complete | [结果](<../commandamp-round-compare-20261212-001/raw/native-turn-42-a01/result.json>) |

## 策略与场景

- checkpoint SHA-256：`576da9720451b97b0cfa0cd8520dfbe37dd9048b5566243ea87b5c0fa05c195a`；runner：`OnPolicyRunnerAmp`。
- [场景来源 scenario-2af06a25ea2671059db4263657f338ed8d1c8fd619b4c43e3eb4ce54af40948c.json](<../../provenance/scenario-2af06a25ea2671059db4263657f338ed8d1c8fd619b4c43e3eb4ce54af40948c.json>)
- [场景来源 scenario-68cdf38afc39ecb41ae359f0e2d1cde673f605eab6bd746fed58ca02c8cb387d.json](<../../provenance/scenario-68cdf38afc39ecb41ae359f0e2d1cde673f605eab6bd746fed58ca02c8cb387d.json>)
- [训练上下文 context-885367f817141882e258db5864030efc784950adccae2d947c080ba99eae519f.json](<../../provenance/context-885367f817141882e258db5864030efc784950adccae2d947c080ba99eae519f.json>)
- [训练有效配置 config-fd69e67d2c002a94b55552a8d8860166665cb74719c29c58a8c0e4bd01964048.json](<../../provenance/config-fd69e67d2c002a94b55552a8d8860166665cb74719c29c58a8c0e4bd01964048.json>)

- `native-natural-42-a01` 指标：`{"max_joint_velocity_utilization": 2.6468008041381834, "max_tilt": 0.49327245354652405, "termination_rate": 0.0, "tracking_xy_rmse": 0.2372724186911767, "tracking_yaw_rmse": 0.1915635823599231}`
- `native-natural-42-a01` 命令调度：`[]`；训练配置覆盖：`{}`。
- `native-turn-42-a01` 指标：`{"max_joint_velocity_utilization": 1.1066952705383302, "max_tilt": 0.16689151525497437, "termination_rate": 0.0, "tracking_xy_rmse": 0.11311848432531733, "tracking_yaw_rmse": 0.18141890542562034}`
- `native-turn-42-a01` 命令调度：`[{"command": [0, 0, 0], "end_step": 49, "start_step": 0}, {"command": [0, 0, 0.35], "end_step": 249, "start_step": 50}]`；训练配置覆盖：`{}`。

## 观察与限制

- 本机 12 月 11 日 11:10:30 训练的 model_50000.pt，SHA-256 576da9720451b97b0cfa0cd8520dfbe37dd9048b5566243ea87b5c0fa05c195a。主对照为同机 12 月 10 日 12:58:44。新策略在 −0.40 m/s 倒走时抬脚更高、左右负载更接近，但低速倒走启动不一致，前进带转向及回零左倾仍有短板。
- 训练命令已由操作者确认为 bash scripts/start_command_amp.sh，无附加参数，独立训练 50,000 轮，种子 42。训练提交 616f9418 加启动时保存的配置差异与当前 d57f8ca6 一致。上轮与本轮 agent.yaml 字节相同。两轮 env.yaml 除日志目录外仅平面速度 / 偏航跟踪奖励权重从 7.5 / 6 调至 6 / 5。足部净空权重 0.5，横向足距 std 0.15，AMP 任务混合比例 0.30。两项同调，每轮一个训练种子。
- TensorBoard 每 500 轮取均值。上轮末 5,000 轮 → 本轮 40,000–44,999 → 本轮 45,000–49,999，任务回报 218.80 → 173.56 → 174.05，混合回报 70.59 → 58.63 → 58.73，风格项 4.95 → 6.56 → 6.51。末尾两个窗口水平接近，回合长度约 999。任务权重改变影响总回报；平面跟踪项除以权重后 0.810 → 0.714，偏航项 0.773 → 0.748。训练平面误差 0.425 → 0.558，偏航 0.296 → 0.317。净空贡献 0.124 → 0.206，步态相位 −1.160 → −0.909，时长方差 −0.380 → −0.441，脚滑 −0.0194 → −0.0163。
- Native 随机指令 64 环境各 2,000 步，短左转 16 环境，先站 1 秒再给 +0.35 rad/s 4 秒。种子 42，场景合同和 0 号环境逐帧指令一致，必需遥测完整。异机 12 月 9 日 22:36 的记录用已归档的报告、结果及遥测哈希核对，仅供参考。

| 指标 | 1205-01 | 12 月 9 日本机 | 12 月 10 日 | 本轮 | 12 月 9 日异机 |
|---|---:|---:|---:|---:|---:|
| 平面速度 RMSE m/s |0.227|0.183|0.197|0.237|0.257|
| 偏航 RMSE rad/s |0.180|0.167|0.175|0.192|0.219|
| 横滚俯仰角速度 RMS rad/s |0.610|0.565|0.581|0.552|0.542|
| 竖向加速度 RMS m/s² |2.43|3.36|3.21|2.32|2.18|
| 短左转偏航 RMSE rad/s |0.162|0.155|0.157|0.181|0.182|

两轮随机测试非法接触均为零；足关节速度越限采样 491 → 339，峰值从额定速度的 1.97 升至 2.65 倍。
- 固定指令每轮 18 组 × 32 环境 × 两物理种子 42、137，共 1,152 条 18 秒轨迹。指令在 2–16 s，速度取 4–10 s，接触、横漂取 4–16 s。按初态、质量、质心、刚度、阻尼及指令配对，关闭主动推扰与观测噪声。窗口采用共同存活轨迹。本轮一次非法接触发生在初始 0.60 s 的零指令阶段，上一轮无复位。

| 指令 | 上轮实得 | 本轮实得 |
|---|---:|---:|
| 前进 +0.20 / +0.35 / +0.80 m/s |0.159 / 0.304 / 0.738|0.156 / 0.289 / 0.702|
| 后退 −0.20 / −0.40 / −0.80 m/s |−0.085 / −0.297 / −0.674|−0.096 / −0.326 / −0.660|
| 原地 ±0.35 rad/s |+0.257 / −0.274|+0.279 / −0.284|
| 前进 0.40 m/s 叠加 ±0.35 rad/s |+0.294 / −0.293|+0.223 / −0.240|

表中转速为机体 z 轴角速度。原地左转 4–16 s 的累计世界航向均值 186.2° → 201.4°，指令积分 240.6°；原地 ±0.15 rad/s 两轮均几乎无响应。
- 足底碰撞几何补测采用种子 42、每组 32 副本，足部载荷 ≤5 N 连续至少 3 帧、两端有触地，按左右均有完整摆动的副本求离地峰值均值。+0.35 m/s 前进 9.10 → 9.24 cm，−0.40 m/s 后退 6.73 → 11.02 cm，两组均为 32/32。−0.20 m/s 下有完整双侧摆动的副本从 31 降至 15，17 个副本完全没有完整卸载段。两种子固定测试中，双支撑超过观察窗 95% 的轨迹由 1/64 增至 22/64。低速均值掩盖了起步差异。
- 左右承重按 5 N 接触判定。+0.35 m/s 时左脚垂直冲量占比 51.21% → 51.07%；单支撑髋角幅值差 0.73° → 0.61°，膝力矩幅值差 2.92 → 3.42 N·m，差值 95% 区间 +0.05 至 +0.96。接触时长差 59.8 → 66.5 ms，差值区间 −3.4 至 +16.8 ms。−0.40 m/s 后退时双支撑占比从 37.3% 降到 13.4%，膝力矩差 4.90 → 2.92 N·m，差值区间 −2.75 至 −1.24，接触时长差 69.5 → 46.4 ms。区间由两个固定物理种子内 5,000 次配对重采样得到，仅适用于本批样本。
- 固定指令回零首 1.5 秒，逐轨迹最深左倾再平均。+0.20 m/s 直行后 1.29° → 2.15°，配对增量区间 +0.53° 至 +1.19°；+0.35 m/s 后 2.55° → 2.85°，区间跨零；−0.40 m/s 后 2.07° → 3.91°，增量区间 +1.36° 至 +2.34°，峰值 P95 从 4.22° 升至 7.43°。
- 六段手柄指令来自历史实机数据，每段每策略 32 个匹配副本。前速统计正向推杆帧，松杆左倾取最初 1.5 秒内的峰值，后段横滚角速度取 2–3 秒。

| 输入 | 平均前进指令 m/s | 实得前速 m/s | 松杆左倾 ° | 后段横滚 RMS rad/s | 本轮复位条数 |
|---|---:|---:|---:|---:|---:|
| 1205-01-F1 | 0.313 | 0.258 → 0.243 | 1.25 → 1.49 | 0.009 → 0.019 | 0 |
| 1205-01-F2 | 0.345 | 0.291 → 0.278 | 2.72 → 2.27 | 0.007 → 0.015 | 0 |
| 1207-01 | 0.347 | 0.306 → 0.285 | 0.76 → 1.05 | 0.012 → 0.013 | 0 |
| 1207-02 | 0.175 | 0.106 → 0.078 | 0.66 → 0.44 | 0.008 → 0.008 | 0 |
| 1207-03 | 0.132 | 0.032 → 0.017 | 0.86 → 0.46 | 0.009 → 0.009 | 0 |
| 1208-02 | 0.193 | 0.123 → 0.128 | 0.74 → 1.12 | 0.011 → 0.018 | 0 |

sim2real_test 远端为 469680d，1208-02 实测对应历史 12 月 7 日 15:00 策略。回放只重现手柄信号，本轮尚无匹配实机记录。
- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据

- [source-identity.json](<../../evidence/training/source-identity.json>)
- [reward-windows.json](<../../evidence/training/reward-windows.json>)
- [reward-curves-500iter.csv](<../../evidence/training/reward-curves-500iter.csv>)
- [reward-curves.png](<../../evidence/training/reward-curves.png>)
- [native-comparison.json](<../../evidence/comparison/native-comparison.json>)
- [paired-grid.json](<../../evidence/comparison/paired-grid.json>)
- [sole-clearance.json](<../../evidence/comparison/sole-clearance.json>)
- [swing-coverage.json](<../../evidence/comparison/swing-coverage.json>)
- [speed-distribution.json](<../../evidence/comparison/speed-distribution.json>)
- [direction-and-stop.json](<../../evidence/comparison/direction-and-stop.json>)
- [stop-peak.json](<../../evidence/comparison/stop-peak.json>)
- [forward-reverse.png](<../../evidence/comparison/forward-reverse.png>)
- [handset-replay.json](<../../evidence/comparison/handset-replay.json>)

## 建议与待授权事项

- 以 12 月 10 日为综合对照，1205-01 为实机基线。本轮可研究中速倒走与竖向振动。后续重点核对 −0.20 m/s 起步成功率和 −0.40 m/s 松杆左倾。
