# 评估批次 commandamp-training-gait-comparison-20261209-001

任务：`RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0`；训练：`2026-12-08_14-35-31`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| native-natural-42-a01 | completed | natural-42-local，2000 / 64 / 42 | complete | [结果](<../commandamp-round-compare-20261209-001/raw/native-natural-42-a01/result.json>) |
| native-turn-42-a01 | completed | archive-turn，250 / 16 / 42 | complete | [结果](<../commandamp-round-compare-20261209-001/raw/native-turn-42-a01/result.json>) |

## 策略与场景

- checkpoint SHA-256：`b40bcb61fc72c58aadee5f37067ff11f95b6ebdfea64d10d5973769846db3388`；runner：`OnPolicyRunnerAmp`。
- [场景来源 scenario-a1eefb2f2a3c95fcb0cdd8a2542d19d0530c4160708f7dad54125e45945c2029.json](<../../provenance/scenario-a1eefb2f2a3c95fcb0cdd8a2542d19d0530c4160708f7dad54125e45945c2029.json>)
- [场景来源 scenario-c381bc264eb13efc65ad209af0767ee495e2a4907c83bd3145284acb48d7c3cc.json](<../../provenance/scenario-c381bc264eb13efc65ad209af0767ee495e2a4907c83bd3145284acb48d7c3cc.json>)
- [训练上下文 context-dddfe9f8989c990cc763bfbba045fbe42f488e789eb3f6dfb2d6fb1239c015c3.json](<../../provenance/context-dddfe9f8989c990cc763bfbba045fbe42f488e789eb3f6dfb2d6fb1239c015c3.json>)
- [训练有效配置 config-a7b370e090b09862719b0be3c90cb4bc86b469a18d575db44409bdb69db55ebc.json](<../../provenance/config-a7b370e090b09862719b0be3c90cb4bc86b469a18d575db44409bdb69db55ebc.json>)

- `native-natural-42-a01` 指标：`{"max_joint_velocity_utilization": 1.7730802536010741, "max_tilt": 0.48438337445259094, "termination_rate": 0.0, "tracking_xy_rmse": 0.22051191315689928, "tracking_yaw_rmse": 0.18290295161800105}`
- `native-natural-42-a01` 命令调度：`[]`；训练配置覆盖：`{}`。
- `native-turn-42-a01` 指标：`{"max_joint_velocity_utilization": 1.0918340682983398, "max_tilt": 0.20902562141418457, "termination_rate": 0.0, "tracking_xy_rmse": 0.12419426776485923, "tracking_yaw_rmse": 0.19033377593815443}`
- `native-turn-42-a01` 命令调度：`[{"command": [0, 0, 0], "end_step": 49, "start_step": 0}, {"command": [0, 0, 0.35], "end_step": 249, "start_step": 50}]`；训练配置覆盖：`{}`。

## 观察与限制

- 本机 12 月 8 日 14:35:31 的 model_50000.pt，在混合指令速度跟踪和倒走上较好，低速前进、弱转向、左右交替支撑和机身摆动落后于本机 12 月 7 日 15:00 的策略。保留为跟踪对照，实机基线继续采用 1205-01。
- 训练启动命令由操作者确认为 bash scripts/start_command_amp.sh，无额外参数。训练提交 d3f0ea1d，快照干净，Hydra 覆盖为空。评估工作树 c22bfe52；通过训练提交的配置文件还原横向足距 std=0.35。控制周期 20 ms，最终检查点 SHA-256 为 b40bcb61fc72c58aadee5f37067ff11f95b6ebdfea64d10d5973769846db3388。
- 同机上一轮到本轮，横滚俯仰角速度惩罚 −0.2 → −0.1，平面姿态惩罚 −8 → −5，步态相位权重 3 → 2，最小横向足距惩罚 −50 → 关闭。两轮 agent.yaml 等效。速度跟踪权重 7.5 / 6、脚时长方差 −10、AMP 任务混合比例 0.30 均相同。
- 训练 TensorBoard 覆盖 50,000 轮。上轮末 5,000 轮 → 本轮 40,000–44,999 → 本轮 45,000–49,999，任务回报 214.50 → 229.22 → 229.93，混合回报 70.24 → 73.92 → 74.17，加权风格项末窗 5.89 → 5.19。平面 / 偏航训练误差末窗 0.593 / 0.328 → 0.502 / 0.306，回合长度均接近 999 步。非法接触终止占比 0.258% → 0.320%。末段趋平，仅观察到单一训练种子。按权重还原，角速度平方惩罚的基础量 0.714 → 0.811，投影重力水平分量平方和 0.00933 → 0.01090；加权扣分变小与摆动增大可以同时发生。
- Native 随机指令 64 环境 × 2,000 步，短左转 16 环境 × 250 步，种子 42，0 号环境实际指令逐帧一致，所需遥测完整。随机指令的平面 / 偏航 RMSE 在 1205-01、本机 12 月 7 日、本轮分别为 0.227 / 0.180、0.253 / 0.197、0.221 / 0.183；横滚俯仰角速度 RMS 为 0.610、0.738、0.820 rad/s。倾角 RMS 为 0.072、0.090、0.104 rad。短左转整体偏航误差 0.162、0.208、0.190 rad/s。三者随机测试均无非法接触。另一台同日 21:37 的归档模型两项随机误差 0.221 / 0.192，角速度 RMS 0.715；跨机只作补充参照。
- 固定指令 18 组 × 每组 32 环境 × 两个物理种子（42、137），每轮 1,152 条，每条 18 s；指令在 2–16 s，速度统计 4–10 s。匹配初始状态、质量、质心、刚度、阻尼及逐帧指令。窗口取两策略共同未复位轨迹，主动推扰及观测噪声关闭。非法接触上轮 3 次、本轮 0 次。+0.20 / +0.35 / +0.40 m/s 实得 0.207 / 0.338 / 0.390 → 0.150 / 0.301 / 0.361；−0.40 / −0.80 m/s 为 −0.315 / −0.671 → −0.340 / −0.687。微转 ±0.15 rad/s 的机体 z 轴角速度 +0.027 / −0.034 → −0.005 / +0.007，几乎没有按指令转动。机体角速度有别于累计世界航向。
- +0.35 m/s 直行，两轮各 64 条完整轨迹，4–16 s 足底垂直力 >5 N，时长仅取完整接触段。左右平均接触时长差的绝对值 48.3 → 66.7 ms，左右膝各自单支撑期平均力矩幅值之差 3.70 → 4.36 N·m，均在两个种子上变大。单支撑髋角幅值差 0.69° → 0.71°；左侧垂直冲量占比 50.49% → 50.87%，足距 P5 37.88 → 37.03 cm。12 s 横向漂移绝对值 0.325 → 0.273 m；两轮前进速度不同，漂移绝对值不表征左右偏向。膝力矩用当前仿真器实测的关节力矩限值还原，驱动器力矩上限为 120 N·m。
- 历史手柄输入与实际状态分开验证。5 段历史输入及新增 1208-02 输入各 32 个同初态副本，本轮 6 段推杆期速度均低于上轮，松杆后 2–3 s 横滚角速度 RMS 均高于上轮；最深左倾随片段增减。1207-03 短低速推杆实得 0.101 → 0.051 m/s，首 1.5 s 左倾峰值均值 1.22° → 1.60°。
- 核对 sim2real_test 469680d，1208-02 实机归档 ONNX SHA-256 与本机上轮完全一致。实机无扶持，前进时净左转 13.06°，松杆 0.30 s 后左倾 10.65°，松杆段又左转 16.77°，操作者主动 GetDown。相同手柄输入在仿真中上轮 / 本轮前进均速 0.182 / 0.123 m/s（实际平均指令 0.193），首 1.5 s 左倾峰值均值 1.03° / 1.13°。未注入实机状态，仿真低估了已知的上轮实机故障。本轮尚无对应实机记录。
- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据

- [source-identity.json](<../../evidence/training/source-identity.json>)
- [reward-windows.json](<../../evidence/training/reward-windows.json>)
- [reward-curves-500iter.csv](<../../evidence/training/reward-curves-500iter.csv>)
- [reward-curves.png](<../../evidence/training/reward-curves.png>)
- [native-comparison.json](<../../evidence/comparison/native-comparison.json>)
- [paired-grid.json](<../../evidence/comparison/paired-grid.json>)
- [handset-replay.json](<../../evidence/comparison/handset-replay.json>)
- [source.json](<../../evidence/feedback/1208-02/source.json>)

## 建议与待授权事项

- 建议保留 1205-01 实机基线。若后续安排受监督实测，优先复用 +0.20 / +0.35 m/s 低速直行和回零，用左右支撑时长、膝负载差、收步首 1.5 s 左倾和航向变化作判据。
