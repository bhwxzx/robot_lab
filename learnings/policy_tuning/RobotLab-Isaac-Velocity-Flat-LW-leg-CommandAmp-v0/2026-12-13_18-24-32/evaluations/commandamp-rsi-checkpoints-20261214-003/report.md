# 评估批次 commandamp-rsi-checkpoints-20261214-003

任务：`RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0`；训练：`2026-12-13_18-24-32`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| rsi-gait-14000-42-paced-a03 | completed | ordinary-start-speed-sweep，1990 / 1 / 42 | complete | [结果](<../../evidence/play/rsi-gait-14000-42-paced-a03/result.json>) / [日志](<../../evidence/play/rsi-gait-14000-42-paced-a03/console.log>) |
| final-solo-42-a01 | completed | ordinary-start-speed-sweep，1990 / 1 / 42 | complete | [结果](<../commandamp-rsi-final-20261214-002/raw/final-solo-42-a01/result.json>) / [日志](<../commandamp-rsi-final-20261214-002/raw/final-solo-42-a01/console.log>) |

## 策略与场景

- checkpoint SHA-256：`5900c86d18b9c71d78aaa6ef8bc008f072a019cf08efba40d4fb8e668c64e058`；runner：`OnPolicyRunnerAmp`。
- checkpoint SHA-256：`c08870866ca535bbdaac59e88445ad3fd7a8b01dea369e71ef93d5f16779c61e`；runner：`OnPolicyRunnerAmp`。
- [场景来源 scenario-4f094e610ed6b3b42d5906e9c710d13efb5c7d4934a037fe524a0c3e61123db2.json](<../../provenance/scenario-4f094e610ed6b3b42d5906e9c710d13efb5c7d4934a037fe524a0c3e61123db2.json>)
- [训练上下文 identity-rsi-14000-pre.json](<../../evidence/source/identity-rsi-14000-pre.json>)
- [训练上下文 context-72467100608667d9dc508f3b54f92bfeb899675f37f1312a5137f68994becf54.json](<../../provenance/context-72467100608667d9dc508f3b54f92bfeb899675f37f1312a5137f68994becf54.json>)
- [训练有效配置 config-131d8f85265a3db5aa14d0dfe3d5d3a89970937cabd3ccc4f7d70851e89e747d.json](<../../provenance/config-131d8f85265a3db5aa14d0dfe3d5d3a89970937cabd3ccc4f7d70851e89e747d.json>)

- `rsi-gait-14000-42-paced-a03` 指标：`{"max_joint_velocity_utilization": 1.001042366027832, "max_tilt": 0.12847666442394257, "termination_rate": 0.0, "tracking_xy_rmse": 0.19322012849863549, "tracking_yaw_rmse": 0.10286300579323912}`
- `rsi-gait-14000-42-paced-a03` 命令调度：`[{"command": [0, 0, 0], "end_step": 99, "start_step": 0}, {"command": [0.2, 0, 0], "end_step": 249, "start_step": 100}, {"command": [0.4, 0, 0], "end_step": 399, "start_step": 250}, {"command": [0.8, 0, 0], "end_step": 549, "start_step": 400}, {"command": [-0.8, 0, 0], "end_step": 699, "start_step": 550}, {"command": [0, 0, 0], "end_step": 799, "start_step": 700}, {"command": [0, 0, 0.35], "end_step": 989, "start_step": 800}, {"command": [0, 0, 0], "end_step": 1099, "start_step": 990}, {"command": [0.4, 0, 0], "end_step": 1409, "start_step": 1100}, {"command": [0.2, 0, 0], "end_step": 1634, "start_step": 1410}, {"command": [0, 0, 0], "end_step": 1709, "start_step": 1635}, {"command": [-0.4, 0, 0], "end_step": 1929, "start_step": 1710}, {"command": [0, 0, 0], "end_step": 1989, "start_step": 1930}]`；训练配置覆盖：`{"events.randomize_actuator_gains": null, "events.randomize_push_robot": null, "scene.replicate_physics": true}`。
- `final-solo-42-a01` 指标：`{"max_joint_velocity_utilization": 0.9999645233154297, "max_tilt": 0.1237063929438591, "termination_rate": 0.0, "tracking_xy_rmse": 0.19201012243518623, "tracking_yaw_rmse": 0.10152540866530034}`
- `final-solo-42-a01` 命令调度：`[{"command": [0, 0, 0], "end_step": 99, "start_step": 0}, {"command": [0.2, 0, 0], "end_step": 249, "start_step": 100}, {"command": [0.4, 0, 0], "end_step": 399, "start_step": 250}, {"command": [0.8, 0, 0], "end_step": 549, "start_step": 400}, {"command": [-0.8, 0, 0], "end_step": 699, "start_step": 550}, {"command": [0, 0, 0], "end_step": 799, "start_step": 700}, {"command": [0, 0, 0.35], "end_step": 989, "start_step": 800}, {"command": [0, 0, 0], "end_step": 1099, "start_step": 990}, {"command": [0.4, 0, 0], "end_step": 1409, "start_step": 1100}, {"command": [0.2, 0, 0], "end_step": 1634, "start_step": 1410}, {"command": [0, 0, 0], "end_step": 1709, "start_step": 1635}, {"command": [-0.4, 0, 0], "end_step": 1929, "start_step": 1710}, {"command": [0, 0, 0], "end_step": 1989, "start_step": 1930}]`；训练配置覆盖：`{"events.randomize_actuator_gains": null, "events.randomize_push_robot": null, "scene.replicate_physics": true}`。

## 观察与限制

- **总体判断**　本轮第 50,000 轮适合保留为中高速前进基线。相比本轮第 14,000 轮，速度更接近指令，低速和倒退步态仍有问题。相比上轮未启用专家随机初始化的第 50,000 轮，中高速双足交替更清楚、机身上下起伏更小，但随机指令平面误差和足关节速度峰值更高。
- **对照口径**　上表为同一训练的两个单环境检查点。另对照[本轮完整原生评估](../commandamp-rsi-final-20261214-002/report.md)和[上轮原生评估](../../../2026-12-12_22-24-22/evaluations/commandamp-motion-20261213-001/report.md)，复用已核验的历史数据。所有测试均使用普通重置。下方固定指令诊断另有两组种子，和单环境阶跃的平均窗口不同。
- **固定速度测试**　固定指令持续 14 秒，去掉最初 2 秒后统计 12 秒。关闭外部推扰和观测噪声，保留物理随机化。种子 42、137，每档每个检查点 16 个初态。本轮两个检查点每个种子各 64 个环境，质量、质心、关节增益、初始姿态和速度数组一致，均未提前重置。上轮每档保留 63 至 64 个有效样本，所选 512 个样本中有 2 个重置后整条排除。上轮初态和样本量有差异，不能把差异全部归因于 RSI。

| 指令 m/s | 上轮 50k 均速 | 本轮 14k 均速 | 本轮 50k 均速 | 本轮 50k 单支撑 | 本轮 50k 承重足滑速 m/s |
|---:|---:|---:|---:|---:|---:|
| +0.20 | 0.000 | 0.010 | 0.038 | 10.1% | 0.006 |
| +0.35 | 0.178 | 0.209 | 0.257 | 70.8% | 0.018 |
| +0.40 | 0.252 | 0.317 | 0.330 | 74.3% | 0.030 |
| +0.80 | 0.670 | 0.673 | 0.710 | 92.2% | 0.067 |
| −0.20 | -0.001 | -0.003 | -0.003 | 0.5% | 0.002 |
| −0.40 | -0.266 | -0.230 | -0.251 | 24.5% | 0.048 |
| −0.80 | -0.691 | -0.711 | -0.691 | 61.7% | 0.161 |

![不同初态下的步态对照](../../evidence/comparison/final-50000/controlled-grid.png)
- **前进**　+0.8 m/s 的 16 个配对样本中，最终策略的实测均速都比 14k 更接近指令。对比上轮 50k，+0.4 和 +0.8 m/s 的单支撑占比分别由 13.6%、28.9% 增至 74.3%、92.2%，机身高度 P95 减 P5 分别由 52、69 mm 降至 21、26 mm。将承重阈值从 5 N 调至 20 N 后，单支撑比例仍为 75.0%、92.7%。+0.8 的左右抬脚高度 P95 绝对差均值仍为 25 mm，承重足滑速从 0.041 上升至 0.067 m/s。
- **单环境动作**　种子 42，保留观测噪声，关闭外部推扰和增益随机化。两次仿真均在第 999 步正常超时，其余无重置。两次本轮测试初态和物理参数吻合，补充采样与官方遥测的动作、关节位置、根姿态、命令及重置字段逐帧一致。切换指令后首秒剔除。+0.4 均速由 0.341 升至 0.401 m/s。由 +0.4 降到 +0.2，最后一秒又降到 0.006 m/s。完整记录见[速度、足高与载荷](../../evidence/comparison/final-50000/command-sweep-final.png)。

![双足轨迹对照](../../evidence/comparison/final-50000/gait-final.png)
- **倒退与转向**　−0.8 m/s 的长期对照中，承重足滑速由本轮 14k 的 0.176 降到 0.161 m/s，但离地高度 P95 仅约 11 mm，双足相对轨迹与专家的形状相似度从 0.249 降至 0.219，上轮为 0.381。接近目标速度不能证明动作接近专家。+0.35 rad/s 原地转向时，12 秒机体系平均角速度为 0.238 rad/s，世界航向转过约 173°，目标约 241°。相似度按同指令专家轨迹的左右足相对纵向及垂向位移计算，允许调整相位和步频，仅用于描述。+0.35 m/s 没有对应的专家片段。
- **训练日志**　已核验两轮 TensorBoard 的全部 50,000 个迭代和训练结束检查点。W&B 控制台只覆盖前 47,940 轮，四项关键标量与 TensorBoard 最大差异低于 0.00007。混合回报为 0.30 × 任务回报 + 已加权风格回报。mean_reward 只记录任务回报。最终 RSI 累计占重置的 43.70%，请求回退率约 0.16%。

| 训练区间 | 任务回报 | 加权风格回报 | 混合回报 | 平面速度误差 | 转向误差 |
|---|---:|---:|---:|---:|---:|
| 上轮末 5,000 轮 | 257.85 | 4.76 | 82.12 | 0.322 | 0.226 |
| 本轮 13,000–13,999 | 250.49 | 5.09 | 80.24 | 0.375 | 0.259 |
| 本轮 29,000–29,999 | 252.84 | 5.44 | 81.29 | 0.372 | 0.247 |
| 本轮末 5,000 轮 | 253.51 | 5.45 | 81.50 | 0.371 | 0.244 |

![训练奖励曲线](../../evidence/training/reward-curves-final-50000.png)
- **低速得分**　绝对前向均速低于 0.05 m/s 记为近静止。+0.2 m/s 有 13/16 例近静止，−0.2 有 16/16 例。+0.2 的前进组只有 3 例，最后两秒仍在前进的有 2 例。对相同指令下的真实轨迹，前进组均速 0.191 m/s，近静止组 0.002 m/s，但前进组每秒混合回报低约 0.48。其中已加权任务项低 0.31，风格项低 0.17。三条前进轨迹中最高分 5.115，低于近静止组最低分 5.190。分组依据是行为，物理初态有差异，不能推断所有低速行走都会低分。
- **跟踪项复算**　当前每 20 ms 评价一次航向坐标系下的质心平面速度。前进组三条轨迹平均横向速度标准差 0.203 m/s，前向标准差 0.112 m/s。其平面速度均方误差 0.0566 中约 0.0545 来自时序波动。保持实际动作不变，仅将 std 从 0.5 降为 0.25，近静止与行走的平面跟踪得分为 0.789、0.733 分/秒，排序未变。用不重叠的 0.8 秒分段均速、保留 std 0.5，得分变为 1.282、1.426。只改变了跟踪项的排序，尚未验证新奖励下的闭环行为。

![实际低速奖励与离线重算](../../evidence/comparison/final-50000/low-speed-rewards.png)
- **随机指令与关节速度**　相同配置下 64 个环境各 2,000 步，本轮正常超时 128 次，无非法接触提前终止，上轮分别为 126 和 2。平面速度 RMSE 从 0.180 升至 0.200 m/s，转向 RMSE 从 0.187 降至 0.183 rad/s。身体垂向速度 RMS 从 0.165 降至 0.092 m/s。关节速度超限采样数从 474 降至 171，左足关节峰值却从 20.19 升至 27.39 rad/s，配置上限 10 rad/s。采样间隔 20 ms，无法给出物理子步峰值。换向测试的平面 RMSE 从 0.185 升至 0.202 m/s。
- **限制**　两轮训练和多环境仿真都有四条 PhysX 碰撞组复制错误，单环境评估没有同类报错。尚未确定对实测差异的影响。第一组补充测量首次启动时仿真器崩溃，无采样，已保留失败日志并用相同测量程序和初态设置重试。训练开始时有两个未跟踪的 RSI 运行文件没有独立启动时哈希，已核对保存配置和其余已跟踪训练差异。仅可进入受监督实物测试；未经实物验证，不代表 hardware-ready。
- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据

- [controlled-grid.png](<../../evidence/comparison/final-50000/controlled-grid.png>)
- [gait-final.png](<../../evidence/comparison/final-50000/gait-final.png>)
- [low-speed-rewards.png](<../../evidence/comparison/final-50000/low-speed-rewards.png>)
- [command-sweep-final.png](<../../evidence/comparison/final-50000/command-sweep-final.png>)
- [controlled-grid.csv](<../../evidence/comparison/final-50000/controlled-grid.csv>)
- [controlled-grid.json](<../../evidence/comparison/final-50000/controlled-grid.json>)
- [gait.json](<../../evidence/comparison/final-50000/gait.json>)
- [low-speed-reward.json](<../../evidence/comparison/final-50000/low-speed-reward.json>)
- [xy-diagnostic.json](<../../evidence/comparison/final-50000/xy-diagnostic.json>)
- [native.json](<../../evidence/comparison/final-50000/native.json>)
- [counterfactual-rewards.json](<../../evidence/comparison/final-50000/counterfactual-rewards.json>)
- [reward-curves-final-50000.png](<../../evidence/training/reward-curves-final-50000.png>)
- [reward-curves-final-50000.csv](<../../evidence/training/reward-curves-final-50000.csv>)
- [reward-windows-final-50000.json](<../../evidence/training/reward-windows-final-50000.json>)
- [manifest.json](<../commandamp-rsi-final-20261214-002/manifest.json>)
- [manifest.json](<../commandamp-rsi-gait-20261214-001/manifest.json>)
- [manifest.json](<../../../2026-12-12_22-24-22/evaluations/commandamp-motion-20261213-001/manifest.json>)
- [training-vs-evaluation-14000.json](<../../evidence/source/training-vs-evaluation-14000.json>)
- [foot-samples.npz](<../commandamp-rsi-final-20261214-002/raw/final-solo-42-a01/foot-samples.npz>)
- [protocol.json](<../commandamp-rsi-final-20261214-002/raw/final-solo-42-a01/protocol.json>)
- [gait-14000.json](<../../evidence/comparison/gait-14000.json>)
- [result.json](<../../../2026-12-12_22-24-22/evidence/paired-controls/grid-42-a03/result.json>)
- [result.json](<../../../2026-12-12_22-24-22/evidence/paired-controls/grid-137-a01/result.json>)
- [result.json](<../../evidence/paired-controls/grid-50000-42-a02/result.json>)
- [result.json](<../../evidence/paired-controls/grid-50000-137-a01/result.json>)
- [result.json](<../../evidence/paired-controls/grid-14000-42-a01/result.json>)
- [result.json](<../../evidence/paired-controls/grid-14000-137-a01/result.json>)
- [console.log](<../../evidence/paired-controls/grid-50000-42-a01/console.log>)
- [protocol.json](<../../evidence/paired-controls/grid-50000-42-a01/protocol.json>)

## 建议与待授权事项

- 保留 50k 作为中高速前进基线。后期混合回报改善有限。若目标是可靠的低速行走和倒退，优先开展新对照实验。
- 先在非零低速指令下对照当前逐帧跟踪和短时平均速度跟踪，在重置与切令处清空跨段历史，单独观察起步延时、稳态速度和滑动。保留现有 RSI 和专家相位均衡采样。暂不单独缩小 std 或全局放大 AMP。
- 在修改奖励或实物试验前，单独复核碰撞过滤、足关节速度限幅和更高频的落脚冲击。本次未改代码、未启动训练、未导出部署模型。
