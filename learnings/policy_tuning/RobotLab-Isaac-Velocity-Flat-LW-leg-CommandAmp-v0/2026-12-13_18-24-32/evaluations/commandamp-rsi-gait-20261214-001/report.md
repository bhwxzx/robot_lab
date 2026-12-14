# 评估批次 commandamp-rsi-gait-20261214-001

任务：`RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0`；训练：`2026-12-13_18-24-32`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| rsi-gait-14000-42-paced-a03 | completed | ordinary-start-speed-sweep，1990 / 1 / 42 | complete | [结果](<../../evidence/play/rsi-gait-14000-42-paced-a03/result.json>) / [日志](<../../evidence/play/rsi-gait-14000-42-paced-a03/console.log>) |

## 策略与场景

- checkpoint SHA-256：`c08870866ca535bbdaac59e88445ad3fd7a8b01dea369e71ef93d5f16779c61e`；runner：`OnPolicyRunnerAmp`。
- [训练上下文 identity-rsi-14000-pre.json](<../../evidence/source/identity-rsi-14000-pre.json>)

- `rsi-gait-14000-42-paced-a03` 指标：`{"max_joint_velocity_utilization": 1.001042366027832, "max_tilt": 0.12847666442394257, "termination_rate": 0.0, "tracking_xy_rmse": 0.19322012849863549, "tracking_yaw_rmse": 0.10286300579323912}`
- `rsi-gait-14000-42-paced-a03` 命令调度：`[{"command": [0, 0, 0], "end_step": 99, "start_step": 0}, {"command": [0.2, 0, 0], "end_step": 249, "start_step": 100}, {"command": [0.4, 0, 0], "end_step": 399, "start_step": 250}, {"command": [0.8, 0, 0], "end_step": 549, "start_step": 400}, {"command": [-0.8, 0, 0], "end_step": 699, "start_step": 550}, {"command": [0, 0, 0], "end_step": 799, "start_step": 700}, {"command": [0, 0, 0.35], "end_step": 989, "start_step": 800}, {"command": [0, 0, 0], "end_step": 1099, "start_step": 990}, {"command": [0.4, 0, 0], "end_step": 1409, "start_step": 1100}, {"command": [0.2, 0, 0], "end_step": 1634, "start_step": 1410}, {"command": [0, 0, 0], "end_step": 1709, "start_step": 1635}, {"command": [-0.4, 0, 0], "end_step": 1929, "start_step": 1710}, {"command": [0, 0, 0], "end_step": 1989, "start_step": 1930}]`；训练配置覆盖：`{"events.randomize_actuator_gains": null, "events.randomize_push_robot": null, "scene.replicate_physics": true}`。

## 观察与限制

- **结论**　这次普通站姿测试中，+0.4 和 +0.8 m/s 已能连续交替迈步，身体上下起伏明显缩小。+0.2 m/s 仍停在原地，倒退滑动、左右不对称和落脚载荷峰值值得优先处理。建议保留这轮，先到第 20,000 轮复测，再决定是否跑满 50,000 轮。以下是单次仿真观察。
- **评估口径**　动作实测的对比箭头从 12 月 12 日无 RSI 训练的第 50,000 轮指向 12 月 13 日启用 RSI 训练的第 14,000 轮。两次均使用 GPU 单环境、种子 42、相同的前 990 步指令，均保留策略观测噪声。本次在训练任务上按 Play 设置关闭推扰和增益随机化，使用普通重置。旧测试另做了一次显式重置。训练轮次和随机初态有差异，不能单独归因于 RSI。
- **样本**　每步 20 ms，共 1,990 步，39.8 秒。略去每次切换的首秒和跨重置的区间。载荷大于 5 N 记为承重，另以 20 N 复算。起步后的前向速度取机身原点在航向坐标系的分量。评估结果通过完整性校验，遥测与补充采样的动作、位置和关节等对应列最大差值 0.0e+00。专家计划接触和轨迹净空只作参照。
- **动作对照**　[双足高度和承重](../../evidence/comparison/gait-14000.png)　[完整指令和响应](../../evidence/comparison/command-sweep-14000.png)
- +0.2 m/s　实测前向均速 +0.005 → -0.002 m/s，双脚同时承重 100% → 100%，单脚承重 0% → 0%，两脚同时不超过 5 N 的比例 0% → 0%。足底离地高度 P95 左右均值 1.9 → 1.0 mm，承重足滑速 0.012 → 0.010 m/s。
- +0.4 m/s　实测前向均速 +0.294 → +0.341 m/s，双脚同时承重 78% → 25%，单脚承重 15% → 75%，两脚同时不超过 5 N 的比例 7% → 0%。足底离地高度 P95 左右均值 19.1 → 70.5 mm，承重足滑速 0.028 → 0.018 m/s。
- +0.8 m/s　实测前向均速 +0.737 → +0.710 m/s，双脚同时承重 50% → 6%，单脚承重 32% → 94%，两脚同时不超过 5 N 的比例 18% → 0%。足底离地高度 P95 左右均值 31.5 → 97.1 mm，承重足滑速 0.051 → 0.037 m/s。
- -0.8 m/s　实测前向均速 -0.628 → -0.682 m/s，双脚同时承重 39% → 41%，单脚承重 61% → 59%，两脚同时不超过 5 N 的比例 0% → 0%。足底离地高度 P95 左右均值 20.9 → 18.9 mm，承重足滑速 0.162 → 0.218 m/s。
- 转向指令 +0.35 rad/s 持续 3.8 秒。略去首秒后机体系角速度均值 0.265 rad/s。整段世界航向累计 65.9°，目标 76.2°，净平移 0.07 m。
- **低速与降速**　直接给定 +0.2 m/s 持续 3 秒，目标位移 0.60 m，实际水平净位移约 4 mm。由 +0.4 降至 +0.2 m/s 后，首秒仍在减速，其后 3.5 秒均速 +0.001 m/s，两脚持续承重。低速问题同时出现在起步和维持阶段。
- **交替迈步**　第二次直接给 +0.4 m/s，去掉首秒后连续 5.2 秒均速 +0.361 m/s，双脚同时承重约 20%。要求一脚卸载且离地超过 1 cm、对脚承重，至少连续 3 帧，共识别 14 段左右交替抬脚，含两端截短的片段。左、右脚离地高度 P95 分别约 53、89 mm，左右仍有差异。将阈值从 5 N 提至 20 N，首次 +0.4 和 +0.8 两段的双支撑比例分别为 24%、5%。
- **对照专家**　专家在 +0.2、+0.4、+0.8 m/s 的计划双支撑分别为 30%、15%、0%。沿用旧分析方法，对齐左右足前后和高度差的相位与步频，比较 0.8 秒窗口的轨迹形状。+0.4 的相似度从 0.48 升至 0.97，+0.8 从 0.33 升至 0.97，−0.8 从 0.36 降至 0.24。该描述指标允许调整相位和节奏，不能替代载荷、对称性或稳定性检验。窗口重叠，不能作为独立试验次数。
- **垂直运动和载荷**　+0.4、+0.8 两段机身高度 P95 与 P5 之差分别从 56、72 mm 降到 15、21 mm。+0.8 单脚垂向采样峰值从约 1,455 N 升至 2,043 N。控制帧中未再观察到双脚同时卸载，但峰值和左右差异仍需以更高采样率复核。20 ms 采样不能得到完整冲击峰值。
- **倒退**　从站立直接给 −0.4 m/s，略去首秒后均速仅 −0.163 m/s，双脚同时承重约 85%。快速倒退时支撑足滑速高于上轮。反向及倒退期间第 667、1,753 步的左足关节速度绝对值分别约 10.010、10.003 rad/s，略超配置上限 10 rad/s。
- **完整性**　全程仅第 999 步正常超时，无非法接触提前终止。首个观测、切换指令和重置处，策略收到的新指令有一帧延迟。稳态窗口均避开这些帧。质量、质心、刚度与阻尼数组在新旧测试间一致，初始关节角最大差异约 0.30 rad。
- **训练回报**　[同轮次对照曲线](../../evidence/training/reward-curves-14700.png)　TensorBoard 每 100 轮分组。前 14,700 轮的任务、风格、混合回报和平面误差与 W&B 输出交叉核对，最大差异低于 0.00006。日志的 mean_reward 记录任务回报，实际混合回报为 0.30 × 任务回报 + 已加权风格回报。
- 第 14,200 至 14,699 轮，两轮按相同迭代比较。混合回报 81.03 → 80.40，已加权风格回报 4.44 → 5.19，平面速度误差 0.333 → 0.375，转向误差 0.239 → 0.257。非法接触终止率 0.39% → 0.29%。
- 第 14,950 至 15,449 轮，两轮按相同迭代比较。混合回报 80.99 → 80.40，已加权风格回报 4.44 → 5.19，平面速度误差 0.331 → 0.377，转向误差 0.238 → 0.257。非法接触终止率 0.33% → 0.41%。
- 末段平均回合长度 998.3 / 1,000 步，风格项占混合回报 6.45%。这一比例不能解释为对策略梯度的贡献。RSI 累计重置占比 43.69%，请求回退率 0.16%。左右支撑占比只说明初始化分布。
- **奖励复算**　固定控制历史与物理状态，使用各检查点自己的归一化器，在相同指令下复算。每个窗口含 10 帧，满分每秒 1.4。只表示对已记录动作的打分，不能预测改变指令后的闭环动作。第 15,000 轮在测试途中保存，仅用于复核判别器。用旧网络重建上一轮记录的单步风格回报，最大绝对误差低于 0.000001。
- 14,000 轮的判别器在目标 0.2 m/s 下，对本轮同一组片段的已加权风格分（每秒）依次为站立 1.13、低速起步段 0.98、从静止给 +0.4 m/s 的片段 0.89、从 +0.4 降至 +0.2 m/s 的片段 0.69、目标对应的专家巡航 1.38。
- 15,000 轮的判别器在目标 0.2 m/s 下，对本轮同一组片段的已加权风格分（每秒）依次为站立 1.14、低速起步段 1.03、从静止给 +0.4 m/s 的片段 0.89、从 +0.4 降至 +0.2 m/s 的片段 0.83、目标对应的专家巡航 1.38。
- **停住的收益**　目标 +0.2 m/s 时，理想静止的平面跟踪项等于满分的 85.2%，完美跟踪最多再增加约 0.22 分/秒。把本轮运动指令下的三个片段固定在相同 +0.2 目标重算，近静止约 5.50 分/秒，两个实际均速 +0.341、+0.361 m/s 的行走片段约 5.05、4.85 分/秒。平面跟踪用质心航向速度复算，并重新计算风格分。其他项沿用实测值。两段行走快于目标，这不能证明正确的 +0.2 m/s 步态一定得分更低。
- **方向差异**　−0.8 指令下，14k 判别器对本轮实际快速倒退每秒仅给 0.05 分，对零指令时的静站片段给 1.09 分，对相应专家巡航给 1.40 分。15k 判别器复算约为 0.06、0.95、1.40。当前奖励对非零指令下的静止状态仍给出较高分，直接放大整项权重可能同时强化这一现象。
- **场景差异**　两轮训练 Kit 日志都在启动时报告 GroupBase、GroupFoot、GroupWheel、GroupOthers 四组 PhysX 复制错误。单环境 GPU 复测的 Kit 日志没有同类报错。现有数据无法确定多环境碰撞过滤是否改变了步态。
- **资源与异常**　第一次 GPU 尝试影响训练吞吐，已单独终止评估。CPU 尝试出现 1,489 次重置，足底载荷全零，已排除。仅采纳限速 GPU 复测。训练中位吞吐在复测前约 67,501，复测稳定后 63,589，结束后 66,993 步/秒。第 15,236 轮时间戳回退，负吞吐只从吞吐统计中排除。
- **源码核对**　启动记录位于 d4e3226a，五个已跟踪文件的启动差异与当前 c3a672d2 相符。两份当时未跟踪的 RSI 运行代码在启动快照中仅有文件名，无法独立复原启动时的内容哈希。两轮保存的 YAML 除日志路径外，差异集中在 RSI。未停止、重启训练或修改项目代码。
- 仅可进入受监督实物测试；未经实物验证，不代表 hardware-ready。
- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据

- [reward-curves-14700.png](<../../evidence/training/reward-curves-14700.png>)
- [reward-curves-14700.csv](<../../evidence/training/reward-curves-14700.csv>)
- [reward-windows-14700.json](<../../evidence/training/reward-windows-14700.json>)
- [reward-windows-latest-14000-review.json](<../../evidence/training/reward-windows-latest-14000-review.json>)
- [summary-rsi-14000-paced-post.json](<../../evidence/training/summary-rsi-14000-paced-post.json>)
- [assessment-rsi-14000-paced-post.json](<../../evidence/training/assessment-rsi-14000-paced-post.json>)
- [gait-14000.png](<../../evidence/comparison/gait-14000.png>)
- [command-sweep-14000.png](<../../evidence/comparison/command-sweep-14000.png>)
- [gait-14000.json](<../../evidence/comparison/gait-14000.json>)
- [command-rescore-14000.json](<../../evidence/comparison/command-rescore-14000.json>)
- [overlap-14000.json](<../../evidence/health/overlap-14000.json>)
- [health-rsi-14000-observe.json](<../../evidence/health/health-rsi-14000-observe.json>)
- [health-rsi-14000-recover.json](<../../evidence/health/health-rsi-14000-recover.json>)
- [health-rsi-14000-post.json](<../../evidence/health/health-rsi-14000-post.json>)
- [health-rsi-14000-paced-post.json](<../../evidence/health/health-rsi-14000-paced-post.json>)
- [training-vs-evaluation-14000.json](<../../evidence/source/training-vs-evaluation-14000.json>)
- [effective-config-rsi-14000-pre.json](<../../evidence/source/effective-config-rsi-14000-pre.json>)
- [foot-samples.npz](<../../evidence/play/rsi-gait-14000-42-paced-a03/foot-samples.npz>)
- [protocol.json](<../../evidence/play/rsi-gait-14000-42-paced-a03/protocol.json>)
- [result.json](<../../../2026-12-12_22-24-22/evidence/paired-controls/solo-42-a01/result.json>)
- [samples.npz](<../../../2026-12-12_22-24-22/evidence/paired-controls/solo-42-a01/samples.npz>)
- [protocol.json](<../../../2026-12-12_22-24-22/evidence/paired-controls/solo-42-a01/protocol.json>)
- [console.log](<../../evidence/play/rsi-gait-14000-42-a01/console.log>)
- [result.json](<../../evidence/play/rsi-gait-14000-42-cpu-a02/result.json>)
- [console.log](<../../evidence/play/rsi-gait-14000-42-cpu-a02/console.log>)

## 建议与待授权事项

- 未设置已批准的收敛判据，自动评估为证据不足、收敛未定。按复测后的吞吐估算，从第 15,514 轮到第 20,000 轮约需 1.8 小时，至第 50,000 轮约需 14.1 小时。该估算忽略后续吞吐变化和保存等额外开销。
- 优先保留当前中高速前进成果。在第 20,000 轮沿用本次指令，复测低速起步、减速保持、倒退、左右支撑和落地载荷，再增加独立种子。如果低速出现持续交替、倒退滑速下降且前进表现保持，可继续向 50,000 轮训练。
- 如果多个种子仍在 +0.2 停住、倒退滑速没有改善，优先设计对照重训。保留 RSI，先验证低速跟踪奖励对静止与目标速度的区分度，再独立检查判别器在非零指令下对静止片段的打分。另查单环境与多环境碰撞过滤一致性。每次只变一项，保留当前基线。本次没有安排自动停训、重启或后续评测。
