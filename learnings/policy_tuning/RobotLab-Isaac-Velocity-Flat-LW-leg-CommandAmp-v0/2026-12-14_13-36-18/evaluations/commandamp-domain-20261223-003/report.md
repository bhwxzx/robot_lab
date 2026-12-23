# 评估批次 commandamp-domain-20261223-003

任务：`RobotLab-Isaac-Velocity-Flat-LW-leg-CommandAmp-v0`；训练：`2026-12-14_13-36-18`。

本报告汇总已校验的用例；completed 表示证据发布完成，策略表现须结合指标和视频判断。

| 用例 / 尝试 | 状态 | 场景、步数 / 环境 / seed | 遥测 | 结果与视频 |
| --- | --- | --- | --- | --- |
| window-solo-42-a01 | completed | ordinary-start-speed-sweep，1990 / 1 / 42 | complete | [结果](<../commandamp-window-final-20261215-001/raw/window-solo-42-a01/result.json>) / [日志](<../commandamp-window-final-20261215-001/raw/window-solo-42-a01/console.log>) |
| window-natural-42-a01 | completed | natural-42-local，2000 / 64 / 42 | complete | [结果](<../commandamp-window-final-20261215-001/raw/window-natural-42-a01/result.json>) / [日志](<../commandamp-window-final-20261215-001/raw/window-natural-42-a01/console.log>) |
| window-turn-42-a01 | completed | archive-turn，250 / 16 / 42 | complete | [结果](<../commandamp-window-final-20261215-001/raw/window-turn-42-a01/result.json>) / [日志](<../commandamp-window-final-20261215-001/raw/window-turn-42-a01/console.log>) |
| window-reversal-42-a01 | completed | forward-reverse-stop-yaw，990 / 32 / 42 | complete | [结果](<../commandamp-window-final-20261215-001/raw/window-reversal-42-a01/result.json>) / [日志](<../commandamp-window-final-20261215-001/raw/window-reversal-42-a01/console.log>) |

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

- **优先排查左右脚的接触摩擦差。** 对 12 月 14 日终版，单独消除两脚静摩擦和动摩擦的差异，−0.80 m/s 倒退的 12 秒平均绝对航向偏差从 30.61° 降至 13.68°，平均绝对横移从 2.13 m 降至 1.12 m。只消除恢复系数差，偏航仍为 30.57°。这支持先验证足底材质采样方式，暂时保留当前奖励与质量随机化设置。

首轮 18 次测试筛查物理随机化，随后 8 次固定条件测试分解足底材质影响，合计 1,664 条仿真轨迹。第二轮复用首轮两个原设置对照，使用同一批环境做机制验证，不能视为独立新样本。训练权重始终冻结，结果描述当前策略对测试条件的敏感性。
## 1　哪项随机化最影响高速倒退

固定 12 月 14 日 `model_50000.pt`，在 −0.80 m/s 下匹配初始条件。每个处理与同一个原设置比较，下表按平均绝对航向偏差从小到大排列。每条轨迹先取绝对值再求组均值，避免左右偏转相互抵消。

![八项干预对倒退偏航和横移的影响](<../../evidence/paired-controls/domain-20261223/analysis/reverse-effects.png>)

| 处理方式 | 绝对偏航 ° | 种子 42 / 137 ° | 减小对数 | 绝对横移 m | 起点方向后退 m | 实际纵速 m/s | 支撑差 pp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原设置 | 30.61 | 41.34 / 19.87 | — | 2.13 | 7.95 | -0.716 | 6.57 |
| 接触材质固定 | 7.21 | 6.55 / 7.86 | 13/16 | 0.64 | 8.86 | -0.744 | 3.17 |
| 执行器延迟固定 10 ms | 22.75 | 31.87 / 13.63 | 13/16 | 1.62 | 8.17 | -0.718 | 6.24 |
| 左右 PD 增益取均值 | 27.81 | 36.52 / 19.10 | 10/16 | 1.95 | 8.02 | -0.716 | 6.82 |
| 其余连杆质量回标称 | 28.47 | 35.34 / 21.61 | 7/16 | 2.05 | 8.00 | -0.721 | 6.09 |
| 基座质量回标称 | 29.75 | 40.48 / 19.01 | 11/16 | 2.09 | 7.87 | -0.712 | 6.16 |
| 仅横向质心回标称 | 31.04 | 40.28 / 21.80 | 7/16 | 2.17 | 7.92 | -0.720 | 3.24 |
| 关节零位偏移清零 | 31.64 | 42.39 / 20.89 | 5/16 | 2.13 | 7.95 | -0.717 | 6.99 |
| 基座质心回标称 | 32.13 | 40.25 / 24.02 | 6/16 | 2.20 | 8.10 | -0.733 | 3.67 |

“减小对数”是 16 对中绝对航向偏差减小的数量。纵速沿当帧航向测量，实际后退距离沿稳态开始时的方向投影，理想为 9.60 m。支撑差是两脚载荷超过 5 N 的时间占比之差的绝对值，单位为百分点。

- **接触材质。** 固定机器人所有碰撞形状的材质后，平均绝对航向偏差减少 76.5%，中位数从 26.10° 降到 5.74°，最大值从 70.10° 降到 20.23°。两个种子的均值都明显降低。每次剔除任意一对重算，平均改善仍有 20.80° 至 25.43°。平均绝对横移减少约 70%，沿初始方向的后退距离增加约 0.91 m。没有通过降低行进速度来换取较小偏差。
- **执行器延迟。** 实际抽样显示腿、足、轮各自组内共用延迟，同一组的左右两侧没有独立抽取。三个组统一为 10 ms，13/16 对偏航减小，14/16 对横移减小。但 +0.80 m/s 的平均绝对航向偏差从 12.23° 增至 14.56°，+0.20 m/s 回零后两秒的机体 Z 轴角速度 RMS 均值从 0.035 升至 0.061 rad/s。统一延迟同时改变了平均时延和组间差异，无法推断哪个时延最合适。
- **左右 PD 相同。** 倒退偏航均值下降约 9.1%，10/16 对改善，平均纵速基本不变。但中位数从 26.10° 升到 26.82°，最大值仍有 71.65°。优先级低于接触材质。
- **质心与质量。** 消除横向质心偏移使支撑差从 6.57 降至 3.24 个百分点，平均偏航却仍有 31.04°。这说明仅改善左右支撑占比不足以解决倒退跑偏。其余连杆质量回标称对高速倒退的影响在两种子上相反，反而在 +0.80 m/s 前进时有 12/16 对改善，均值从 12.23° 降至 7.03°。关节零位与基座质量均未显示同等幅度的倒退改善。

## 2　不同速度、低速迈步和触地超速

![七组直行和原地转向的平均绝对航向偏差](<../../evidence/paired-controls/domain-20261223/analysis/all-commands.png>)

| 处理方式 | 7 组直行绝对偏航 ° | 均速绝对误差 m/s | 低速双脚均摆动 | 左转角度 ° | 超速采样数 | 超 1.25 倍 | 峰值倍数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原设置 | 12.49 | 0.0361 | 32/32 | 140.09 | 127 | 8 | 2.12 |
| 接触材质固定 | 4.29 | 0.0314 | 32/32 | 143.38 | 102 | 3 | 1.40 |
| 执行器延迟固定 10 ms | 11.45 | 0.0370 | 32/32 | 141.50 | 134 | 7 | 2.09 |
| 左右 PD 增益取均值 | 11.97 | 0.0370 | 32/32 | 146.26 | 114 | 13 | 2.06 |
| 其余连杆质量回标称 | 11.24 | 0.0332 | 32/32 | 144.89 | 128 | 3 | 2.05 |
| 基座质量回标称 | 12.95 | 0.0360 | 32/32 | 137.63 | 124 | 9 | 1.95 |
| 仅横向质心回标称 | 13.44 | 0.0347 | 32/32 | 140.89 | 128 | 7 | 1.84 |
| 关节零位偏移清零 | 12.94 | 0.0370 | 32/32 | 137.23 | 134 | 2 | 1.30 |
| 基座质心回标称 | 12.86 | 0.0324 | 32/32 | 152.36 | 125 | 13 | 2.08 |

首轮 9 种设置每种包含 7 × 16 条直行和 16 条左转轨迹。纵速误差按每条轨迹的平均纵速与命令之差取绝对值。低速指 ±0.20 m/s，摆动要求该脚未承重、足底间隙超过 10 mm、另一脚承重，连续至少 3 帧。超速指标使用每种设置的全部 128 × 900 × 10 个关节采样，超过配置速度限值计一个采样。同一超速过程可能有多帧。1.25 倍只用于分层，50 Hz 数据不能代表每个物理子步的峰值。

固定材质在七组直行的航向均值都有改善，超速采样从 127 降到 102 个，但左转只从 140.09° 增至 143.38°，距离目标 240.64° 仍较大。本次没有改变训练分布、指令采样、奖励或策略网络，也没有用这些结果推断实机停步扭摆的成因。

## 3　把左右脚摩擦和恢复系数分开验证

任务使用 64 组随机材质，按碰撞形状抽取。实测每个机器人有 11 个形状。逐个查询 PhysX 连杆，确认左、右脚各一个形状，索引为 7、9。原设置允许同一环境中两脚摩擦不同。以下 4 种处理使用原随机抽样，在重置后、第一次动作前只修改两个足部形状。其余形状和地面材质保持不变。

| 处理方式 | −0.80 航向偏差 ° | 种子 42 / 137 ° | 减小对数 | 绝对横移 m | −0.40 航向偏差 ° | 7 组直行 ° | 低速近静止 | 超速采样数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原设置 | 30.61 | 41.34 / 19.87 | — | 2.13 | 16.31 | 12.49 | 0/32 | 127 |
| 仅两脚摩擦系数相同 | 13.68 | 13.33 / 14.02 | 12/16 | 1.12 | 4.83 | 6.48 | 1/32 | 112 |
| 仅两脚恢复系数相同 | 30.57 | 40.95 / 20.19 | 6/16 | 2.17 | 16.41 | 12.79 | 1/32 | 121 |
| 两脚三项参数均相同 | 13.53 | 12.99 / 14.07 | 12/16 | 1.11 | 5.16 | 6.58 | 1/32 | 109 |
| 两脚完整材质互换 | 31.12 | 35.37 / 26.86 | 9/16 | 2.20 | 15.30 | 13.46 | 1/32 | 133 |
| 接触材质固定 | 7.21 | 6.55 / 7.86 | 13/16 | 0.64 | 1.24 | 4.29 | 0/32 | 102 |

![左右脚摩擦差、材质互换与偏转方向](<../../evidence/paired-controls/domain-20261223/analysis/foot-mechanism.png>)

- **摩擦差。** 分别把两脚静摩擦和动摩擦改为各自的左右平均，保留环境间差异和两个原始恢复系数。相比原设置，12/16 对的偏航和横移同时减小，另外 4 对同时增大。偏航均值下降 55.3%，中位数从 26.10° 降到 10.53°，最差一条仍为 56.47°。2、6、12 秒平均绝对偏航从 5.74°、15.38°、30.61° 变为 2.78°、7.51°、13.68°。横移下降 47.4%，平均纵速从 −0.716 变为 −0.726 m/s。静摩擦和动摩擦同时改变，无法区分二者的独立作用。
- **恢复系数差。** 只把恢复系数改为左右平均时，偏航均值为 30.57°，与 30.61° 接近。两脚三项材质参数均取左右平均时为 13.53°，接近只统一摩擦时的 13.68°。全机固定材质得到的 7.21° 还改变了绝对摩擦、环境间分布和其他形状，不能全归因于消除了左右差异。
- **交换方向。** 后退时原样本的左减右静摩擦系数差与带符号航向变化的 Spearman 秩相关系数为 -0.918，动摩擦为 -0.779。两脚三项参数整体互换后，10/16 对偏转方向反转，互换前后带符号航向的秩相关系数为 -0.759。图中虚线表示完全等幅反向。交换后绝对偏航仍有 31.12°，与原设置量级相近。左右材质差会影响方向，其他因素也会影响结果。
- **起步和峰值。** 4 个足部处理各有一条 +0.20 m/s 轨迹近静止且无有效摆动。近静止仅按稳态平均纵速绝对值低于 0.05 m/s 描述。仅摩擦相同和材质互换时是种子 42 的副本 2，另两组是种子 137 的副本 4，副本编号从 0 开始。只统一摩擦后，+0.20 m/s 的平均纵速由 0.197 变为 0.184 m/s。互换组的关节速度峰值为配置限值的 3.42 倍，位于种子 137、−0.80 m/s、副本 5、第 812 帧。此时命令已归零，右脚载荷从 0 升至 114.19 N，右足关节瞬时绝对速度约 34.23 rad/s。单个触地帧不能用于推断整段速度，也不能据此推断实机峰值。

[足部验证计划和采样程序](<../../evidence/paired-controls/domain-20261223/protocol/foot-plan.json>) · [形状和材质校验以及原始数据引用](<../../evidence/paired-controls/domain-20261223/analysis/foot-material/foot-evidence.json>) · [逐对参数和响应](<../../evidence/paired-controls/domain-20261223/analysis/foot-material/foot-pairs.csv>) · [分组汇总](<../../evidence/paired-controls/domain-20261223/analysis/foot-material/foot-summary.csv>) · [512 条补充轨迹](<../../evidence/paired-controls/domain-20261223/analysis/foot-material/foot-rows.csv>) · [补充测试超速采样](<../../evidence/paired-controls/domain-20261223/analysis/foot-material/foot-overages.csv>)

## 4　实验设置与证据复核

- **策略与代码。** 训练目录为 `2026-12-14_13-36-18`，模型 `model_50000.pt` 的 SHA-256 为 `f0066c33927b62db3cb1a70821c28e0f87e615a2f008e1e22c0e627c4ad985e7`。[原训练上下文](<../../provenance/context-a83ec28f554a402acf42200fc596e3ce0fb73ad943e1b40ef4064906ab669909.json>) 的提交为 `96e89627`，本次评估检出的 HEAD 为 `0040e05f`，保留工作区已批准的偏航奖励回退。任务配置文件与 14 日训练版本逐字节一致。两个版本的任务和算法源码在当前工作区仅相差新增、未启用的偏航窗口类。训练保留 0.8 秒线速度窗口，偏航为瞬时世界系角速度跟踪，权重 4，尺度 0.3。[训练有效配置](<../../provenance/config-0745a91144dd2735fb167050cac17fa91619841a47432446bb1d581e95c87aa2.json>) · [训练与本次评估源码差异](<../../evidence/paired-controls/domain-20261223/protocol/source.json>)。
- **对照设计。** 这是原生评估上的补充配对实验。报告上方的四个原生场景沿用封存结果，未重新执行。首轮另做 9 种设置 × 两个测试种子（42、137）× 8 组命令 × 8 个副本，共 1,152 条轨迹。各设置从同一训练检查点推理，按种子、命令和副本匹配，保留原有随机化抽样顺序。使用普通重置，关闭观测噪声、随机推力和外加力矩干扰，保持训练中的其他物理随机化。每个环境只测试一组命令，不跨命令组配对。[固定实验计划和采样程序](<../../evidence/paired-controls/domain-20261223/protocol/plan.json>)。
- **时间与坐标。** 物理步长 5 ms，控制和记录为 50 Hz。900 帧按 0 起算，先站立 2 秒，保持命令 14 秒，再归零 2 秒。命令切换在 0、100、800 帧，观测与设定值只在这三帧不同。稳态取 [200,800)，姿态与位置取第 199 到 799 帧。姿态四元数展开后计算航向，平面位移绕第 199 帧航向对齐。原地转向目标为 0.35 rad/s × 12 s，即 240.64°。机体系 Z 轴角速度和世界系 Z 轴角速度单列存储，不用前者积分代替航向。
- **处理定义。** 质心各轴独立在 ±75 mm 随机，分别测三轴回标称和仅横向回标称。基座附加质量 0–3 kg 改成 0。其余左右连杆质量倍率 0.7–1.3 改成 1，两组分别按质量重算惯量。控制器 Kp 和 Kd 的随机倍率各为 0.8–1.2，配对实验分别取左右同名关节两数的算术平均。执行器原有延迟在各组内共用，取 0、5、10、15 ms 中的一个值，固定组统一设 10 ms。材质组将机器人各碰撞形状的静摩擦、动摩擦和恢复系数由 0.3–1.6、0.3–1.2、0–0.5 的随机值固定成 0.95、0.75、0.25。关节零位组将非轮关节的 ±0.01 rad 偏移固定为 0。
- **匹配校验。** 14 日旧轨迹没有记录显式 PD 的实际增益和延迟，因此补测原设置。两个种子下，基座位置、四元数、原始动作、世界系 Z 轴角速度、足底载荷、离地间隙和速度利用率逐帧与旧轨迹相同，128 条轨迹的 73 个共同派生指标也一致。新增记录来自 `DelayedPDActuator` 内部的刚度、阻尼与位置、速度、力矩三个延迟缓冲区。所有组的原始增益和延迟抽样逐项匹配。质量实验中惯量主轴方向分量有小于 0.000002 的浮点差异，质心位置相同。关节零位实验同步改变参考姿态、动作偏移和重置初始关节角，核验相对参考角的重置扰动一致。
- **边界。** 首轮 18 次和补充 8 次采样均完成，未发生重置、超时、越界和非法接触。每次多环境启动均有 4 条 PhysX 复制报错，涉及机器人碰撞组。足地载荷与足部传感器净力在 5 N 上下的判定逐帧一致，仍不能排除其他碰撞行为受到影响。两个测试种子、一个训练种子，仅能描述这个检查点在当前仿真中的敏感性。参数组合效应、改变训练分布后的结果和实机表现都未测量。

[原始数据、日志及哈希](<../../evidence/paired-controls/domain-20261223/analysis/evidence.json>) · [各命令与种子统计](<../../evidence/paired-controls/domain-20261223/analysis/aggregate.csv>) · [逐环境指标](<../../evidence/paired-controls/domain-20261223/analysis/trajectories.csv>) · [实际执行器和物理参数](<../../evidence/paired-controls/domain-20261223/analysis/parameters.csv>) · [超速采样明细](<../../evidence/paired-controls/domain-20261223/analysis/speed-exceedances.csv>)

- 未提供用户批准的收敛判据时，不作收敛判断；缺失遥测不能按零值解释。
- 视频需经机器人持续在画面内的人工检查后才可作为动作证据。

## 相关证据

- [manifest.json](<../commandamp-window-final-20261215-001/manifest.json>)
- [manifest.json](<../commandamp-window-vs-rsi-20261215-002/manifest.json>)
- [plan.json](<../../evidence/paired-controls/domain-20261223/protocol/plan.json>)
- [foot-plan.json](<../../evidence/paired-controls/domain-20261223/protocol/foot-plan.json>)
- [source.json](<../../evidence/paired-controls/domain-20261223/protocol/source.json>)
- [evidence.json](<../../evidence/paired-controls/domain-20261223/analysis/evidence.json>)
- [foot-evidence.json](<../../evidence/paired-controls/domain-20261223/analysis/foot-material/foot-evidence.json>)
- [trajectories.csv](<../../evidence/paired-controls/domain-20261223/analysis/trajectories.csv>)
- [parameters.csv](<../../evidence/paired-controls/domain-20261223/analysis/parameters.csv>)
- [aggregate.csv](<../../evidence/paired-controls/domain-20261223/analysis/aggregate.csv>)
- [speed-exceedances.csv](<../../evidence/paired-controls/domain-20261223/analysis/speed-exceedances.csv>)
- [foot-rows.csv](<../../evidence/paired-controls/domain-20261223/analysis/foot-material/foot-rows.csv>)
- [foot-pairs.csv](<../../evidence/paired-controls/domain-20261223/analysis/foot-material/foot-pairs.csv>)
- [foot-summary.csv](<../../evidence/paired-controls/domain-20261223/analysis/foot-material/foot-summary.csv>)
- [foot-overages.csv](<../../evidence/paired-controls/domain-20261223/analysis/foot-material/foot-overages.csv>)
- [reverse-effects.png](<../../evidence/paired-controls/domain-20261223/analysis/reverse-effects.png>)
- [all-commands.png](<../../evidence/paired-controls/domain-20261223/analysis/all-commands.png>)
- [foot-mechanism.png](<../../evidence/paired-controls/domain-20261223/analysis/foot-mechanism.png>)

## 建议与待授权事项

- 建议下一次受控训练只改变左右脚摩擦的采样关联。每个环境先抽取一个共享材质，再按实测差异决定左右残差。继续保留跨环境的摩擦范围以及独立的分离摩擦压力测试，不把固定材质作为唯一训练设置。
- 用未参与排查的测试种子同时对比原分布、两脚同摩擦及分离摩擦。重点检查 ±0.20 m/s 起步与制动、−0.40 和 −0.80 m/s 偏航与横移、转向响应及足关节超速。出现低速不迈步时单列，避免静止造成偏航指标虚低。
- 时延留作独立对照，优先区分组间不同步与总时延的影响。尚无实机脚底摩擦、接触状态和各执行器时延的同步标定，不能用这些仿真差异解释实机扭摆。未改项目代码、训练、部署或提交。
