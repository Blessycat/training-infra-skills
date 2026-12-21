# Skill 目录

[training-triage](training-triage/SKILL.md) 根据任务和当前材料筛选工具。已确定分析目标时，可以直接使用下表中的 Skill。命令行支持按 `--domain` 列出或安装同一领域的工具。

通用检查从当前训练过程的输入、事件和统计单位出发。表中标明具体框架、设备或文件格式的工具，只在对应条件下使用。训练数据的检查分为样本消费、批次结构和任务特有的约束，各自可以单独执行。

## 作业启动与资源 `launch`

| Skill | 分析任务 | 输入 |
| --- | --- | --- |
| [training-preflight](training-preflight/SKILL.md) | 核对训练配置、全局批量与梯度累积，列出短训待验证项。 | 生效配置与进程数，可附实际更新记录 |
| [training-launch-audit](training-launch-audit/SKILL.md) | 核对 Slurm 资源请求与 torchrun 启动的进程数。 | 含 srun 与 torchrun 的 Slurm 脚本 |
| [training-checkpoint-audit](training-checkpoint-audit/SKILL.md) | 校验 safetensors 权重索引、文件头与分片完整性。 | safetensors 索引和同目录下的分片 |
| [training-startup-timeline](training-startup-timeline/SKILL.md) | 拆分排队时间、作业启动时间与首次更新前的资源占用。 | sacct -P，可追加首批和首次更新的时间 |

## 训练数据 `data`

| Skill | 分析任务 | 输入 |
| --- | --- | --- |
| [training-sample-audit](training-sample-audit/SKILL.md) | 按更新和统计区间核对样本消费次数、身份和分片分配。 | 单份或两份消费记录，提供样本 ID 或数量 |
| [training-batch-check](training-batch-check/SKILL.md) | 核对批次结构、输入与目标的批量维度，统计空值及有效目标。 | 每行一个批次的 JSONL、字段定义与批量轴，可选损失掩码 |
| [training-packing-check](training-packing-check/SKILL.md) | 按序列打包边界检查跨文档预测、标签移位和填充区域。 | 明确采用独立文档边界的因果语言模型输入、标签和 cu_seqlens |
| [training-rl-rollout-audit](training-rl-rollout-audit/SKILL.md) | 核对 RL 轨迹的生成、消费次数和策略版本差异。 | 带轨迹 ID、组和策略版本的生成及消费事件 |

## 数值与收敛 `correctness`

| Skill | 分析任务 | 输入 |
| --- | --- | --- |
| [training-loss-spike](training-loss-spike/SKILL.md) | 按训练阶段定位 loss 或梯度范数首次异常的观测点。 | 单次训练的标量序列或训练对比报告 |
| [training-numerics-diff](training-numerics-diff/SKILL.md) | 定位相同输入下前向、反向或更新的第一处数值偏差。 | 同一输入的前向、梯度或更新切片 JSONL |

## 故障与续训 `reliability`

| Skill | 分析任务 | 输入 |
| --- | --- | --- |
| [training-failure-triage](training-failure-triage/SKILL.md) | 按进程定位最早报错，核对退出与后续超时的顺序。 | 同一次运行的进程日志，可选时钟同步信息 |
| [training-collective-check](training-collective-check/SKILL.md) | 对齐 Flight Recorder 中同一进程组的通信序列。 | 逐 Rank 的 PyTorch Flight Recorder JSON 与组 ID |
| [training-resume-check](training-resume-check/SKILL.md) | 核对断点续训的加载状态、数据进度和下一次更新。 | 相同边界的连续与恢复运行状态摘要 |

## 性能与集群 `performance`

| Skill | 分析任务 | 输入 |
| --- | --- | --- |
| [training-input-stalls](training-input-stalls/SKILL.md) | 按训练步统计 DataLoader 取数时间及主线程覆盖范围。 | 含 ProfilerStep 与取数事件的 PyTorch Trace |
| [training-kernel-hotspots](training-kernel-hotspots/SKILL.md) | 按累计耗时、重叠和独占区间统计 Kernel 热点。 | 含 kernel 和设备号的 Chrome Trace |
| [training-memory-snapshot](training-memory-snapshot/SKILL.md) | 区分 CUDA 分配器的活跃、待释放和可复用内存。 | CUDA 分配器分段 JSON，可加第二个时点 |
| [training-rank-skew](training-rank-skew/SKILL.md) | 对照同一角色的多步耗时，识别持续的 Rank 偏斜。 | 三个以上同角色 Rank 的 step_trace_time.csv |
| [training-moe-balance](training-moe-balance/SKILL.md) | 按逻辑专家和设备核对 MoE 专家负载及丢弃量。 | 逐专家路由数、丢弃数与 EP 映射 CSV |
| [training-nccl-sweep](training-nccl-sweep/SKILL.md) | 按消息大小和执行模式比较 nccl-tests 通信带宽。 | 两次 nccl-tests v4 格式的 -J JSON |
| [fsdp2-profile-analysis](fsdp2-profile-analysis/SKILL.md) | 按 FSDP2 模块核对通信归属、计算重叠和预取时机。 | FSDP2 的设备和框架事件，或整步 CSV |

## 实验与评审 `experiments`

| Skill | 分析任务 | 输入 |
| --- | --- | --- |
| [training-run-compare](training-run-compare/SKILL.md) | 比较两轮训练的有效吞吐、显存与数值变化。 | 两轮训练日志，可加固定条件和验收目标 |
| [training-scaling](training-scaling/SKILL.md) | 核对强扩展和弱扩展效率、吞吐与单位成本。 | 各档卡数、试验编号、工作量与耗时 CSV |
| [training-goodput](training-goodput/SKILL.md) | 统计训练有效产出、排队、保存和失败重算的卡时成本。 | 含设备数、区间类别和有效样本数或 token 数的 CSV |
| [training-change-review](training-change-review/SKILL.md) | 评审训练补丁，核对当前代码版本的验证证据。 | 统一 diff，可加指定版本的测试证据清单 |

## 结果范围

工具基于提供的记录进行分析。比较多次运行时，需要确认工作量、记录粒度和时间范围。缺少直接证据的字段保留未知。各工具的 `SKILL.md` 说明了具体的适用条件和输出限制。
