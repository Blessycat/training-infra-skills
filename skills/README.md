# 按工作找 Skill

不知道先做哪一步时，用 [training-triage](training-triage/SKILL.md)。告诉它遇到的现象、手上的文件和你要做的决定。比如“昨晚 8 卡全超时，只有各 Rank 的日志，我应该先看哪一行？”

在仓库根目录可以直接试用。把 `training-rank-skew` 换成下表任意名称就能跑对应示例。

```bash
python3 scripts/toolbox.py list --domain performance
python3 scripts/toolbox.py demo training-rank-skew
python3 scripts/toolbox.py route "我想看梯度尖刺从哪一步开始" --kind metrics
```

下面按六类工作列出 23 个专项工具。加上选工具的入口，本仓共 24 个。每项可以单独安装。文件格式和示例见各自的 SKILL.md，最右侧只在对应条件满足时继续。

## 开跑与资源 `launch`

| Skill | 你可以这样问 | 准备什么 | 后续核验 |
| --- | --- | --- | --- |
| [training-preflight](training-preflight/SKILL.md) | 8 卡里有两路 TP，配置里的全局 batch 对得上吗？首批有多少标签参与训练？ | 运行配置、并行规模，可加首批和短训记录 | [确认实际启动进程和卡数](training-launch-audit/SKILL.md) |
| [training-launch-audit](training-launch-audit/SKILL.md) | 帮我看这个 sbatch 为什么申请了 16 张卡却拉起 128 个进程，只做静态检查。 | 含 srun 与 torchrun 的 Slurm 脚本 | [按实际进程数重算并行组和批量](training-preflight/SKILL.md) |
| [training-checkpoint-audit](training-checkpoint-audit/SKILL.md) | 核对这份权重索引。哪些分片没到齐，有没有索引和文件头对不上的张量？ | safetensors 索引和同目录下的分片 | [文件齐全后用一次实际更新核验恢复](training-resume-check/SKILL.md) |
| [training-startup-timeline](training-startup-timeline/SKILL.md) | 从提交到首次更新到底等在哪里？分别算排队时间和分配资源后的卡时。 | sacct -P，可追加首批和首次更新的时间 | [如果耗时集中在首批，检查数据准备](training-input-stalls/SKILL.md) |

## 样本与 RL 数据 `data`

| Skill | 你可以这样问 | 准备什么 | 后续核验 |
| --- | --- | --- | --- |
| [training-sample-audit](training-sample-audit/SKILL.md) | 查两份消费记录的第一个样本不守恒窗口，分清只有顺序变化和重复漏样本。 | 两份按更新和 DP 分片记录的样本 ID | [ID 相同但有效 token 变化时看标签](training-packing-check/SKILL.md) |
| [training-packing-check](training-packing-check/SKILL.md) | 检查打包后的样本，找出跨文档预测和 padding 上的监督。 | 样本打包后 token、标签与序列边界 | [修复边界后重新核对全局工作量](training-run-compare/SKILL.md) |
| [training-rl-rollout-audit](training-rl-rollout-audit/SKILL.md) | 重启后哪些轨迹重复消费，哪些还在途，策略版本差了几轮？ | 带轨迹 ID、组和策略版本的生成及消费事件 | [按已提交消费划定恢复边界](training-resume-check/SKILL.md) |

## 数值与收敛 `correctness`

| Skill | 你可以这样问 | 准备什么 | 后续核验 |
| --- | --- | --- | --- |
| [training-loss-spike](training-loss-spike/SKILL.md) | 检查这条梯度曲线，哪一步最先超过历史窗口，基线中有没有混入异常值？ | 单条指标 CSV 或 run-compare 输出的 JSON | [取第一个异常步及前一正常步的对齐切片](training-numerics-diff/SKILL.md) |
| [training-numerics-diff](training-numerics-diff/SKILL.md) | 核对相同样本的逐层数值，前向通过后哪一个反向梯度先出现偏差？ | 同一输入的前向、梯度或更新切片 JSONL | [回到两轮日志检查是否传播到更新](training-run-compare/SKILL.md) |

## 故障与续训 `reliability`

| Skill | 你可以这样问 | 准备什么 | 后续核验 |
| --- | --- | --- | --- |
| [training-failure-triage](training-failure-triage/SKILL.md) | 看这几份日志，最早能确认的异常在哪里？哪些 Rank 只报了后续超时？ | 同次作业各 Rank 的日志，已知时钟关系 | [先处理本地异常。只见超时时再核对集合通信](training-collective-check/SKILL.md) |
| [training-collective-check](training-collective-check/SKILL.md) | 找出这些 Rank 第一个集合通信调用不一致的序号，判断是否缺少对端。 | 逐 Rank 的 PyTorch Flight Recorder JSON 与组 ID | [按最早不一致的序号找相邻主机日志](training-failure-triage/SKILL.md) |
| [training-resume-check](training-resume-check/SKILL.md) | 比较连续训练和恢复后的下一次更新，权重加载成功是否足以确认续训正确？ | 相同边界的连续与恢复运行状态摘要 | [从恢复后的第一批开始核对样本](training-sample-audit/SKILL.md) |

## 性能与集群 `performance`

| Skill | 你可以这样问 | 准备什么 | 后续核验 |
| --- | --- | --- | --- |
| [training-input-stalls](training-input-stalls/SKILL.md) | 这个 Trace 里哪一步在主线程取下一批数据上花得最久？ | 含 ProfilerStep 与取数事件的 PyTorch Trace | [核对同一窗口的设备活动](training-kernel-hotspots/SKILL.md) |
| [training-kernel-hotspots](training-kernel-hotspots/SKILL.md) | 把 Trace 中耗时最大的设备内核列出来，扣掉其他内核同时执行的部分再排一次。 | 含 kernel 和设备号的 Chrome Trace | [把热点放回计算与通信的重叠窗口](fsdp2-profile-analysis/SKILL.md) |
| [training-memory-snapshot](training-memory-snapshot/SKILL.md) | 显存为什么还占着？把活跃分配、待释放和空闲分开，比较两次快照。 | CUDA 分配器分段 JSON，可加第二个时点 | [联系报错时点、进程和内存请求验证](training-failure-triage/SKILL.md) |
| [training-rank-skew](training-rank-skew/SKILL.md) | 几张卡里有一张通信特别短，它真是最快的吗？按相同步号看这种现象是否重复。 | 三个以上同角色 Rank 的 step_trace_time.csv | [按异常步和正常步核对设备事件和下发](fsdp2-profile-analysis/SKILL.md) |
| [training-moe-balance](training-moe-balance/SKILL.md) | 这个 MoE 层的热专家是否真的把负载压到某张卡上？ | 逐专家路由数、丢弃数与 EP 映射 CSV | [先找到负载集中的 EP Rank，再对照整步耗时](training-rank-skew/SKILL.md) |
| [training-nccl-sweep](training-nccl-sweep/SKILL.md) | 看两份 nccl-tests 结果。相同包大小的 busbw 掉了多少，结果校验有没有开？ | 两次 nccl-tests v4 格式的 -J JSON | [回到训练时间线核对真实消息和暴露时间](fsdp2-profile-analysis/SKILL.md) |
| [fsdp2-profile-analysis](fsdp2-profile-analysis/SKILL.md) | 这一层 AllGather 花了 13 ms，有几毫秒没被计算盖住？是提前发起的吗？ | 带框架标记的设备 Trace 或昇腾采集，整步可用 CSV | [用已对齐的两轮训练更新验证收益](training-run-compare/SKILL.md) |

## 实验与合入 `experiments`

| Skill | 你可以这样问 | 准备什么 | 后续核验 |
| --- | --- | --- | --- |
| [training-run-compare](training-run-compare/SKILL.md) | 步时短了两秒，两轮的有效吞吐和 loss 还能直接比吗？ | 两轮训练日志，可加固定条件和验收目标 | [若工作量不一致，查样本和监督](training-sample-audit/SKILL.md) |
| [training-scaling](training-scaling/SKILL.md) | 从 8 卡扩到 32 卡，速度涨了多少？每百万有效 token 的卡时变了吗？ | 各档卡数、试验编号、工作量与耗时 CSV | [用长训事件账单核算实际产出](training-goodput/SKILL.md) |
| [training-goodput](training-goodput/SKILL.md) | 把排队、重算和保存都算进去，这次长任务每百万有效 token 到底用了多少卡时？ | 分配卡数、有效提交与重算区间 CSV | [重算多时核实保存点和恢复策略](training-resume-check/SKILL.md) |
| [training-change-review](training-change-review/SKILL.md) | 检查这份训练改动，哪些行为有测试证据，哪些还需要在真实设备验证？ | 统一 diff，可加指定版本的测试证据清单 | [宣称提速时补同工作量的受控对照](training-run-compare/SKILL.md) |
