---
name: training-rank-skew
description: 对照同一角色的全局 Rank，从 Ascend Profiler 集群目录、PyTorch Trace 或多进程训练日志查找重复慢步、计算偏长和等待异常。可关联 MoE 路由统计。
---

# 跨 Rank 性能分析

先确认同一次启动、相同并行角色、同一类时间口径。`S` 为本 Skill 目录。

```text
python3 "$S/scripts/ranks.py" <采集目录或日志> [--kind ascend|trace|logs] [--ranks <以逗号分隔的全局编号>]
```

1. [多进程入口](scripts/ranks.py)按 Ascend 整步表、Kineto Trace、原始日志的顺序发现输入，可用 `--kind` 限定。Ascend 从 Rank 目录名、profiler_info 文件名或数据库编号核对进程。Trace 读取 `distributedInfo.rank` 或 Rank 文件名。日志支持合并输出和分进程文件，需有明确时间单位。torchrun 的节点内编号和本地设备号均不能代替全局 Rank。
2. 用 `--ranks` 给出实际可比进程。比较同组同一步，跳过缺失成员和不完整步，报告缺少的 Rank。不同流水线阶段、不同工作量或不同尝试必须分开。用 `--attempt` 过滤日志重启。
3. 对三个以上进程使用排除自身的中位数。`--min-extra-us` 默认 1000，`--min-steps` 默认 2，仅用于筛选，按本次作业噪声调整。两个进程只展示两者差值。Ascend 专项计算至少需要三个同角色进程，也可通过[显式映射](scripts/skew.py)传入已有的整步 CSV 文件。
4. 回查候选进程的计算、空闲、未覆盖通信及同一 collective 到达顺序。等待较长的一侧可能在等其他进程。逐步时间和区间平均时间不混用。`--json` 输出逐步差值和来源。

## MoE 负载

已有逐专家统计时用 `--expert-log <计数文件>`，可单独执行。旧版逐专家 CSV 另给 `--experts`、`--ep`，详见[计数校验](scripts/balance.py)。

没有计数时，在已授权短训的路由决策处使用[采集上下文](scripts/capture_router.py)。`with routing_log(new_path, owners=expert_to_ep_rank) as emit:` 内调用 `emit(topk_indices, step=step, layer=layer_id, group=group_id, accepted=mask)`。输入是本次完整观测的二维专家索引和可选接收掩码。采集器只写每位专家的次数，未记录的丢弃量保持未知。单源计数只说明该源的决策分布。

只有在 EP 局部编号到全局进程映射已确认、路由步与采集步一一对应时，才加 `--ep-ranks <按局部编号排列的全局编号> --aligned-steps`。专家峰均比与慢步同现是复核线索，不能直接确定因果。
