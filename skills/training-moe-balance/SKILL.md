---
name: training-moe-balance
description: 按层、更新和专家并行组比较路由量、实际处理量、热点专家和丢弃量，分清专家倾斜与设备负载不均。
---

# MoE 专家与设备负载核对

先从路由统计回答负载如何分配。只有 AllToAllV 时间线时，需要另取同组的路由计数和专家映射。

## 直接试用

在仓库根目录运行。单独安装时，把 `S` 换成该 Skill 的目录。示例只使用合成数据。

```bash
S=skills/training-moe-balance
python3 "$S/scripts/balance.py" "$S/examples/router.csv" --experts 4 --ep 2 --tokens 100 --top-k 2
```

CSV 每行一个逻辑专家，包含 `step,layer,group,expert,ep_rank,routed,dropped`。routed 是容量限制前的分配数，dropped 是其中的丢弃数。每个专家恰归属一个 EP Rank，零负载专家也必须出现。

## 怎么分析

1. 按更新、层和通信组独立核算。用全组非填充 token 数乘 top-k 核对路由总槽位，可变 top-k 时省略两项。
2. 分别计算专家路由量、各 Rank 接受量的最大值与均值之比。相同的专家偏斜在不同布局下可能产生不同的卡间差异。
3. 核对丢弃率和真实负载后，再看同组通信的到达顺序和收发量。

## 交付与限制

不支持同一逻辑专家多副本、共享专家和跨 EP 分片的计数直接拼接。这里只描述分布，不推断硬件慢卡或保证切换调度算法的收益。

做单变量改动后，保留容量、路由和监督约定，再用 `training-run-compare` 对照吞吐及数值。

参考 [Megatron Bridge MoE 工作流](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/a89b593f49059f0ec0213fdaeac072c6b545c12d/skills/nemo-mbridge-perf-moe-optimization-workflow/SKILL.md)
