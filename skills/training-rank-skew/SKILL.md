---
name: training-rank-skew
description: 在多个 Rank 的 step_trace_time.csv 中查反复出现的计算偏长或空闲异常，防止把通信等待最长的 Rank 直接判作慢卡。适用于相同角色、同一采集的连续多步。
---

# 多步快慢 Rank 排查

有的 Rank 等了很久，另一个 Rank 的通信却很快结束。把同一批 Step 摆到一起，先查谁的空闲反复偏长、谁的计算反复偏长。

## 直接试用

在仓库根目录运行。单独安装时，把 `S` 换成该 Skill 的目录。示例只使用合成数据。

```bash
S=skills/training-rank-skew
python3 "$S/scripts/skew.py" 0="$S/examples/r0.csv" 1="$S/examples/r1.csv" 2="$S/examples/r2.csv" --ranks 0,1,2 --min-extra-us 1000 --min-steps 2
```

按 `全局Rank=文件` 传入昇腾整步表。`--ranks` 明确列出同一并行角色的完整对照组，至少三卡。文件只保留同一稳定区间，排除预热和其他尝试。阈值用微秒，按基线噪声和业务要求设定。

## 怎么分析

1. 按 Step 配对，缺 Rank 的步单列。每个文件只能有一个设备。核对 Computing、Communication(Not Overlapped)、Free 之和与 Stage 加 Bubble 一致。
2. 逐步用同组其他 Rank 的中位数作参照。记录计算超出阈值的步，以及空闲超出阈值且计算和未掩盖通信都更短的步。
3. 分类型看命中次数。样例中 Rank 2 在 Step 10 和 12 空闲偏长。查主机下发、取数和同步事件的时间戳，核对是不是晚到。

## 交付与限制

给出对照范围、缺步、逐步差值和反复命中的 Rank。相同模式可能由不同原因造成。按组对照无法识别全组都慢或多数组员同时异常，Step 数字相同也不能证明是同一次更新。

先把目标 Rank、异常 Step 和邻近正常步交给 `fsdp2-profile-analysis`。有集群全量采集时可继续用 msagent 查下发 API 与算子统计。

参考 [ascend-cluster-fast-slow-rank-detector](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/profiler/ascend-cluster-fast-slow-rank-detector/SKILL.md)
