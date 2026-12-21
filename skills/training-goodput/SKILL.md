---
name: training-goodput
description: 核对整轮训练的有效更新、失败重算、保存恢复和排队开销，按实际卡数分段累计卡时。用于解释稳态变快但交付仍然很慢。
---

# 长训练有效产出与重算成本

训练反复重启、扩缩容或保存变慢时，单看稳态步时会漏掉大量开销。先整理互斥的资源占用区间。

## 直接试用

在仓库根目录运行。单独安装时，把 `S` 换成该 Skill 的目录。示例只使用合成数据。

```bash
S=skills/training-goodput
python3 "$S/scripts/goodput.py" "$S/examples/segments.csv"
```

时间相对同一个起点，区间左闭右开。`kind` 可为 queue、startup、committed、replay、checkpoint、restore、idle。`tokens` 只在 committed 和 replay 中记录。完整账单需无重叠并无缺段。

## 怎么分析

1. 根据最后保留的更新序列把作废工作归到 replay。重试后真正生效的一次计作 committed，不能重复计功。
2. 把卡数变化处切开，各段按占用卡数乘秒数计费。排队不占卡但计入交付历时。
3. 异步保存和训练重叠时，只把阻塞进度的部分切成 checkpoint，不能叠加计算。

## 交付与限制

只适合单个资源占用时间轴。输出包括有用更新卡时占比、重算量和整轮有效 token/s。若区间有空洞，已知卡时仅作已记录部分统计，撤回整轮指标。不会自动从日志猜测丢弃的更新。

中断边界可先用 `training-resume-check` 和 `training-sample-audit` 确认，随后比对不同规模的 `training-scaling`。

参考 [大规模训练中断与恢复](https://arxiv.org/html/2407.21783v3)
