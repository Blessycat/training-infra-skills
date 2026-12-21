---
name: training-scaling
description: 比较多种卡数下的扩展效率、每卡吞吐和单位工作量卡时。区分固定总工作量的强扩展与固定单卡工作量的弱扩展。
---

# 强弱扩展与卡时效率

同一模型有多个规模的基准数据时，先验证工作量约定，再比较吞吐和成本。只比较同卡数的两轮训练，优先用 `training-run-compare`。

## 直接试用

在仓库根目录运行。单独安装时，把 `S` 换成该 Skill 的目录。示例只使用合成数据。

```bash
S=skills/training-scaling
python3 "$S/scripts/scaling.py" "$S/examples/sweep.csv" --mode strong --base 8
```

一行对应一个独立重复。`devices,trial,units,seconds,controls,unit` 分别是卡数、试验编号、全局有效工作量、同窗墙钟秒数、固定条件标识和计量单位。统一硬件型号、口径、精度和代码版本。

## 怎么分析

1. 按同一个验收目标选择 strong 或 weak。强扩展固定总量，弱扩展固定每卡量。
2. 每个规模按单次吞吐求中位数。扩展效率为吞吐相对基线的倍数除以卡数倍数。
3. 同时查看重复次数、最小值和最大值。每百万单位卡时用卡数乘一百万再除以每秒吞吐与 3600。

## 交付与限制

加卡后总吞吐增加不代表单位成本降低。输入只有一个重复时不报告显著性。改变配方、有效批量语义或硬件时单列结果。

扩展效率明显变化时，对比相邻规模的每进程工作量、输入等待、计算与通信耗时，并核实并行分组和设备拓扑是否改变。

参考 [MegaScale 的大规模训练实践](https://www.usenix.org/conference/nsdi24/presentation/jiang-ziheng)
