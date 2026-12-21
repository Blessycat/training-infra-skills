---
name: training-kernel-hotspots
description: 读 PyTorch Kineto 的设备 kernel 轨道，按名称和流定位热点，区分调用累计耗时、区间并集和独占时间。适合定位算子开销及并发掩盖。
---

# 多流 Kernel 热点与重叠

给定单设备 Kineto Trace，先看哪些内核在窗口中独占设备执行区间。只有 CPU 标记、框架事件或 Ascend DB 时换用相应分析器。

## 直接试用

在仓库根目录运行。单独安装时，把 `S` 换成该 Skill 的目录。示例只使用合成数据。

```bash
S=skills/training-kernel-hotspots
python3 "$S/scripts/kernels.py" "$S/examples/kernels.json" --device 0
```

支持 JSON 或 gzip，必须有 `ph=X`、`cat=kernel`、`args.device`。`--window-us START END` 按 Trace 的绝对微秒选左闭右开窗口。单次、单进程导出，切勿拼接多个设备编号相同的作业。

按事件流式读取，保留匹配的区间和原事件序号。单个 JSON 项最多 32 Mi 字符。文件损坏或截断时不输出半份报告。

## 怎么分析

1. 按设备过滤、裁剪事件。分别计算每个完整内核名的累计时长与并集时长。
2. 扫描所有起止边界，只有一种名称存活时计入该名称独占，多种名称存活时只计一次共享。
3. 按独占时间排序，核对原始事件编号、流和调用次数。检查输入形状与实际调用路径后再做单算子测量。

## 交付与限制

同名并发按一个名称统计。独占表示没有其他可见内核名同时出现，不能证明 GPU 满载、是关键路径或可以全部节省。未涵盖 memcpy 和其他未采集工作。

训练主线程取数单独用 `training-input-stalls`，优化后用 `training-run-compare` 比较端到端工作量。

参考 [Profiler Trace](https://docs.pytorch.org/docs/main/profiler.html) · [ascend-computation-analysis](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/profiler/ascend-computation-analysis/SKILL.md)
