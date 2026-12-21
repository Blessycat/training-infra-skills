---
name: training-input-stalls
description: 读 PyTorch Chrome Trace，按 ProfilerStep 拆解训练线程上的 DataLoader 取数区间、跨步尾部与观测覆盖。适合排查输入等待和步时抖动。
---

# DataLoader 取数区间分析

已怀疑数据供给有问题，先从主训练线程的迭代器调用查起。只统计主机事件，不把取数区间直接解释成加速卡空闲。

## 直接试用

在仓库根目录运行。单独安装时，把 `S` 换成该 Skill 的目录。示例只使用合成数据。

```bash
S=skills/training-input-stalls
python3 "$S/scripts/loader.py" "$S/examples/input.json"
```

支持 Chrome Trace JSON 或 gzip 完整事件，时间单位微秒。多个训练线程时用 `--pid` 和 `--tid` 选择。缺少 `ProfilerStep#N` 边界时先核对采集。

按事件流式读取，保留匹配的区间和原事件序号。单个 JSON 项最多 32 Mi 字符。文件损坏或截断时不输出半份报告。

## 怎么分析

1. 只看和 ProfilerStep 相同 PID、TID 上的 `enumerate(DataLoader)` 或含 DataLoader 与 `__next__` 的区间。
2. 把跨步调用裁到每一步内，同一步的嵌套或交叠调用先取并集。只有无命中记录时保持未知。
3. 看最长取数段的原事件索引。与相同时间基准的设备轨道、预取队列、CPU 和存储指标交叉核对。

## 交付与限制

取数区间包含反序列化、同步和数据处理等时间。其他线程的读盘和设备执行可能重叠，不直接承诺可节省时长。

若取数调用较短而设备仍有长空档，对齐同一窗口的主机调度、任务提交、数据传输、同步和设备执行记录，确认空档对应的等待位置。

参考 [PyTorch profiler](https://docs.pytorch.org/docs/main/profiler.html) · [ascend-schedule-analysis](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/profiler/ascend-schedule-analysis/SKILL.md)
