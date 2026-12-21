---
name: training-step-analysis
description: 分析 torch.profiler 或 Kineto 生成的 Chrome Trace，按训练步查看 DataLoader 取数、内核热点、多流重叠和通信覆盖。支持 JSON、JSON.GZ 与只含 CPU 事件的采集。
---

# 训练单步分析

直接分析单个采集文件或仅含一个 Trace 的目录。`S` 为本 Skill 目录。

```text
python3 "$S/scripts/analyze.py" <Trace 或目录> [--step <编号>] [--device <设备号>] [--top <数量>] [--json]
```

1. 从[统一入口](scripts/analyze.py)读取原始事件。核实进程、线程、设备、时间单位和采集范围。出现多份文件时选定对应 worker。存在多个训练线程时加 `--pid` 与 `--tid`。`ProfilerStep#` 是采集计数，不能直接等同于优化器更新号。
2. 没有步标记时报告可见事件时间范围。也可通过 `--window-us <起点> <终点>` 选择微秒窗口。跨边界事件只计交集。各流按区间并集计时，重叠时间不重复累加。
3. `host_next_us` 取同一训练线程 DataLoader 区间并集。`host_next_without_device_us` 为取数期间未记录所选设备活动的交集。这一数值可用于确定回查区间。还要对照数据线程、预取队列、I/O、同步与其他流。缺少标记时保留未知。
4. `device.hot` 按内核名称的独占时间排列。结合调用次数、并集、共享时间、事件索引和流号，区分大量小调用和长核。通信按内核名称识别，`comm_without_other_kernel_us` 仅表示未与其他内核重叠的区间。拷贝和 memset 单列，不能用这些数字预测端到端收益。
5. 报告窗口、主要区间、反例和下一步对照实验。没有设备事件时仅描述主机活动。多轮稳定窗口重复出现同一现象后再建议改动。已有 FSDP2 标记与设备关联时，进一步做逐层通信分析。

[线程取数明细](scripts/loader.py)和[设备内核全表](scripts/kernels.py)支持单独复核。原始采集应来自同一次 [PyTorch Profiler 导出](https://docs.pytorch.org/docs/stable/profiler.html)。
