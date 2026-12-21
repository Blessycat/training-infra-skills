---
name: training-memory-analysis
description: 读取 PyTorch CUDA 原生分配器快照、gzip、JSON 或 OOM 日志，定位分配栈、等待释放、历史峰值、显存增量及失败请求。
---

# 训练显存分析

先确定 OOM 所在 Rank、步骤、设备和阶段。`S` 为本 Skill 目录。可直接读取 `torch.cuda.memory._dump_snapshot` 的结果，不需要转换。

```text
python3 "$S/scripts/inspect_memory.py" <快照、目录或日志> [--device <设备号>] [--after <第二份快照>] [--log <原始日志>] [--json]
```

1. [显存入口](scripts/inspect_memory.py)接受纯数据 pickle、JSON、gzip 与 CUDA OOM 日志。单个目录包括多份快照时按时间指定文件。多设备时选择进程可见的设备编号。只读可信材料，纯数据解析器拒绝对象构造和外部引用，解压后单快照默认上限 1024 MiB。`--max-mib` 可按分析机可用内存调整。解析对象也需要额外内存。
2. 先看 OOM 请求大小、可用字节和事件位置。只有日志时报告近似容量和原始行号。分清报错时刻与事后快照。按块区分活跃、等待释放、整段空闲和活跃段内的空闲块。`active_sites` 汇总仍活跃的分配栈，未记栈的分配单列。
3. 有完整锚点时，以快照中的活跃和待释放块为终点，按地址和大小逆推保留窗口内的峰值。缓冲区截断、事件被过滤或地址不匹配时，无法恢复全程峰值。分配器外的显存占用要另查设备和通信库计数。
4. 观察变化时对齐相同设备、相同训练阶段、输入规模与累积位置。多次稳定增长再回查引用持有、异步释放和缓存。一次快照不足以断言泄漏，单个空闲块也不能直接证明碎片导致 OOM。

## 按需采集

仅在获得短训授权后，把[采集上下文](scripts/capture_memory.py)放进可信 PyTorch CUDA 工程，使用 `with capture_memory(new_path, max_entries=50000):` 包住待复核区间，每个 Rank 写独立的新文件。在抛出异常时也会尝试保存。该功能使用 [PyTorch CUDA 分配器接口](https://docs.pytorch.org/docs/stable/torch_cuda_memory.html)，有额外内存开销，与其他历史记录器互斥。不要在生产长训中默认开启。
