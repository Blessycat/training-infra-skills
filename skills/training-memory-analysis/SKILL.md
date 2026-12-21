---
name: training-memory-analysis
description: 分析训练设备分配器记录，定位活跃块、保留段、空闲块与内存增量。
---

# 训练显存分析

使用[分配器分析](scripts/memory.py)读取快照，区分活跃、等待释放和空闲块。只比较同一设备、同一阶段的采集。
