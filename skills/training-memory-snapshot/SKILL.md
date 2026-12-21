---
name: training-memory-snapshot
description: 读取 PyTorch CUDA memory_snapshot 的 JSON 导出，按设备核算活跃、等待释放、缓存和同段空闲字节，支持两次快照差异。
---

# CUDA 分配器快照核对

查看一次快照的分配组成，或对照相同作业阶段的两次快照。输入是已导出的 JSON，不处理不可信 pickle，不在训练进程里插桩。

## 直接试用

在仓库根目录运行。单独安装时，把 `S` 换成该 Skill 的目录。示例只使用合成数据。

```bash
S=skills/training-memory-snapshot
python3 "$S/scripts/memory.py" "$S/examples/memory.json" --device 0
```

支持分段数组或含 `segments` 的对象。每段包含 `device/total_size/blocks`。可添加 `--after FILE` 比较相同设备。必须先确认进程、并行规模与采集时点相同。

## 怎么分析

1. 核对 block 大小之和是否等于每个 segment 的总大小。遇到未知状态拒绝归类。
2. 把完全空闲的段与活跃段内的空闲分开，后者可能被同进程后续分配复用。
3. 检查是否有其他 stream 仍在使用旧分配，按相同阶段重复取样再讨论持续增长。

## 交付与限制

只统计该 PyTorch 分配器可见范围。两个时点的增量不能单独证明泄漏或碎片导致 OOM，也不代表进程外和通信库的全部占用。

昇腾快照请用 ascend-npu-snapshot-analyzer，msMemScope 的数据库和 CSV 则用 memory-analysis。

参考 [PyTorch CUDA 分配器](https://github.com/pytorch/pytorch/blob/b42b51a1b38ef2e68d0a444e69f1476b9339e108/torch/cuda/memory.py) · [ascend-npu-snapshot-analyzer](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/profiler/ascend-npu-snapshot-analyzer/SKILL.md)
