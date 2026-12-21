---
name: training-nccl-sweep
description: 读取 nccl-tests 标准输出或 v4 JSON，按消息大小、集合通信、数据类型及原地模式检查校验结果、延迟与总线带宽。用于通信基线和集群变更回归。
---

# NCCL 通信基线

直接读取已完成测量的输出文件。`S` 为本 Skill 目录。默认不启动通信测试、不修改网络环境。

```text
python3 "$S/scripts/sweep.py" <基线日志> [<对照日志>] [--program <测试程序名>] [--json]
```

1. [读取器](scripts/sweep.py)识别标准输出、gzip 和 `-J` v4 结果。一个文件只放单次运行。旧版 stdout 不含程序名时，先从原始启动命令核实两轮集合通信相同，再用 `--program` 标注程序名。仅单次分析时可以留空。
2. 核对节点、Rank 分组、卡型、链路、测试版本和启动参数。优先排查 `incorrect`、`validation_failed` 和 `unchecked`。`N/A` 及关闭校验的行不参与涨跌计算。cputime 不能充当 GPU 时间。
3. 按 size、count、type、redop、root 和 placement 配对。读取每档 `us` 和 `bus_gbps`，标出缺档、配置差异与降幅。对照训练中实际集体通信的消息大小和组规模，结合拓扑与同步时序复核。
4. 记录测量条件和未核实项。带宽结果仅代表该基准，不能直接折算为训练加速。不要输出原日志里的环境变量和主机标识。

格式参考 [NVIDIA nccl-tests](https://github.com/NVIDIA/nccl-tests/blob/2aba2b06a8a90ef2d2c57daf5672c37889182b9c/src/util.cu)。
