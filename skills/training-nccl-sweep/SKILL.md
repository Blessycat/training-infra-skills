---
name: training-nccl-sweep
description: 对照两次 nccl-tests 的 -J JSON 扫包结果。按消息大小、数据类型、规约方式和原地模式配对，分开报告未校验、校验失败、缺档和带宽变化。
---

# NCCL 通信基线对照

集群换了拓扑或通信库，先看与训练相近的消息大小。整轮平均带宽可能被包大小分布、原地模式或未通过校验的记录影响。

## 直接试用

在仓库根目录运行。单独安装时，把 `S` 换成该 Skill 的目录。示例只使用合成数据。

```bash
S=skills/training-nccl-sweep
python3 "$S/scripts/sweep.py" "$S/examples/before.json" "$S/examples/after.json"
```

支持 NVIDIA nccl-tests v4 格式的 `-J` 汇总 JSON。保留 `args[0]` 的标准程序名、config 中的实验条件和 devices 里的 rank、group，以及 results。**原文件可能含环境变量、主机名和启动参数，切勿公开上传。** 可在受控环境先清除 env 及其他无关字段。

## 怎么分析

1. 先核对程序名、NCCL 版本、每进程线程数、每线程设备数、组和迭代设置。拓扑、硬件、绑核与环境变量仍需人工核实。
2. 按字节数、元素数、类型、规约、root 和是否原地配对。任一侧错误计数大于零、关闭校验、校验未知或缺少设备时间，均不计算该项变化。
3. 给出每档设备耗时和 bus_bw 变化，报告只出现在一侧的档位。确认测量范围、Rank 映射和唯一变量，再判断是否值得回到训练复测。

## 交付与限制

示例 1 MiB 非原地带宽下降 25%，原地未变。只代表这些实测点的变化。bus_bw 是按集合通信算法折算的指标，不能当物理链路实测速率，不能由此计算训练加速。

有每次迭代数据时，用上游逐迭代分析查长尾。回到训练 Trace，核对同一通信组和包大小是否落在关键路径。

参考 [NCCL 输出字段](https://github.com/NVIDIA/nccl-tests/blob/2aba2b06a8a90ef2d2c57daf5672c37889182b9c/src/util.cu) · [带宽定义](https://github.com/NVIDIA/nccl-tests/blob/2aba2b06a8a90ef2d2c57daf5672c37889182b9c/doc/PERFORMANCE.md) · [上游逐迭代工具](https://github.com/NVIDIA/nccl-tests/blob/2aba2b06a8a90ef2d2c57daf5672c37889182b9c/tools/analyze_perf_json.py)
