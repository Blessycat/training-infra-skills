---
name: training-run-compare
description: 直接读取 TorchTitan、Megatron 和 Trainer 日志，比较两次训练的吞吐、步时、显存、数值与工作量，或用多轮日志分析强弱扩展效率。
---

# 训练实验对比

从基线与候选作业的原始日志开始。`S` 为本 Skill 目录。无需预先整理指标或准备条件文件。

```text
python3 "$S/scripts/experiment.py" <基线日志或目录> <候选日志或目录> [--steps <首步> <末步>] [--json | --html]
python3 "$S/scripts/experiment.py" --run <设备数>=<日志路径> --run <设备数>=<日志路径> --mode strong|weak
```

## 训练对比

1. [主入口](scripts/experiment.py)接受原始文本、gzip、逐条指标 JSONL 和 Trainer 保存的 `trainer_state.json`。同目录存在多个指标源时确定具体文件，用 `--rank-a`、`--rank-b` 选择进程视角，用 `--attempt-a`、`--attempt-b` 选择重试。不要合并重启前后的同号更新。
2. `--steps` 选择共同窗口，`--skip-first` 在每侧先排除指定数量的日志观测。核对采集、评估、保存与预热的时间。按共同步报告中位数、步时 P95、显存记录、单侧缺步及首处可见数值差异。可直接指定 `--loss-atol`、`--grad-norm-atol` 和 `--memory-limit-gib`。
3. 只有打印 TPS 时，报告相同视角的日志吞吐和变化。Megatron 的全局批量与步时可用于名义样本吞吐。只在计量范围相同时使用逐更新的全局有效工作量计算有效吞吐。稀疏打印值不能还原完整区间的卡时。设备规模可用 `--devices-a` 与 `--devices-b` 指定。
4. 有已维护的实验条件时可沿用 `--facts` 和[严格输入](references/inputs.md)，详见[对照方法](references/method.md)。`--html` 输出独立报告，`--json` 保留配对行，可继续用数值排查的曲线脚本核验。没有受控条件时写清观察范围，不将变化自动归因到代码。

## 扩展分析

- 对每轮记录重复提供 `--run`，同一规模的独立多次测量按吞吐中位数汇总。`--base` 默认最小设备数。`strong` 固定每步全局工作量，`weak` 固定每设备工作量。
- 优先读取日志中的有效工作量或名义批量。缺失时通过 `--work-unit tokens|samples` 配合 `--units-per-update` 或 `--units-per-device` 声明实际口径。只记录 TPS 时还需核实 `--tps-scope global|per-device`。单个 Rank 的局部吞吐不能直接代表全局平均每卡吞吐。
- 交付各规模的观测视角、吞吐范围、加速比、扩展效率及每百万单位的设备卡时。主动核对并行布局、硬件、模型、精度和评估开销。有既存的多轮汇总 CSV 时可用[扩展统计](scripts/scaling.py)。
