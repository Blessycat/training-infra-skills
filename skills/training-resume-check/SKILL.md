---
name: training-resume-check
description: 比较连续训练与恢复分支的 PyTorch Checkpoint、分布式 DCP、Hugging Face Trainer 保存目录或原始日志，检查步号、参数、优化器、随机状态和恢复后的首次更新。
---

# 断点续训核验

先选择同一训练起点、相同规模与并行布局的连续分支和恢复分支。明确边界 N 为已提交的更新数。只读已写完的 Checkpoint。`S` 为本 Skill 目录。

```text
python3 "$S/scripts/check.py" <连续分支> <恢复分支> [--after-a <连续分支下一步>] [--after-b <恢复分支下一步>]
python3 "$S/scripts/check.py" <连续日志> <恢复日志> --logs [--boundary <N>] [--rank <编号>]
```

1. [主入口](scripts/check.py)支持单个 PyTorch 状态字典、包含 `.metadata` 的 DCP 目录、Trainer 保存目录和 Safetensors 权重。先对照 `boundary`，再提供成对的 `--after-a`、`--after-b` 检查 N+1。发现状态差异时报告字段和最早可见的分歧。若比较的只是两份权重，其他状态保持未知。
2. 纯日志可用 `--logs`。有 Checkpoint 时也可加 `--log-a` 与 `--log-b` 交叉核对。用 `--attempt-a` 和 `--attempt-b` 指定各自的启动尝试。检查加载失败记录、恢复后首条指标、共同步的学习率、已消费工作量与数值变化。日志间隔大于一时不宣称已验证首次更新。
3. 如果要判断同一输入上的首个更新，优先采用[训练端单步采集](references/guide.md)。上下文直接生成可比较的两份记录。不得用检查点路径或相同 loss 代替状态核验。
4. `different_contract` 表示步号、规模或布局不适合直接比较。`partial` 表示证据不完整。`recorded_state_match` 只覆盖成功读取的字段。`--json` 输出具体缺项和两侧差异。对精度允许误差的训练，位级不同只能说明值发生过变化。

## 运行环境

日志、Trainer 进度和已生成的采集记录只需要标准库。状态值比较需要可信且及时更新的 PyTorch 2.6+ 与 NumPy。Safetensors 取值还需 safetensors。`torch.load` 仅以 `weights_only=True` 映射到 CPU，遇到自定义对象不回退。仅处理可信来源，并核实主机内存。

[分布式读取器](scripts/dcp.py)将文件系统 DCP 元数据解析成数据记录，核对分片索引与字节范围，逐条读取同布局的普通归档。`--max-entry-mib` 限制单条序列化记录大小，默认 2048 MiB。存储插件、压缩变换、特殊对象和跨布局重分片需使用匹配的 [PyTorch DCP 环境](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html)。
