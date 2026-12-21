---
name: training-failure-triage
description: 读多份 Rank 日志，还原显存耗尽、进程退出和通信超时的先后顺序。用于多机作业中断、NCCL 或 HCCL 超时后的第一轮排查。
---

# 多进程训练故障排查

同一作业尝试里几十个进程一起退出时，先保留现场，按 Rank 找出各自第一条异常。只读日志，不触发重启或节点隔离。

## 直接试用

在仓库根目录运行。单独安装时，把 `S` 换成该 Skill 的目录。示例只使用合成数据。

```bash
S=skills/training-failure-triage
python3 "$S/scripts/triage.py" 0="$S/examples/rank0.txt" 1="$S/examples/rank1.txt" --world-size 2 --clocks-aligned
```

每个参数为 `全局Rank=日志路径`。先按作业和重试拆分。只有确认主机时钟可比并有带时区的 ISO 时间戳时才加 `--clocks-aligned`。附加 `--json` 可看分类和行号。

## 怎么分析

1. 先核实进程总数与日志覆盖，逐个 Rank 查显存、非有限值、数据读取、通信和退出事件。
2. 把首个可信异常和随后的错误传播分开。比较首行时间与原始记录，检查日志缓冲和时钟偏差。
3. 有集合通信转储时用 `training-collective-check` 复核同一进程组。恢复后再用 `training-resume-check` 核验更新。

## 交付与限制

列出异常类别、Rank、行号、缺日志的进程和最该保留的现场。缺时间、缺进程、发生并列或本地时间倒退时不排列全局首因。匹配不到特征并不证明作业正常。

先报 OOM 的进程值得查分配情况。只报 watchdog 超时的进程可能在等对端，不能直接判为坏卡。

参考 [NeMo 多进程日志排查](https://github.com/NVIDIA-NeMo/Speech/blob/8e1deee609bf5cbf59f993c51c7d15378ec9d5f9/.claude/skills/debug-training-logs/SKILL.md) · [ascend-npu-snapshot-analyzer](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/profiler/ascend-npu-snapshot-analyzer/SKILL.md)
