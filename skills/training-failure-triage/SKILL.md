---
name: training-failure-triage
description: 从作业目录、torchrun 日志、Slurm 合并输出、error.json 和 PyTorch Flight Recorder 定位训练中断、OOM、进程退出与 NCCL 或 HCCL 超时。
---

# 训练故障排查

只读同一次作业的日志，保留原文件、作业号、重试编号和时间基准。`S` 为本 Skill 目录。

```text
python3 "$S/scripts/incident.py" <日志文件或目录> [--attempt <编号>] [--world-size <进程数>] [--flight <转储目录>] [--group <组名>]
```

1. [故障分析入口](scripts/incident.py)读取合并日志、gzip、分进程日志和 torchrun 生成的 `attempt_N/<local_rank>/error.json`。按文件、Rank 和尝试列出首条可见异常、行号及最近步号。目录中的本地编号不自动转换为全局 Rank。原始行可能含用户数据，报告只保留复核位置。
2. 按现有进程号核对缺席的 Rank。有跨机时钟同步证据才加 `--clocks-aligned`。缺少时区、出现时钟回退或缺少进程时保留各自的顺序。区别具体异常、外层 Traceback、watchdog 超时和联动退出。先读首个具体错误的上下文，检查其他进程更早的 I/O、设备、数值或 rendezvous 异常。
3. 有 PyTorch Flight Recorder 时直接加 `--flight`，也可单独运行该参数。支持 JSON 和只含基础数据容器的 pickle。默认读取解压后不超过 1 GiB 的单文件，不加载类和外部对象。先核对可信来源与同一次运行。多进程组默认逐组核对，可用 `--group` 限定目标。无法识别文件名时用[显式 Rank 对照](scripts/collectives.py)传入 `--group <组名> <Rank>=<文件> ...`。
4. 核对同组序号、操作种类、AllReduce 的输入形状和已记录的数据类型、最后完成序号和未覆盖的成员。`progress` 单列每个进程的排队、开始和完成进度。只有转储里的本地 `pg_id` 唯一时才关联 `pg_status`。各进程的快照时间可能不同，`pending_ranks` 不能当作故障名单。重复序号、合并操作、P2P 和截断的转储不能证明失配。支持的布局见 [PyTorch Flight Recorder](https://github.com/pytorch/pytorch/blob/b42b51a1b38ef2e68d0a444e69f1476b9339e108/torch/csrc/distributed/c10d/FlightRecorderDetail.hpp)。
5. 输出按证据排序的候选原因、待回查文件和最小复核动作。日志与转储不具备相同进程组及序号证据时分开报告。禁止自动重启、清理日志或隔离节点。`--json` 提供完整明细。仅有独立日志映射时也可用[按 Rank 读取](scripts/triage.py)。
