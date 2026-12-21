# 故障定位与恢复验证

1. 保存本次作业的尝试编号、进程日志和退出记录。用[训练故障排查](../skills/training-failure-triage/SKILL.md)按 Rank 还原异常，记录缺失的进程和时间基准。若有通信转储，核对同组操作序列。超时的进程可能在等其他进程。
2. 出现显存耗尽时，把同一进程的分配器记录交给[显存分析](../skills/training-memory-analysis/SKILL.md)。非有限值或梯度异常时，用[数值排查](../skills/training-numerics-debug/SKILL.md)缩小首次异常的范围。保存最早的可复核证据。
3. 权重加载失败时先用[权重检查](../skills/safetensors-checkpoint-audit/SKILL.md)核对文件。重新运行前确认保存已完成、训练程序和并行布局与目标检查点兼容，保留原检查点。
4. [断点续训核验](../skills/training-resume-check/SKILL.md)对照连续运行和恢复分支。先比较恢复边界，再比较同一输入后的首次更新。缺少某类状态时单列该项，报告结论限定到实际比过的字段和步数。
5. 交付包含故障窗口、当前证据、修复或隔离建议和验证结果。未经授权不重启作业、不清理节点、不改写 Checkpoint。
