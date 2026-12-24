# 训练性能与实验对比

从用户已有的对照材料开始。每一步复用相同的工程版本、进程范围、观测区间和原始记录，按需选择工具。只有单轮数据时先定位单步和跨进程瓶颈。

1. [启动检查](../skills/training-preflight/SKILL.md)核对两轮配置、独立数据副本、批量和进程规模。确认训练起点、精度、模型、数据、设备及变更项。区分预热、采集、保存、评估和重试。
2. 把原始日志交给[实验对比](../skills/training-run-compare/SKILL.md)。从两轮的计时和日志打印代码确认字段含义，差异字段分别用 `--field` 和 `--field-b` 绑定。先衡量共同窗口内的步时、工作量和吞吐，再查看损失与显存。核对多种规模时固定全局工作量或每设备工作量，写明所选方式。
3. 窗口已确定且有对应采集时，用[单步分析](../skills/training-step-analysis/SKILL.md)读取取数、内核与通信区间。项目自行打点时，先用 `--inspect` 确认事件，再让单步和跨进程工具复用同一 `--step-prefix`。FSDP2 分析用 [trace_markers.py](../skills/fsdp2-profiling-analysis/scripts/trace_markers.py) 的 `--start-us` 和 `--end-us` 对齐同一窗口。跨卡差异通过[跨 Rank 分析](../skills/training-rank-skew/SKILL.md)核对相同角色、相同步号与相同口径的进程。
4. 确认使用 FSDP2 且存在模块和设备关联证据时，进入[FSDP2 通信分析](../skills/fsdp2-profiling-analysis/SKILL.md)核对分层预取与同步。确认通信后端、消息大小定义和组规模后，可结合[NCCL 基线](../skills/training-nccl-sweep/SKILL.md)检查训练实际使用的消息范围。
5. 复测时仅改变目标因素，保留相同的测量窗口与统计方法。交付吞吐、尾部步时、显存和数值变化，以及尚未排除的干扰因素。采集计数与优化器更新缺乏映射时，分别报告两项观察。
