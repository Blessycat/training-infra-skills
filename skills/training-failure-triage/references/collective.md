# 通信超时与 Flight Recorder

先从工程识别集合通信的进程组、成员顺序、数据类型与同步点。分支跳过、先前设备报错、输入阻塞和单个进程提前退出都可能让其余进程在通信处等待。不同进程组上的相同序号不能直接对应。

- 日志有序号时，对照同次尝试和同组记录。对照首个分歧前各进程相同的最后一次调用。保留 watchdog 报错方和可能未到达方的区别。
- [转储入口](../scripts/incident.py)读取 PyTorch Flight Recorder JSON 和仅有基础数据容器的 pickle。默认解压后单文件上限 1 GiB。只读可信来源，不加载类和外部对象。
- 默认逐组核对，可加 `--group`。文件命名不含可靠进程号时，可在已有全局 Rank 证据的前提下使用[显式文件映射](../scripts/collectives.py)的 `--group <组名> <Rank>=<文件> ...`。
- 核对同组序号、操作种类、AllReduce 输入形状与已记录的类型。重复序号、合并操作、P2P、截断与环形覆盖都要单列。`progress` 区分排队、开始和完成。仅在本地 `pg_id` 唯一时关联 `pg_status`。
- 各转储的快照时刻可能不同。`pending_ranks` 不指认故障进程，序列一致不能证明通信都已结束。若项目使用其他通信栈，直接核对该栈原生记录和工程调用顺序。

[上游 PyTorch Flight Recorder](https://github.com/pytorch/pytorch/blob/b42b51a1b38ef2e68d0a444e69f1476b9339e108/torch/csrc/distributed/c10d/FlightRecorderDetail.hpp)
