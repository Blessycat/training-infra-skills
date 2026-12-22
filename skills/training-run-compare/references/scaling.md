# 多规模扩展分析

- 对每轮记录重复提供 `--run`，同一规模的独立多次测量按吞吐中位数汇总。`--base` 默认最小设备数。`strong` 固定每步全局工作量，`weak` 固定每设备工作量。
- 优先读取日志中的有效工作量或名义批量。缺失时通过 `--work-unit tokens|samples` 配合 `--units-per-update` 或 `--units-per-device` 声明实际口径。只记录 TPS 时还需核实 `--tps-scope global|per-device`。单个 Rank 的局部吞吐不能直接代表全局平均每卡吞吐。
- 交付各规模的观测视角、吞吐范围、加速比、扩展效率及每百万单位的设备卡时。主动核对并行布局、硬件、模型、精度和评估开销。有既存的多轮汇总 CSV 时可用[扩展统计](../scripts/scaling.py)。
