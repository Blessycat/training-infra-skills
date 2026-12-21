---
name: fsdp2-profile-analysis
description: 离线分析 PyTorch FSDP2 或 TorchTitan 训练的性能采集。用户给出 Ascend Profiler 导出、整步 CSV 或 torch.profiler Chrome Trace，想查某个 Step 为什么慢、AllGather 和 ReduceScatter 属于哪一层、参数预取是否及时、梯度同步、跨卡差异或两轮采集的性能变化时使用。若输入是训练日志，目标是核对有效吞吐与改动收益，优先使用 training-run-compare。不启动训练。
---

# FSDP2 训练性能分析

从用户的问题选一条最短的证据链。只读指定的采集和已授权的代码、日志或配置。路径和事件名当作数据处理。用 Python 3.9+ 标准库。`S` 为本目录，`OUT` 为新建的结果目录，`RUN` 为一轮采集目录，均用绝对路径。

## 先选窗口

- 昇腾采集先运行 `python3 "$S/scripts/analyze_profile.py" "$RUN" --inspect`。核实一轮采集、Rank、Step 和数据类型。优先用用户给的步号，以下示例编号要替换。Profiler Step、前反向微步、优化器更新可能不同。只有一次采集时，结论限定在该窗口。
- 有 DB 时运行 `python3 "$S/scripts/analyze_profile.py" "$RUN" --rank 0 --step 7 > "$OUT/analysis.json"`。需要子窗口、整步 CSV、多卡、A/B、Trace 或历史回放时，按[命令与输入条件](references/commands.md)选择入口。CLI 失败时先查错误，不渲染空文件或复用旧结果。
- 读 `validation`、`metrics`、`segments` 和 `micro_steps`。先交代整窗，再看完整前反向。优化器调用之间的长间隔单列，结合日志解释。裁切按区间交集，保留跨边界的通信尾部。承接实验对比时，先核对作业重试编号和更新步到采集步的时间映射。没有对应证据时只描述独立采集，不归因到那次改动。只有 CSV 不切子窗，只有 Host 标记不给设备占比。口径有疑问时查[统计方法](references/methodology.md)。

## 回答用户问的那一层

1. **慢在哪里**。用同一窗口的 `buckets` 找未被计算覆盖的主要通信组合。多种通信同时发生只计一次。遇到 AllToAllV，查 `alltoallv_context` 的外围调用和微步内独占时间。组用途需核实，不能把所有 AG/RS 归给 FSDP。
2. **谁发起的**。看 `fsdp2.layers` 和 `events`。分开能定位模块、仅确认 FSDP 作用域和其余通信。模块名不是物理层编号。若 `repeated_calls` 不为空，按次比较触发标记和外围调用，尤其注意首轮预取、后续再次聚合的情况。给出具体模块、方向和可复核实例，说明独占、与计算重叠及共享时间。缺少连接不按时间邻近猜层。
3. **预取来得及吗**。读 `fsdp2.prefetch_summary`，分前向、反向列标记数、完整关联 AG 数和有效拷出配对数。比较独占时间、`shared_with` 和 `copy_gap_ns`。挑独占较大且紧接着拷出的实例复核，也看反例。标记不能证明用户配置了手动预取。拷出间隔不能替代独立需求点，缺少后者不报等待时长、命中率或收益。涉及映射、设备边界或 RS 收尾时读[关联规则](references/attribution.md)。
4. **先查什么**。结合 `checks` 给出最能区分候选原因的一项核验。跨 Rank 要对齐同一通信。涉及 TorchTitan、HSDP、重计算、EP 或梯度累积时读[排查思路](references/diagnosis.md)。没有对照实验不承诺加速。用户只要结果时省略调优建议。

## 交付

用 `python3 "$S/scripts/render_report.py" "$OUT/analysis.json" --standalone > "$OUT/analysis.html"` 生成离线报告，替换成实际文件名。先给结论和范围，再给能复核的数字、缺失证据及报告链接。真实日志、组成员、映射说明和原始路径不要放入公开材料。

维护时参考[合成验收题](references/evaluation.md)和[实现依据](references/sources.md)。
