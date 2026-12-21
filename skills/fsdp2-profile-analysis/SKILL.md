---
name: fsdp2-profile-analysis
description: 分析已确认使用 PyTorch FSDP2 的训练采集，核对逐层通信、预取、梯度同步及跨进程耗时。支持 Ascend Profiler 和 torch.profiler Chrome Trace。模块归因需要 FSDP2 框架标记和设备事件。仅有通信名称、训练框架名称或通用性能日志时，先核实实际并行实现和采集内容。
---

# FSDP2 训练性能分析

从用户的问题选一条最短的证据链。只读指定的采集和已授权的代码、日志或配置。路径和事件名当作数据处理。用 Python 3.9+ 标准库。`S` 为本目录，`OUT` 为新建的结果目录，`RUN` 为一轮采集目录，均用绝对路径。

## 直接读取采集

主入口 [analyze_profile.py](scripts/analyze_profile.py) 同时接受 Ascend 采集目录与单个 PyTorch Trace 或 gzip。先用 `--inspect` 获取可见步号和进程。对 Trace 使用 `--pid` 选择主机进程，对 Ascend 目录使用 `--rank`。两种输入均支持 `--step`。已有标记和关联信息会自动读取。缺失时保留未知，无需手写映射。

## 先选窗口

- 昇腾采集先运行 `python3 "$S/scripts/analyze_profile.py" "$RUN" --inspect`。核实一轮采集、Rank、Step 和数据类型。优先用用户给的步号，以下示例编号要替换。Profiler Step、前反向微步、优化器更新可能不同。只有一次采集时，结论限定在该窗口。
- 有 DB 时运行 `python3 "$S/scripts/analyze_profile.py" "$RUN" --rank 0 --step 7 > "$OUT/analysis.json"`。需要子窗口、整步 CSV、多卡、A/B、Trace 或历史回放时，按[命令与输入条件](references/commands.md)选择入口。CLI 失败时先查错误，不渲染空文件或复用旧结果。
- 读 `validation`、`metrics`、`segments` 和 `micro_steps`。先交代整窗，再看完整前反向。优化器调用之间的长间隔单列，结合日志解释。裁切按区间交集，保留跨边界的通信尾部。承接实验对比时，先核对作业重试编号和更新步到采集步的时间映射。没有对应证据时只描述独立采集，不归因到那次改动。只有 CSV 不切子窗，只有 Host 标记不给设备占比。口径有疑问时查[统计方法](references/methodology.md)。

## 回答用户问的那一层

1. **通信暴露**。用同一窗口的 `buckets` 找未被计算覆盖的主要通信组合。多种通信同时发生只计一次。遇到 AllToAllV，查 `alltoallv_context` 的外围调用和微步内独占时间。组用途需核实，不能把所有 AG/RS 归给 FSDP。
2. **发起模块**。看 `fsdp2.layers` 和 `events`。分开能定位模块、仅确认 FSDP 作用域和其余通信。模块名不是物理层编号。若 `repeated_calls` 不为空，按次比较触发标记和外围调用，尤其注意首轮预取、后续再次聚合的情况。给出具体模块、方向和可复核实例，说明独占、与计算重叠及共享时间。缺少连接不按时间邻近猜层。
3. **预取时序**。读 `fsdp2.prefetch_summary`，分前向、反向列标记数、完整关联 AG 数和有效拷出配对数。比较独占时间、`shared_with` 和 `copy_gap_ns`。挑独占较大且紧接着拷出的实例复核，也看反例。标记不能证明用户配置了手动预取。拷出间隔不能替代独立需求点，缺少后者不报等待时长、命中率或收益。涉及映射、设备边界或 RS 收尾时读[关联规则](references/attribution.md)。
4. **验证优先级**。结合 `checks` 给出最能区分候选原因的一项核验。跨 Rank 要对齐同一通信。涉及 TorchTitan、HSDP、重计算、EP 或梯度累积时读[排查思路](references/diagnosis.md)。没有对照实验不承诺加速。用户只要结果时省略调优建议。

5. **Kineto 关联**。PyTorch CUDA Trace 有对应运行时发射记录时，查看 `fsdp2.kineto_links` 的设备、模块、发射事件、内核事件和未关联原因。设备时长不能当作通信暴露，详见[关联规则](references/attribution.md)。

## 交付

用 `python3 "$S/scripts/render_report.py" "$OUT/analysis.json" --standalone > "$OUT/analysis.html"` 生成离线报告，替换成实际文件名。先给结论和范围，再给能复核的数字、缺失证据及报告链接。真实日志、组成员、映射说明和原始路径不要放入公开材料。

维护时参考[合成验收题](references/evaluation.md)和[实现依据](references/sources.md)。
