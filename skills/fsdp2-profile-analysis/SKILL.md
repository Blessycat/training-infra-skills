---
name: fsdp2-profile-analysis
description: 分析自研或开源工程中 PyTorch FSDP2 的逐层参数聚合、预取、重新分片与梯度同步。先确认实际分片实现，再用 Ascend Profiler 或 PyTorch Trace 核对模块与设备通信。
---

# FSDP2 训练性能分析

## 确认分片路径

从模型构造或并行封装入口追到实际执行的 `fully_shard` 或等价的 FSDP2 调用。核对版本、分组与 mesh、根模块和子模块的包装顺序、前向后重新分片策略、显式预取列表。再查梯度累积循环中同步开关的切换位置。区分框架默认行为、配置覆盖和运行记录。

遇到自研包装器时继续跟到后端。只有配置开关、AllGather 名称或某个工程名时，先交付已知拓扑和证据缺口。实际使用其他分片方式时，仍可描述已确认的通信窗口，停止 FSDP2 逐层归因。

## 选择窗口与关联范围

`S` 为本目录。只读用户指定的源码和采集。[主入口](scripts/analyze_profile.py)读取 Ascend 导出目录或单个 Chrome Trace 及 gzip。

```text
python3 "$S/scripts/analyze_profile.py" <采集> --inspect
python3 "$S/scripts/analyze_profile.py" <Ascend目录> --rank <全局编号> --step <采集步>
python3 "$S/scripts/analyze_profile.py" <Trace> --pid <主机进程> --step <采集步> [--step-prefix <自定义前缀>]
```

1. 确认 Rank、设备、采集步和训练更新的对应关系。Trace 自定义步标记使用字面前缀和十进制编号，`--inspect` 也可加前缀。不要把自定义时间窗标记当成 FSDP2 模块证据。多卡、微步、子窗口与 CSV 的限制见[命令与输入条件](references/commands.md)。
2. 先看 `fsdp2.evidence`。`unconfirmed` 表示缺少专项证据，`host_only` 只支持描述主机行为，`scope_only` 有作用域但无模块名。`module_links` 只允许解释成功关联的部分，同时报告 `without_module`。若只有代码，给出预期触发顺序和需要确认的发射位置。
3. 昇腾先检查 `validation`、`metrics`、`segments` 和 `micro_steps`，按[统计方法](references/methodology.md)核实时间守恒。Kineto 关联需回到 `kineto_links` 核对发射事件、设备、关联键和冲突。两条路径的候选事件口径不同。设备持续时间不能直接代表暴露时间。

## 分析与交付

- 从暴露时间最大的通信组合开始，区分同时发生的其他通信、计算与拷贝。按真实进程组和模块发起点查 `layers`、`events` 与 `repeated_calls`。通信名称或时间相邻不能证明模块归属。
- 对照 `prefetch_summary` 中前反向标记、完整关联和拷出配对的数量，再看独占时间、`shared_with` 与 `copy_gap_ns`。预取标记无法证明人工配置。缺少独立的设备需求点时，不报告等待时长、命中率或收益。详见[关联规则](references/attribution.md)。
- 对照同步开关、重计算和混合并行，核对每次发起的用途。给出一次能区分其他解释的复测，见[排查思路](references/diagnosis.md)。单次采集只描述该窗口。
- 返回可复核的模块、进程组、事件编号、时序和未覆盖项。需要离线页面时，先将成功的分析输出写到新文件，再用 [render_report.py](scripts/render_report.py) 的 `--standalone` 渲染。原始路径、组成员和映射留在授权环境。

[合成验收题](references/evaluation.md) · [实现依据](references/sources.md)
