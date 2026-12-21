# 从日志能得出什么结论

`window.common` 是两个选定区段排除非稳态行后的共同更新。`pairs` 保留两侧数值、来源行号及独立的计时行号。只要有一侧没有对应步，就列在 `only_a` 或 `only_b`。两边完全没有交集时退出 2。解析到非有限值时保留字段名并撤销可比判断，JSON 不写入 NaN。

- **观察步时**　分别报中位数和覆盖条数。任一侧缺步时值就不计算步时变化百分比。各字段的中位数只使用观测到的值。
- **观察吞吐**　按共同更新的全局有效工作量合计 ÷ 同一批更新的总秒数计算。全局量已按数据分片统计，TP、CP 和流水线上的副本不再相加。若有一次更新缺少工作量或计时，对应吞吐为 null。稳态样本卡时为设备数 × 总秒数 ÷ 3600，除以全局有效样本数或有效 token 数再乘一百万即可归一化。实际整轮成本还要另计启动、预热、保存及失败重试。
- **性能判定**　先看 `comparability`。已知冲突为 `not_comparable`，缺条件为 `insufficient`。连续共同窗口、每步工作量相同、受控信息齐全且两条路径均有命中证据时为 `comparable`。吞吐指标另按事先约定的目标判定。一次对照仍需考虑波动，必要时重复多轮。
- **数值判定**　`loss` 和 `grad_norm` 只标记已记录数值是否满足绝对容差。`first_violation` 是共同观测中首次越界的位置。输入不同、起点不同或缺采样时不要据此判定实现错误。缺值时不补零，部分观测已失败则保留失败。它们和候选最大显存单独判定，不合成一个总分。
- **有限性**　`stream_health` 还检查选定 Rank 和区段内未进入共同窗口的指标，包括预热、保存和单侧缺步。非有限值在窗口外也会给出原始行号。窗口内指标可以独立达标，不能据此忽略外部异常。丢失的日志、其他进程和没有打印的指标不在检查范围内。
- **边界**　数据文件是证据摘要，工具无法证明摘要真实。文件必须来自同一作业尝试的同一统计视角。只拿到两份单卡 profile 时应先查采集本身。

## 方法来源

- [TorchTitan 的指标实现](https://github.com/pytorch/torchtitan/blob/78e711b483c3bdd2085d59c6f399cd03500f328e/torchtitan/observability/metrics.py)区分训练和验证日志，tps 是设备视角的统计量。
- [TorchTitan-NPU 的训练日志分析](https://github.com/cann-framework/torchtitan-npu/blob/d658d78ee900f62f73255f75e302ee9eedc50ac1/.agents/skills/training-log-visualization/SKILL.md) 与[解析及对齐示例](https://github.com/cann-framework/torchtitan-npu/blob/d658d78ee900f62f73255f75e302ee9eedc50ac1/.agents/skills/training-log-visualization/scripts/train_log_plot.py#L81-L225)启发了按共同步比较。这里按进程和重试分开，保留来源行，重复更新不会覆盖。
- [NeMo Megatron Bridge 的 MoE 优化流程](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/a89b593f49059f0ec0213fdaeac072c6b545c12d/skills/nemo-mbridge-perf-moe-optimization-workflow/SKILL.md)提示先检查路由语义与工作量，再尝试解释性能变化。具体硬件参数不在本工具的假设里。

此处的解析器、判定代码与样例独立编写，无需安装上述项目。
