# 同窗训练上下文

`--context` 可选。由分析者从已授权的本轮启动参数、解析后的配置、训练日志、实际代码版本及设备调用链核实，保存为私有 UTF-8 JSON。先核对作业、时间、Rank、Profiler Step 与微步边界，避免将别轮日志或后续提交当成本轮证据。缺证据就省略字段，整份无可靠证据就省略该选项，直接完成能做的分析。不要要求用户填表。

## 窗口和来源

从分析结果取根级 `rank` 以及 `window` 中存在的 `step`、`start_ns`、`end_ns`，在上下文根级写为原值整数。时间是绝对纳秒，结束点不含在窗口内。子窗口没有步号时省略 `step`。旧数据只有步号时，需额外人工核实作业身份。跨窗口、重复键、未知键和非法值都会拒绝载入。禁止把缺失值补为 0、false 或 null。

根级 `evidence` 或 `provenance` 至少一个非空单行字符串，记录核查来源、步骤与范围。每条业务映射另需 `evidence`。这些来源字段在加载时移除。其他文本字段可进入报告，只写可公开的简短名称。不要发布上下文文件。

以下是虚构的输入片段，仅演示格式。

```json
{
  "rank": 1, "step": 7, "start_ns": 1000000000, "end_ns": 2000000000,
  "evidence": "同一作业启动记录和设备调用链，Rank 1 第 7 步",
  "backend": "mindspeed", "world_size": 8, "ep": 4,
  "features": {"rmsnorm": true, "mc2": false},
  "business": [
    {"group": "group_name_2", "op": "hcom_allGather", "elements": 384,
     "dtype": "INT32", "kind": "route", "label": "专家路由计数汇总",
     "evidence": "通信 ID 关联至该版本路由函数，已逐次核对同规格调用"}
  ]
}
```

## 可选事实

- `model`、`stage` 为模型与训练阶段名称。MindSpeed 的预训练入口按实际参数填写 `pt`，微调用 `sft`。`backend` 取 `mindspeed / torchturbo / other`。不同后端先核实支持情况。
- `world_size`、`sp`、`ep`、`cp` 为实际并行规模正整数。`forward_depth`、`backward_depth` 为生效的前后向预取深度，非负整数。单有预取标记无法确定深度。
- `task_queue` 取整数 0、1、2。`launch_blocking`、`cpu_affinity`、`cpu_contention`、`queue_starved`、`ops_cached` 为布尔值，分别表示阻塞下发、绑核、CPU 争用、队列供给不足及已缓存注册校验。`host_verified_api` 写已定位的 API 名。`host_cause` 取 `registration / sync / small_ops / scheduling`，须有空闲段与主机调用或调度证据。
- `memory_peak_gib`、`reserved_peak_gib`、`capacity_gib` 为同卡同口径的分配峰值、预留峰值和容量，满足 0 ≤ 分配 ≤ 预留 ≤ 容量，容量大于零。`memory_source` 取 `logits / activation / experts / optimizer / parameters`。`oom`、`memory_limited`、`free_memory_ok` 为布尔值，表示出现 OOM、受显存约束、有足够额外显存。无 OOM 无法推出显存足够。
- `features` 是已核实的布尔开关对象，允许 `flash_attention`、`rmsnorm`、`rope`、`grouped_matmul`、`model_fusion`、`fused_dispatcher`、`mc2`、`recompute`、`async_offload`、`swap`、`chunk_loss`、`ep_fsdp`。优先看实际执行路径，区分代码可用与本轮启用。
- `ep_fragmented`、`ep_gemm_heavy`、`expert_imbalance`、`compute_limited` 为布尔值，需分别证实专家通信碎片化、专家矩阵乘开销、专家负载不均或计算限制。`op_verified` 写已定位算子名。`bounded_sort` 仅在确认排序只取值且全部键含哨兵都有 0 至 2²⁴ 的范围保护时设为 true。耗时排名不能单独支持这些判断。
- `stable_step_ms`、`tokens_per_s` 为同一作业稳态优化器步耗时与吞吐，均为正数。`mfu_pct` 为 0 至 100 的百分数，需有模型 FLOPs 与硬件峰值依据。设备计算占比不能代替 MFU。

## 调用点与待验证假设

- `op_path` 可标注已核对形状和实现的候选业务调用点，需给出同窗实测的 `op_verified`。该字段只展示定位线索，不会自动确认效率受限。
- `host_verified_api` 需精确匹配与 Free 相交的 API。若仅从代码识别到潜在耗时区间，用 `host_probe` 指明待测的 `registration / sync / scheduling / small_ops`，可用 `host_region` 给一段需要打点的简短函数名。只有因果链已核实才用 `host_cause`。禁止把猜测写成已启用或已验证的事实。
- 受保护排序只适用于证实整数排序值可以无损往返的实现。没有证明时只列核验条件，不会作为可直接执行的配置。不同训练后端的选项和算子支持范围按实际版本复核。

## 业务映射

`business` 数组逐条绑定原始 `group`、`op`，以及可选的 `elements`（非负整数，元素数）和 `dtype`（原始类型名）。`kind` 取 `gradient / route / ep / cp / fsdp / other`，`label` 写已确认的业务动作。用建组代码、进程组成员和调用链交叉核实，不能只按组号或组大小判断。省略某个规格即覆盖该维度全部取值。同组同操作规则不可重叠。遇到同规格多用途且无法区分时，省略这条映射。

加载器核对窗口内出现的组和操作。若同组同操作的报文规格完整，则核对指定规格的组合。旧结果没有规格时不会用大小反推业务，也不要将特定报文标签扩展到整组。
