# 模块关联与设备边界

## 逐层的含义

分析单元是调用 `fully_shard` 形成的参数组所对应的模块名（FQN）。一个组可能覆盖多个 Transformer 层，嵌套包装、专家和共享参数也会打破“一层一次通信”的假设。报告按模块、操作、阶段和原始通信组汇总。`[pg=数值]` 表示标记携带的分片大小，不能把它当作唯一组 ID。

### 如何从设备追到发起线程

1. 用 `STRING_IDS` 还原 `COMMUNICATION_OP` 的组名和完整算子名。普通 AllGather / ReduceScatter 分别记为 AG / RS。AllGatherV、调度 kernel 和拷贝任务分开处理。设备通信的 `connectionId` 必须为正整数，且在本次导出中唯一。
2. 异步任务队列可能使 CANN 调用跑到另一个线程。先用 `PYTORCH_API.connectionId = CONNECTION_IDS.id` 找到框架索引，再把 `CONNECTION_IDS.connectionId` 接到设备通信。框架索引允许为 0，不能直接当设备连接 ID。同一索引可以指向调度等多条边，但只能唯一关联一个通信和一条同类型的 HCCL 提交记录。
3. 另一条路径是经同一连接 ID 找到唯一的 `CANN_API` 调用。两条路径都要检查提交不晚于设备开始，在下发记录自己的 `globalTid` 上找唯一完整包含它的 FSDP 范围。AG 对应 `FSDP::all_gather`，RS 对应 `FSDP::post_backward_reduce`。两路证据冲突时留空，不按最近时间猜层。
4. 缺少 FQN 时仍记录 `scope_confirmed`，事件计入 `unnamed_scope_events`，独占时间归入其他或未关联。`linked_events` 只统计能定位模块的事件。其余设备 AG/RS 可能来自其他并行组，不能用二者相除估算 FSDP 识别准确率。

### 怎么看预取

`forward_prefetch for` 或 `backward_prefetch for` 必须包住同模块的 AG 范围，才能把实例标为预取。无预取记录时，`pre_forward`、`pre_backward` 有时仍能确认方向。默认反向预取和用户配置的反向预取都可能留下相同标记，配置需另查。同一模块多次进入预取范围，未必多发一次通信。

- `prefetch_summary.groups` 按方向统计。`marker_count` 是完整标记数，`ag_count` 是有对应预取标记的完整已命名设备 AG 数，二者独立计数。只截取一段时，触发标记和设备执行可能分居边界两侧。
- 每次 AG 的 `in_window_ns` 分为有计算的 `compute_overlap_ns`、与其他通信共处且无计算的 `shared_exposed_ns`、独占的 `exclusive_ns` 和其余的 `unclassified_ns`。`shared_with` 列出同时存在的其他实例组合。同方向的各次 AG 互相重叠时，累计时长可能大于 `union_ns`。不能把共享部分再加到组级结果上。
- 同一 Step、线程、FQN 和分片大小内，只配对顺序明确的 AG 和下一个 `all_gather_copy_out`。`host_lead_ns` 从有证据的 Host 下发记录起点算到拷出标记起点。一个范围发出多次 AG、重入或配对不清时不计算。
- 在拷出范围内，继续追踪 `aclnnInplaceCopy` 调用，经连接索引和 `TASK` 到同设备的 `COMPUTE_TASK_INFO`。`copy_gap_ns` 为首次可确认的设备拷出开始减 AG 结束。调用缺失、任务归属不清、时序矛盾或超出选区时省略。设备间隔短说明两件事挨得近，可能包含等待的拷出过程无法给出独立需求点。间隔很长时也要检查队列和其他依赖。
- 先看有效配对数，再看中位数和最短间隔。对照独占时间重的模块和其他层，不把最短间隔当成必然阻塞。前反向分别比较。

### 同一模块出现多次时

- `phase` 来自 FSDP 调用方向。`host_micro`、`host_phase` 按提交点所在的前反向窗口确定。反向期间的 `pre_forward` 可能是在重算。二者可以不同，设备通信的耗时仍按时间交集分配。
- `repeated_calls` 的每项是一组指向 `events` 的零起始下标。仅在同一微步、Host 阶段、模块、原始通信组、FSDP 方向和通信类型内，给多个完整且范围不重叠的调用按 Host 提交时间编号。`call_index` 从 1 开始。编号只表示本选区内看见的顺序，同名模块不能保证用的是同一批参数。
- 比较同一组内的 `trigger`、`parents` 和拷出间隔。若前一次带预取标记，后一次出现在 `pre_backward`，先查两次之间是否重新分片或多次使用参数。`parents` 只保留能确认的部分外围调用，不是完整堆栈。
- 带预取标记的完整 AG 同时提供 `timeline`，按实际发生顺序记录类别和持续纳秒。`exclusive_tail_ns` 是直到 AG 完成前连续的最后一段独占时间，结尾有其他通信或计算时为零。该值已包含在 `exclusive_ns` 中。

### 两种独立映射

`--group-map groups.json` 只解释组用途。先从实际 DeviceMesh、成员及建组和调用代码验证。与 EP 或指标通信复用的组应如实标注混合用途。示意文件如下。

```json
{
  "shard": {"label": "FSDP", "evidence": "合成样例中只用于参数分片的组"},
  "experts": {"label": "EP", "evidence": "合成样例中的 token 交换组"}
}
```

`--layer-map layers.json` 为单个采集、Rank 和窗口提供已核验的事件证据。先不带映射运行，从 `window.origin_ns` 和 `fsdp2.events` 取得整数时间和原始键，再核对依赖。映射可以只覆盖部分实例。下例可用于合成样例的 Step 7。

```json
{
  "rank": 0,
  "origin_ns": 1000000000,
  "events": [
    {
      "group": "shard", "op": "hcom_allGather__1",
      "start_ns": 1010000000, "end_ns": 1023000000,
      "module": "layers.1", "phase": "forward",
      "need_ns": 1020000000, "evidence": "合成设备图中的独立依赖就绪点"
    },
    {
      "group": "shard", "op": "hcom_reduceScatter__5",
      "start_ns": 1084000000, "end_ns": 1096000000,
      "module": "layers.1", "phase": "backward",
      "backward_compute_end_ns": 1090000000, "evidence": "合成设备反向计算末点"
    }
  ]
}
```

- `group + op + start_ns + end_ns` 必须在选区内唯一匹配。时间取原始完整事件的绝对纳秒，不用裁切结果。Rank、原点、模块或阶段冲突会停止分析。`phase` 可省略，可取 `forward` 或 `backward`。每条证据由使用者负责核验，脚本只检查对应关系，无法证明文字属实。
- `need_ns` 可选。它是相同设备时间轴上，排除该参数准备依赖后，消费者其余依赖已满足的时刻。不能用实际首个消费 kernel 的启动时间倒推需求，也不能用 CPU 进入模块的时刻。`ag_end_minus_need_ns = AG 完成 − need_ns`。正值表示该通信结束晚于需求，负值仍不能证明拷出已经结束。跨窗 AG 或需求点不在窗口内时省略。它与等待时长、预取收益不同。
- `backward_compute_end_ns` 可选。用设备上已核验的对应反向计算终点。`rs_exclusive_tail_ns` 只统计本窗口内、该点之后、与该 RS 单独匹配的官方未掩盖区间。不能把反向收尾全算成优化器开销。
- `fsdp2.exposure` 单位为 ns。`linked_ns + other_or_unlinked_ns + shared_ns + unmatched_ns` 必须等于全窗未掩盖通信。`micro_exposure` 在每个完整微步内同样守恒。跨微步按交集切分。AG、RS 两列仅含已关联的独占暴露，零值不意味着没有通信。
- `attribution` 以去重后的组和算子为单位。同组同名两个实例并发时，组级可能独占，实例级仍为共享。两张表描述同一批时间，不能相加。

## PyTorch Kineto Trace

`kineto_links` 单列可复核的 Runtime 与 GPU 事件。候选限于名称明确的 NCCL 或 RCCL AllGather、ReduceScatter 内核。唯一的 `correlation` 与 `External id` 组合要同时匹配 CUDA Runtime 的 launch 事件。该发射必须处于所选进程同一线程的唯一匹配 FSDP2 作用域内，且作用域带有模块名。预取提示还要求同模块预取标记嵌套覆盖该作用域。

`kernel_event` 与 `launch_event` 为原始 traceEvents 的零基序号。`in_window_ns` 只表示该内核在窗口内的时长。多流并发、其他通信和计算覆盖尚未扣除，不能相加当作设备忙时或预取收益。缺少 ID、存在歧义、使用图重放或在其他线程发射时，保留未定位结果。通用内核名和非目标通信不会进入候选集。

参考 [Kineto 的 External id 写入逻辑](https://github.com/pytorch/kineto/blob/main/libkineto/src/output_json.cpp) 与 [PyTorch FSDP2 标记](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py)。
