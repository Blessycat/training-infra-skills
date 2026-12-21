# 模块关联与设备边界

## 逐层的含义

分析单元是调用 `fully_shard` 形成的参数组所对应的模块名（FQN）。一个组可能覆盖多个 Transformer 层，嵌套包装、专家和共享参数也会打破“一层一次通信”的假设。报告按模块、操作、阶段和原始通信组汇总。`[pg=数值]` 表示标记携带的分片大小，不能把它当作唯一组 ID。

### 自动关联路径

1. 从 `STRING_IDS` 解出未截断的 `COMMUNICATION_OP.opName`。识别常规 AG / RS，拒绝把 AllGatherV、CopyOut、调度 kernel 当成普通 AG。
2. 只接受正整数 `connectionId` 在本次导出的 `COMMUNICATION_OP` 和 `CANN_API` 中各出现一次，并且 API 发起不晚于设备事件开始。跨窗重复 ID 也放弃。`PYTORCH_API.connectionId` 是另一种索引，不能直接连接。
3. 在相同 `globalTid` 上找完整包含该 API 的唯一相容标记。AG 用 `FSDP::all_gather (FQN)`，RS 用 `FSDP::post_backward_reduce (FQN)`。外层同名模块的 `pre_forward`、`pre_backward` 或 `forward_prefetch for`、`backward_prefetch for` 帮助判断方向。嵌套、无 FQN、异步队列跨线程或版本差异可造成无法关联。不要按最近时间补齐。
4. 只有明确的预取标记才能计为观察到显式标记。缺少标记时可能仍发生隐式预取。Host 调用、拷出耗时和设备等待不能混用。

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
