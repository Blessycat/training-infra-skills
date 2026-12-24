# 统计方法与采集陷阱

## 输入能力与时间轴

| 输入 | 使用方法 | 能力边界 |
|---|---|---|
| `ascend_pytorch_profiler_*.db` | 只读 SQLite。支持直接选择导出目录，或递归查找。`STEP_TIME` 支持 stepId、step、id | 精确子窗口要求单设备官方轨道。没有 `kernel_details.csv` 时仍可统计三轨 |
| `kernel_details.csv` | 可选。Name、Start Time(us)、Duration(us) | 仅用于热点。AICPU 调度跨度不能额外并入 HCCL |
| `step_trace_time.csv` | 放在导出目录，原生单位 µs。跨卡或跨轮优先选择 `rank_N/ASCEND_PROFILER_OUTPUT/` | 只能选择完整 Step。Rank 从路径或 DB 文件后缀读取，不能用 Device_id 代替 |
| `rank_timing.csv` | `python3 "$S/scripts/analyze_profile.py" "$RUN" --cluster --step 7 --rank-timing "$RUN/rank_timing.csv"` | 归档格式用秒，列为 `rank,step,stage_s,computing_s,communication_not_overlapped_s,free_s`，需满足 Stage 与三轨一致 |
| 单 Rank 的 Chrome Trace | `traceEvents` 或事件数组，`.json` 或 `.json.gz`。只读完整 X 事件和轨道元数据 | `ts` 和 `dur` 按微秒。可指定 `--start-us` 和 `--end-us` 绝对时间。默认只读 FSDP2 标记。二进制 pftrace、nsys-rep、原生 CUDA 内核时间分解不在支持范围 |
| 已分段归档 | `python3 "$S/scripts/replay_stages.py" "$STAGES" "$COMM" > "$OUT/replay.json"` | 校验输入的微步和互斥桶，不重新推断原始事件 |

`--step` 选完整回调范围。`--start` 与 `--end` 指定相对秒数，两种选择不能混用。`--scope` 是使用者提供的范围说明，不负责识别稳态。不要用首个 kernel 推算时间零点。`--inspect` 只检查 DB 与 CSV 目录，独立 trace 直接使用其读取脚本。

### 分母与校验

- DB 通过 `ENUM_OVERLAP_ANALYSIS_TYPE` 解码 `OVERLAP_ANALYSIS`。以整数 ns 在半开区间 [start, end) 上裁切并合并。三轨必须互斥、非空合计且没有内部缺口。额外检查 `Computing ∪ Communication = Computing ∪ 未掩盖通信` 的区间集合，时长相等还不够。
- 占比的分母是 Computing、Communication(Not Overlapped)、Free 三轨时长之和。Computing 包含重叠。`Overlapped = Communication − Communication(Not Overlapped)`，不能再相加。首尾缺口单列，不能擅自改名为 Preparing 或 Free。无有效三轨时停止。
- 有同一设备、同步号 CSV 时，逐个复核选区涉及的完整 Step 的计算、未掩盖通信、Free、通信与重叠。每项容差 1 µs。只有所有可用字段与按事件起点归步的计算吻合时才接受该替代口径，并记录 `by_event_start`。其他矛盾报错。`partial` 是部分复核，`unavailable` 是无可核验行。完整汇总绝不按比例推算子窗口。
- 只有确认同一采集、同一设备且进程或线程元数据明确标记为 `Overlap Analysis` 时才使用 `--overlap-pid`。此时只解析 Computing、Communication、Communication(Not Overlapped)、Free。Trace 无枚举表，缺少上述任一类别时拒绝计算占比。按事件流式解析，只保留相关标记和指定轨道。单条事件或单个顶层附加字段上限为 32 × 1024² 个字符。Host PID、设备 PID、Rank 不通用。无指定区间时，使用所选官方轨道的包络，只有 Host 时使用已识别标记的包络。
- 未掩盖通信不高于 10% 在参考范围，超过 10% 且不超过 20% 为观察区间，超过 20% 需关注。Free 达到 3% 需关注。阈值只用于筛查，按未舍入值判断。计算占比不评分，不等于 MFU。

### 微步与 Host

每个 STEP_TIME 内按时间排序。以 `Forward#` 或 `CheckpointFunction` 为前向线索，以 `autograd::engine::evaluate_function:` 为反向线索。落在反向标记内的前向线索视为重计算。首个微步从 Step 起点开始，后续从前次反向末尾或优化器调用后开始，止于本次反向末尾。仅保留完整标记对。该方法可能包含等待，缺标、流水交错和异步跨界时要用日志复核，不能自动宣称微步数等于累积步数。

`Optimizer.step` 仅表示核心更新调用。微步之外还可能有裁剪、归一化、通信收尾和同步。Host 的累计时间与同类并集分别展示，不能与设备时间或其他嵌套调用相加。

`segments` 将选区切分成互不重叠的前向、反向、优化器调用和其他时段。只在同一步内两次优化器调用紧邻同一段空白时记为 `between_optimizers`。相互冲突的范围标为 `ambiguous`，首尾缺少轨道覆盖的时间保留为 `unclassified_ns`。缺少可识别的完整微步和优化器时，不虚构阶段。旧字段 `phases` 仍提供 Host 范围线索，不能与 `segments` 相加。

`alltoallv_context` 只包含唯一追到 HCCL 提交的 AllToAllV。`parents` 是同线程包含下发点的部分框架标记，缺少标记时保留空列表。`exclusive_ns` 是选区内该组实例独占未掩盖通信，`in_micro_ns` 进一步按完整前反向窗口的交集裁切。只有完整前反向存在时才报告后者。这个视图与模块表、通信组表描述同一条时间线，不应再次求和。

### 多卡与对照

- 同轮同一步至少两个 Rank。按 Stage 比较，各分项独立展示。原生导出按 `Stage + Bubble ≈ 三轨合计` 复核，容差 3 µs。无 Bubble 列时要求 Stage 与三轨一致，不展示虚构的 Bubble。不同版本定义不一致需先确认，不能强改时间。
- 候选阈值为 2 ms、Stage 中位数的 5%、`3 × 1.4826 × MAD` 三者最大值，少于四卡不使用最后一项。MAD 为相对中位数的绝对偏差的中位数。严格超出才标候选。相同 Stage 下也可以有不同等待结构。
- `step_summary.py` 对给定步号集合计算中位数、MAD、最近秩 P95。每步权重相等。A/B 差值按同一步 B 减 A，再取差值的中位数。占比差使用百分点。拒绝重复和缺失步号。样本很少时 P95 接近最大值，不能外推到训练全程。相同步号无法自动证明负载一致。

### 回放格式

`STAGES` 是 JSONL，恰有一行含 `cycles` 列表。每项有 `index`（从 1 开始）、`start_s`、`backward_start_s`、`end_s`、`duration_s`，以及 `forward_metrics` 和 `backward_metrics`，内含 `COMPUTE`、`COMM_NOT_OVERLAP_COMP`、`FREE` 秒数。各段从零开始连续。`COMM` 是 JSON，包含 `cycles`（每项为 `index` 和 `partition`）、全窗 `partition`、`official_uncovered_s`、`window_end_s`。分桶键为 `group/op`，并发用 ` & ` 连接，未匹配用 `UNASSIGNED`。校验编号、边界、分项及汇总守恒。

## 四类诊断的补充取证

- `communication` 按通信组、操作、元素数、类型、框架上下文拆分。持续时间分位数只用完整调用，P95 用最邻近秩。长尾数量取完整时长至少 100 ms 的调用。单一实例独占时间剔除了所有其他活跃通信，同组同名并发也扣除。逐段独占按设备区间与阶段边界相交后累计。`uncovered_s` 表示涉及的未掩盖时间，跨行可能重叠。只有同规格同业务的独占可跨上下文相加。传输类型有效且同条记录大小、带宽均为正数才进入带宽统计。
- `workload.operators` 按选区裁切任务。总和、同名并集和 P95 分别计算。设备形状和类型取同一条记录的组合。元数据缺失时，`framework_signatures` 尝试从设备任务经 CANN 下发、同线程出队、唯一队列连接及入队，关联同族的框架首输入。只补候选中可唯一关联的实例。最多遍历并集时长前 32 组，每组最多 25,000 条，总计最多 40,000 条候选任务和 200,000 条相关框架记录。超过限制或存在歧义时保留原有信息。
- `workload.next_tasks` 只接受恰在 Free 结束点启动的唯一设备任务。未命名、并列或未采集的后继不强行归因。有效下发记录才计算空闲段在下发前、中、后的分布。`apis` 中的交集仅作定位线索。阶段标记不能作为入队阻塞的直接证据。
- `memory.peaks` 按单设备、组件、单位和选区统计，来自 `memory_record.csv` 或 `NPU_OP_MEM`。保留各峰值相对窗口起点的时刻。没有容量、OOM 或快照证据时不会自动判定显存受限。

