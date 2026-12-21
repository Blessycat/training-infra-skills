# 严格对照与已有记录的字段

常规入口[直接读取训练日志](../scripts/experiment.py)，条件文件为可选项。这里列出已有的 `compare.py` 严格模式和可复用的记录格式。

在仓库根目录执行。安装单个 Skill 时，改用自己的目录。命令只读取指定文件，默认打印中文表格。加 `--json` 以保存逐步记录。加 `--html` 输出单文件报告。两者互斥。另选新输出文件，避免覆盖旧结果。

```bash
S=skills/training-run-compare
python3 "$S/scripts/compare.py" "$S/examples/base.txt" "$S/examples/candidate.txt"
```

## 工作量单位

`effective_samples` 和 `effective_tokens` 为可选的非负整数，分别表示本次更新在全局实际消费的有效样本数和有效 token 数。两侧使用相同单位。文本和 JSONL 均可携带这些字段。

只有一种计量单位时自动选择。同时存在两种单位时，使用 `--work-unit samples` 或 `--work-unit tokens` 选定主要吞吐指标。两侧单位不同或任一侧没有选定单位时不能计算吞吐变化。两种指标都存在时，额外计数的差异和缺失仍列在可比性检查中。

JSON 输出的 `work_unit` 声明主要单位。统计分别存于 `samples_per_second`、`tokens_per_second` 和对应的 `device_hours_per_million_samples`、`device_hours_per_million_tokens`。无记录时对应值为 `null`。

## 普通文本

支持一行一个优化器更新的 TorchTitan 风格日志，含 ANSI 颜色、科学计数和千位分隔。每条记录包含更新编号及至少一项指标。

```text
[rank0] step: 2 loss: 2.1 grad_norm: 0.7 memory: 32.8GiB(40%) tps: 2,048
[rank0] elapsed_time_per_step: 120ms
```

- `elapsed_time_per_step` 需要 s 或 ms。单独成行时只接到上一行同 Rank、同区段、尚未计时的更新。进程交错或夹杂其他日志时不会向前搜索。`seconds` 表示本次更新的秒数。
- 日志的 `tps` 可能是单卡吞吐或打印区间的统计值。脚本只展示它，不乘以卡数。`memory` 读取 GiB 数字，最大值也只代表记录中的观测。
- `effective_samples`、`effective_tokens`、`phase` 和 `attempt` 是可选扩展字段。不要假定框架原生打印它们。跳过 `validate step:`、`validation step:`、`eval step:` 和 `aux_loss step:`。
- 有多个进程时用 `--rank-a 0 --rank-b 0`。没有标记的单进程文件不要加 Rank 参数。多进程混写且标记缺失时先按来源拆分。两侧 Rank 不同或仅有一侧带标记时，允许观察数值，性能判断保留为证据不足。两份无标记的单进程输入需自行确认相同统计视角。
- 显式 `attempt` 内步号必须递增。未标注时每个 Rank 从区段 0 开始，步号不增就开新段，要求显式选择，例如 `--attempt-a 0 --attempt-b 1`。区段是候选边界，重复打印也可能分段。

## 规范化 JSONL

其他框架可转换成 UTF-8 `.jsonl` 或 `.ndjson`。每行一个对象，含非负整数 `step` 和至少一个指标。缺失时省略字段。未知键、重复键或错误类型会报错。只选取训练更新，其他调度日志留在原文件。

```json
{"rank":0,"attempt":1,"step":2,"phase":"steady","loss":2.1,"grad_norm":0.7,"memory_gib":32.8,"seconds":0.12,"effective_tokens":16384}
```

`phase` 支持 `steady`、`warmup`、`checkpoint` 和 `other`。显式非稳态记录始终排除。无标签行允许展示，没有明确窗口时不能认定稳态。`--steps FIRST LAST` 表示你已核实的连续稳态更新，含两端。缺步时不会插值。每 N 步才打印的一次区间平均或累计值不可直接换成逐步耗时。只有逐步工作量和逐步时间来自同一窗口，才能用来评估单步收益。

## 对照条件

参见[对照示例](../examples/controlled.json)。`--facts` 只读取 JSON。字段均可省略，未知信息请留空缺，禁止用相同占位文字冒充两次实测一致。

| 在 a 和 b 内分别填写 | 怎样核对 |
| --- | --- |
| `hardware`、`devices` | 硬件型号与拓扑标识、实际使用的固定卡数。卡数为正整数 |
| `workload` | 标识对比中的数据版本、采样范围、工作量和目标定义。应能追溯到原始批次 |
| `precision`、`controls` | 精度和其余受控条件。包括起点、配置、数据处理和软件环境，扣除本次唯一实验变量 |
| `path_verified` | 用调用计数、运行日志或 trace 确认目标路径实际执行后才填 true。已经发现回退时填 false |
| `samples_per_update`、`tokens_per_update` | 仅在每一步已核实为同样的正整数时填写。与日志逐步记录冲突会失败 |

顶层 `min_gain_pct` 用百分数表示，例如 5 代表至少提高 5%。`loss_atol` 和 `grad_norm_atol` 为有限非负绝对容差。`memory_limit_gib` 为候选记录的显存上限。按实验事先约定，未指定就不判该项通过。
