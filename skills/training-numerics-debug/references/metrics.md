# 输入与判定方法

## 输入

| 格式 | 读取规则 |
| --- | --- |
| CSV | 默认步号列为 `step` 或 `Step`，可用 `--step-field` 指定。`--metric` 指定数值列。TensorBoard 标量 CSV 的数值列通常为 `Value` |
| JSONL、NDJSON | 扩展名为 `.jsonl` 或 `.ndjson`。每行一个对象，步号、指标和分组字段位于顶层 |
| 训练对比报告 | `--side a` 或 `--side b` 选择 `training-run-compare/v1` 中的一侧。只包含共同更新，行号对应原日志 |

`--group-by` 可以出现多次。按这些字段的组合独立维护历史，文件可交错写入。每个分组内步号必须严格递增。多次进入同名阶段时需使用能区分各段的编号。未指定分组时整份输入作为一条曲线。

## 判定

1. 非有限值记为 `nonfinite`，并仅清除当前曲线的历史。后续观测重新建立基线。
2. 指定 `--absolute` 时，绝对值严格超过上限记为 `absolute`。
3. 同时指定 `--history N --factor K` 时，取之前 N 个有限观测的绝对值中位数。历史不足或中位数为零时跳过倍数规则。绝对值严格大于 K 倍中位数记为 `relative`。
4. 同一记录只报告优先级最高的类别。当前值在判断后才进入历史窗口。之前触发阈值的有限观测会保留。窗口按记录条数计算，脚本不推断缺失期间的数值。

`events` 按输入顺序排列。`group` 标明独立曲线，`line` 为行号，`previous` 为同一连续区间中前一条有限观测。它也可能超限。不同曲线间的文件顺序不能用来判定因果先后。

[合成输入](../examples/metrics.csv) · [msagent 有逐层监控时的专项方法](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/accuracy/spike-root-cause-analysis/SKILL.md)
