# 批次检查结果

`batches` 按输入顺序列出每个批次。`line` 为原 JSONL 行号，`batch_size` 为第一个输入字段的首维长度。`shapes` 记录规则数组各维长度，变长数组的形状为 `null`。`elements` 记录各字段的标量元素数。

| 标识 | 含义 |
| --- | --- |
| `missing_or_not_array` | 指定字段缺失或不含批量轴 |
| `empty_batch`、`empty_field` | 批量大小为零，或数组没有标量元素 |
| `batch_axis`、`unexpected_batch_size` | 字段首维不一致，或偏离声明的批量大小 |
| `ragged` | 字段内部形状不一致，且未声明允许变长 |
| `null`、`nonfinite` | 存在空值、NaN 或无穷值 |
| `mask_shape`、`nonbinary_mask` | 损失掩码形状不匹配或掩码值不符合二值约定 |
| `no_active_targets` | 按给定掩码和忽略值过滤后没有参与损失的目标 |

`active_targets` 统计目标元素。分类任务中可以是标签数量，回归任务中可以是标量输出数量。该统计不包含权重归一化、分布式归约或模型内部对目标的再次处理。未声明的忽略值不会自动生效。

脚本只检查用户选择的数组字段。数据类型、标签取值域、输入与目标的语义对应需对照实际模型检查。
