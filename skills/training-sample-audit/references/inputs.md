# 样本消费记录

输入为 UTF-8 JSONL。每行代表某次已提交更新中的一个逻辑微批。全局汇总和分片记录分别导出，禁止在同一文件中混用。脚本不加载数据集，也无法从文件顺序恢复跨进程的先后关系。

| 字段 | 约定 |
| --- | --- |
| `update` | 非负整数，表示已提交的优化器更新编号 |
| `ids` | 有序的稳定标识数组，元素为字符串或整数。两侧保持相同类型。一个 ID 可出现多次 |
| `count` | 非负整数。缺少 `ids` 时必填，两者都有时必须等于数组长度 |
| `dp` | 独立数据分片从零开始的编号。全局记录省略。分片记录需指定对应的 `--dp-a` 或 `--dp-b` |
| `micro` | 当前更新、当前分片内从零开始的微批编号，省略时为 0 |
| `effective_tokens` | 可选的实际有效 token 数。无此概念时省略，未知值不会按 0 处理 |

`--micro-a` 和 `--micro-b` 仅用于已知每个分片固定微批数的情形。省略时仅能识别编号中的空洞，不能识别缺失的尾部。`--updates FIRST LAST` 明确要求范围内每个更新都有记录，按间隔采样的日志应按实际观测解释。

## 结果解释

- `window.a` 和 `window.b` 为整个区间的统计。`repeated_occurrences` 是每个 ID 除第一次外的出现次数之和。有放回采样、分片补齐或跨轮次复用都可能产生重复。
- `window.comparison` 以 A 为参照记录 B 的计数差。`missing` 和 `extra` 按 ID 的出现次数计算，不代表已经认定丢样或误读。`count_delta` 和 `effective_delta` 均按 B 减 A 计算。
- `updates` 保留每次更新和原文件行号。`redistributed` 表示 ID 和次数一致但分片、微批或分片内顺序不同。`counts_only` 表示观测数相同且缺 ID。比较记录中 `first_changed` 表示首个样本次数或有效监督量差异，分配差异另列在 `layout_changes`。
- `incomplete` 列出单侧缺步或分片、微批不完整的更新。`missing_ranges` 列出要求连续记录但完全缺失的区间。存在缺口时 `window` 为 `null`。两侧都没有 ID 时，不能判断漏读、重复或顺序。
- ID 明细最多列出各五个差异标识。使用稳定的脱敏 ID，保留输入域内的重复关系。

采样行为取决于具体实现。PyTorch 的[有放回采样](https://github.com/pytorch/pytorch/blob/b42b51a1b38ef2e68d0a444e69f1476b9339e108/torch/utils/data/sampler.py)和[分布式分片尾部处理](https://github.com/pytorch/pytorch/blob/b42b51a1b38ef2e68d0a444e69f1476b9339e108/torch/utils/data/distributed.py)可用于核对相应配置。
