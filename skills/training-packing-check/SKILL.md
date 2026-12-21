---
name: training-packing-check
description: 专用于因果语言模型的独立文档序列打包。输入须包含明确的 cu_seqlens、输入 token 和标签。检查跨文档预测、标签移位、填充监督和可选的位置重置。
---

# 因果语言模型的序列边界检查

仅在训练目标要求不同文档独立预测，且多个序列共享同一输入时使用。样本消费次数、普通批次字段和分类标签不需要此检查。若模型允许跨文档连续预测，以下边界规则不适用。

## 确认损失定义

- 读取当前数据整理函数和损失计算位置。明确谁执行 next-token 移位、标签忽略值、文档边界与填充方向。若信息不足，只报告需要核实的约定。
- `shifted` 表示输入侧已将目标向前移动一位。每个文档的最后一位不能监督下一个文档的首 token。
- `unshifted` 表示模型内部执行移位。核查后续文档的首标签是否被忽略。提示词或其他位置允许按任务策略掩蔽。

## 输入与执行

JSONL 每行含一维 `input_ids`、`labels` 和 `cu_seqlens`。累计边界从零开始，最后一项是右填充之前的有效长度。仅在确认位置编号应当重新从零开始时，提供 `position_ids` 和 `--reset-positions`。分片输入需先恢复完整边界。

```text
python3 "$S/scripts/packing.py" <文件> --labels <shifted|unshifted> [--ignore 忽略值] [--reset-positions] [--json]
```

报告记录行、目标位置和违反的规则，区分跨文档预测、目标值不一致、填充区参与损失和没有有效监督。结果覆盖标签及位置定义。注意力实现是否隔离文档仍需查算子输入和实际执行路径。

[输入样例](examples/packs.jsonl) · [上游序列打包流程](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/a89b593f49059f0ec0213fdaeac072c6b545c12d/skills/nemo-mbridge-perf-sequence-packing/SKILL.md)
