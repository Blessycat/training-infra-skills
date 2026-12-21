---
name: training-numerics-diff
description: 对齐同一输入的两份小张量记录，按模块、阶段、调用序号和输出槽找首个可见数值分叉。用于融合算子、新并行实现或优化器改动后的精度排查。
---

# 前向、反向与更新数值比对

只拿到 loss 曲线时先用 `training-run-compare` 缩小范围。有同输入同顺序的张量切片后，再从这里找最早可见分叉。已有 msProbe compare 表则直接使用对应上游分析工具。

## 直接试用

在仓库根目录运行。单独安装时，把 `S` 换成该 Skill 的目录。示例只使用合成数据。

```bash
S=skills/training-numerics-diff
python3 "$S/scripts/numeric.py" "$S/examples/ref.jsonl" "$S/examples/new.jsonl" --atol 1e-5 --rtol 1e-4
```

每行记录一个小张量或确定性切片，`shape` 是该切片的形状，`values` 是展开后的数值。`input_id` 指两轮共用的初始输入与训练状态标识，不按数值近似去猜配对关系。

## 怎么分析

1. 先核对样本、精度、初始权重、精度策略和随机性。参考值放在左侧。
2. 按原始执行顺序核对 step、微步、Rank、前反向、模块、调用次数和槽位。标识错位时在此停下，不跳过错位去找同名算子。
3. 误差按 `abs(candidate - reference) <= atol + rtol × abs(reference)`。非有限值单列。对照输出行号和第一个异常元素，查看上一处一致记录。

## 交付与限制

只证明提供的这段执行和这些元素。不同精度或形状、重复键、缺失记录都不能按一致处理。首次可见差异并不等于根因。

优先复核该调用的输入。换过融合算子时，补齐可信参考、同精度旧实现和新实现的前向、所有相关反向与一次更新。

参考 [TorchTitan-NPU 逐算子数值比较](https://github.com/cann-framework/torchtitan-npu/blob/d658d78ee900f62f73255f75e302ee9eedc50ac1/.agents/skills/numerics-debugging/SKILL.md) · [compare-result-analyzer](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/accuracy/compare-result-analyzer/SKILL.md)
