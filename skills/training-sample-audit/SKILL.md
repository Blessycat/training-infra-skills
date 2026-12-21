---
name: training-sample-audit
description: 对比负载均衡、打包重排或续训前后的每个更新窗口，找出样本漏用、重复、换序和有效监督量变化。支持多 DP 分片与微批。
---

# 逐更新样本守恒检查

换了采样器或做 Packed Balance，先核对同一更新究竟消费了哪些样本。选同一训练阶段、同一数据版本下的两份已提交更新。

## 直接试用

在仓库根目录运行。单独安装时，把 `S` 换成该 Skill 的目录。示例只使用合成数据。

```bash
S=skills/training-sample-audit
python3 "$S/scripts/samples.py" "$S/examples/a.jsonl" "$S/examples/b.jsonl" --dp-a 2 --dp-b 2
```

JSONL 每行一个独立 DP 分片上的微批。`update`、`dp` 为整数，`ids` 是按消费顺序排列的样本标识，`micro` 默认 0，可选 `effective_tokens`。只保留一份 TP、PP、CP 副本，输入前先替换敏感标识。

## 怎么分析

1. 先按更新对齐，再按 DP 编号和微批排序。检查进程是否到齐，微批编号应从零连续。
2. 用多重集合保留重复次数，分别报告只有重排、样本内容变化、监督总量变化。不同 DP 数也可以按全局样本比较。
3. 结合训练约定判断是否允许换序。样本分配变化仍可能影响随机数和损失归一化。

## 交付与限制

报告最早有差异的窗口、缺少或多出来的样本次数。示例截断展示标识，完整事件留在输入。固定累积步数时加 `--micro-a 4 --micro-b 4`，数字按每侧实际情况填写。即使两份记录同时缺少最后一个微批，也会被列为不完整。省略时仅检查已有编号中的空洞，无法排除尾部缺失。

只有监督量变化时查 `training-packing-check`。恢复后首先漏用样本时查游标和 `training-resume-check`。

参考 [Megatron Bridge 序列打包](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/a89b593f49059f0ec0213fdaeac072c6b545c12d/skills/nemo-mbridge-perf-sequence-packing/SKILL.md)
