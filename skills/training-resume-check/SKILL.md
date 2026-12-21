---
name: training-resume-check
description: 将连续运行与断点恢复的状态摘要逐项对照，核实样本、梯度累积、学习率、优化器和下一次参数更新。用于读档成功但训练轨迹异常的场景。
---

# 断点续训核验

连续对照和恢复实验从同一初始条件出发。取刚完成第 N 次提交后的状态，并同时记录第 N+1 次更新。只读取两份状态摘要，不反序列化模型。

## 直接试用

在仓库根目录运行。单独安装时，把 `S` 换成该 Skill 的目录。示例只使用合成数据。

```bash
S=skills/training-resume-check
python3 "$S/scripts/resume.py" "$S/examples/continuous.json" "$S/examples/resumed.json"
```

需要两份 [状态样例](examples/continuous.json) 格式的 JSON。此工具核验严格、同规模、同边界的可复现续训，状态摘要由框架或实验记录提供。

## 怎么分析

1. 先确认恢复端确实加载了预期的保存边界。检查点目录存在无法证明这件事。
2. 按照数据分片顺序汇总下一批样本标识，核对累积位置、步号和学习率。
3. 检查更新前的参数、优化器矩与精度、随机数状态和更新后参数。`--json` 给出缺项与差异字段，不回显权重或样本。

## 交付与限制

分别报告加载记录、进度衔接、下一次更新。未记录的项为未知，任一必要条件不成立就不报告更新等价。严格模式下发现摘要有差异，只能证明记录不同。

样本不一致先用 `training-sample-audit`。同样本出现数值偏差再进入 `training-numerics-diff`。扩缩容、允许重放或只加载权重时改用对应恢复约定。

[输入约定与反例](references/guide.md)　参考 [TorchTitan 优化器矩精度回归案例](https://github.com/pytorch/torchtitan/pull/4615)
