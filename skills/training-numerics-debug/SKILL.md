---
name: training-numerics-debug
description: 定位训练 loss 或梯度异常，比较同一输入在两次运行的前向、反向和更新差异。
---

# 训练数值排查

以最后一次正常记录和首次异常记录为界，核实学习率、梯度裁剪、损失缩放和跳过更新。对照[指标说明](references/metrics.md)，用[尖刺检测](scripts/spikes.py)筛选候选区间。已有相同输入、参数起点和模块调用顺序时，用[数值比对](scripts/numeric.py)找出首个可见差异。
