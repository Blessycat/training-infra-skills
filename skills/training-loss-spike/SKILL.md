---
name: training-loss-spike
description: 从 TensorBoard 标量导出、逐步指标 CSV 或两轮对比报告中找首个 NaN、Inf 或偏离历史中位数的尖刺。只定位异常区间。
---

# Loss 与梯度尖刺定位

一条训练曲线突然跃升时先确认测量口径、发生更新和之前的稳态。单侧日志即可。

## 直接试用

在仓库根目录运行。单独安装时，把 `S` 换成该 Skill 的目录。示例只使用合成数据。

```bash
S=skills/training-loss-spike
python3 "$S/scripts/spikes.py" "$S/examples/metrics.csv" --metric grad_norm --history 3 --factor 4
```

CSV 需要 step 和指定指标，TensorBoard 导出的 `Step,Value` 选择 `--metric Value`。训练对比的 JSON 报告加 `--side a` 或 `--side b`，只读取共同窗口。仅分析一条不含重试的曲线。

## 怎么分析

1. 根据训练阶段选择历史长度和放大倍数。使用前面连续有限观测的中位绝对幅值，不使用当前或未来值。
2. 历史中位数为零时不做倍数判断，可用 `--absolute` 指定绝对幅值上限。非有限值独立报告。
3. 按报告中的原始行号核对换数据、恢复、学习率、动态 loss scale 和跳步记录。

## 交付与限制

历史窗口按观测条数计数。日志缺步时只能给出首次可见异常。没有超过阈值不能说明训练已收敛。

有相同输入的逐层记录再用 `training-numerics-diff`，已有 msProbe 监控则使用专项分析。

参考 [spike-root-cause-analysis](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/accuracy/spike-root-cause-analysis/SKILL.md)
