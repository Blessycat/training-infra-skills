---
name: training-numerics-debug
description: 定位 loss 尖刺、梯度异常、NaN 与 Inf，比较两轮训练日志或同输入的 PyTorch 前向、反向和更新切片。适用于精度回归及优化改动后的数值验证。
---

# 训练数值排查

优先直接读训练日志。`S` 为本 Skill 目录。默认不改训练代码、不运行作业。

```text
python3 "$S/scripts/debug.py" <日志或目录> [--rank <全局编号>] [--attempt <尝试号>]
python3 "$S/scripts/debug.py" <日志> --metric <指标> --history <观测点数> --factor <倍数>
python3 "$S/scripts/debug.py" <基线> --compare <对照> --atol <绝对容差> --rtol <相对容差> [--tensors]
```

## 缩小异常范围

1. [日志入口](scripts/debug.py)识别 TorchTitan、Megatron 风格文本、JSONL、gzip 和 Hugging Face Trainer 的 `trainer_state.json`。按文件、Rank 和重试保留最后一个有限观测及候选异常的来源。只有 epoch 且缺少更新编号的记录不能按步对齐。
2. 默认检查 loss、grad_norm、lr 和 loss_scale 的非有限值。尖刺由任务给定的 `--absolute` 或历史中位数倍数判定。报告首条可见异常之前与之后的学习率、缩放因子、裁剪或跳过更新记录。仅当日志实际提供相关信息时才讨论关联。稀疏日志不能证明具体哪次更新开始出错。
3. 双日志按共同步号比较，核对训练起点、输入、并行度、指标归约和打印精度。报告缺步与首个超差观测。结果只覆盖被打印的标量。已有指标 CSV 和实验对比报告可以直接用[曲线分析](scripts/spikes.py)，字段见[指标说明](references/metrics.md)。

## 定位到模块

需先确认短训权限。使用同一检查点、同一输入、同一微步、相同随机状态，选择少数可复现疑点的普通 PyTorch eager 模块。把[采集脚本](scripts/capture.py)及相邻的 `state_digest.py` 放在导入路径中。

```python
from capture import capture

with capture(model, batch, output_path, modules=module_names, step=step, rank=rank):
    loss = train_forward(model, batch)
    loss.backward()
    optimizer.step()
```

保留工程原本的梯度清零、缩放、裁剪和更新逻辑。每次、每个 Rank 单独使用新路径。上下文自动生成输入摘要、前向输出、输出梯度和直接参数更新切片，离开后撤销钩子。用同一比较命令加 `--tensors` 读取两份产物。顺序、输入摘要、形状或精度不同时先解决配对，具体判定见[切片比较](scripts/numeric.py)。

仅对齐采集到的位置。重算、融合、非本地分片、编译图或动态控制流可能改变调用顺序。采样会同步设备并记录数值，仅在隔离短训中启用。报告第一处超差、上一处一致记录和可复核行号，不能将首个可见差异直接判为根因。
