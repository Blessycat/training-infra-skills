# PyTorch 数值切片

需先确认短训权限。使用同一检查点、同一输入、同一微步、相同随机状态，选择少数可复现疑点的普通 PyTorch eager 模块。把[采集脚本](../scripts/capture.py)及相邻的 `state_digest.py` 放在导入路径中。

```python
from capture import capture

with capture(model, batch, output_path, modules=module_names, step=step, rank=rank):
    loss = train_forward(model, batch)
    loss.backward()
    optimizer.step()
```

保留工程原本的梯度清零、缩放、裁剪和更新逻辑。每次、每个 Rank 单独使用新路径。上下文自动生成输入摘要、前向输出、输出梯度和直接参数更新切片，离开后撤销钩子。用主入口的比较命令加 `--tensors` 读取两份产物。顺序、输入摘要、形状或精度不同时先解决配对，具体判定见[切片比较](../scripts/numeric.py)。

仅对齐采集到的位置。重算、融合、非本地分片、编译图或动态控制流可能改变调用顺序。采样会同步设备并记录数值，仅在隔离短训中启用。报告第一处超差、上一处一致记录和可复核行号，不能将首个可见差异直接判为根因。
