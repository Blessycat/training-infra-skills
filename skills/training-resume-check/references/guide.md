# 单步恢复核验

对照两次训练时，先用主入口分析已有 Checkpoint 或日志。只有确实需要验证首次更新，且训练环境允许短训时，才使用[采集上下文](../scripts/capture_step.py)。将同目录的 `state_digest.py` 一起放在导入路径中。

```python
from capture_step import record_step

with record_step(output_path, model, optimizer, batch, boundary=step,
                 resumed=restore_completed, scheduler=scheduler, scaler=scaler,
                 cursor=data_cursor):
    train_one_update(batch)
```

- 连续分支在完成第 N 次更新后，恢复分支在同一边界的状态加载完成后，各取下一次实际输入再进入上下文。`restore_completed` 来自工程实际的恢复结果。工具不会自行加载或改写状态。
- 确认一次提交只调用一次优化器 step。显式传递完整有序输入、学习率调度器、缩放器和可用的数据游标。多次梯度累积时传入整个更新使用的有序微批。GradScaler 跳步或调用次数不符时不会生成完整报告。
- 使用新文件名，后缀为 `.json`，每个 Rank 一个。采集器计算参数、优化器、Python 和 PyTorch 随机状态、当前 CUDA 设备及输入的摘要。未传入的可选对象、其他随机数库和其他 Rank 不在结论范围。对分布式分片先核实 state_dict 的通信和内存成本。只支持普通、本地可读的稠密张量。
- 运行 `python3 "$S/scripts/check.py" <连续采集文件> <恢复采集文件> --json`。采集顺序、输入、优化器矩和更新后的权重有差异时，分别确认数据游标、状态恢复和数值路径。仅验证本次提交，不外推到长训。
