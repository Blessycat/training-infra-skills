# 状态比较范围

[状态读取器](../scripts/checkpoints.py)支持单个 PyTorch 状态字典、文件系统 DCP、Hugging Face Trainer 保存目录和 Safetensors。核对 `boundary` 与 `after` 时同时查看键名、分组、两侧缺项和布局信息。分组按常见键名解析，未识别的自研字段回到保存代码核实。

| 结果 | 可以交付的结论 |
| --- | --- |
| `different_contract` | 更新编号、规模、保存布局或格式不同。先查是否有预期转换 |
| `different` | 已读字段存在差异。定位最早的状态变化及键名 |
| `partial` | 只覆盖部分字段，缺少可比信息 |
| `recorded_state_match` | 所比字段一致，仍需核对恢复逻辑和下一次实际输入 |
| `unverified` | 日志可以表明打印值和事件顺序，不能单独证明状态完整 |

已有运行日志时可用 `--log-a` 和 `--log-b` 补充核对。使用相同路径只属于读取器自检。按位变化不一定超过训练允许的数值容差。


日志、Trainer 进度和已生成的采集记录只需要标准库。状态值比较需要可信且及时更新的 PyTorch 2.6+ 与 NumPy。Safetensors 取值还需 safetensors。`torch.load` 仅以 `weights_only=True` 映射到 CPU，遇到自定义对象不回退。仅处理可信来源，并核实主机内存。

[分布式读取器](../scripts/dcp.py)将文件系统 DCP 元数据解析成数据记录，核对分片索引与字节范围，逐条读取同布局的普通归档。`--max-entry-mib` 限制单条序列化记录大小，默认 2048 MiB。存储插件、压缩变换、特殊对象和跨布局重分片需使用匹配的 [PyTorch DCP 环境](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html)。
