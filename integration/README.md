# 集成测试

测试在临时目录运行。仓库只保存训练程序和断言，生成的权重、Trace、转储与运行日志均留在测试环境。

## PyTorch CPU

[测试工作流](../.github/workflows/check.yml)固定 Python 3.11、PyTorch 2.8.0 CPU、NumPy 2.2.6、safetensors 0.5.3 和 PyYAML 6.0.2。集成测试在同一测试节点上启动两个训练进程，使用 Gloo 回环通信运行仓库自带的微型训练任务。常规离线分析不会启动训练。

```text
python3 -B -m unittest discover -s integration -v
```

| 测试 | 验证内容 |
| --- | --- |
| [分布式训练](test_distributed.py) | 通过 torchrun 启动两个进程，执行 FSDP2 前向、反向和优化器更新，核对启动参数、原始日志、逐步时间、FSDP2 模块标记和分布式状态。比对同次更新的两种日志写法和时间单位。单步和跨 Rank 按自定义步标记读取，再用相同时间边界核对 FSDP2 窗口 |
| [训练产物](test_torch.py) | 实际读写权重和优化器状态，核对恢复后首次更新、截断分片、Trainer 状态缺项、数值采样与路由计数 |

## 上游兼容性

GitHub Actions 在独立目录检出固定版本的公开文件。测试只读这些文件，不执行上游工程。

- [陌生工程入口](check_sources.py)读取 [nanoGPT](https://github.com/karpathy/nanoGPT/blob/3adf61e154c3fe3fca428ad6bc3818b27a3b8291/train.py)、[ImageNet](https://github.com/pytorch/examples/blob/acc295dc7b90714f1bf47f06004fc19a7fe235c4/imagenet/main.py)、[Accelerate](https://github.com/huggingface/accelerate/blob/b68a944facaa1462d92ec05b88e9f9215dc0628d/examples/nlp_example.py) 的训练源码，核对更新位置、调度器调用和未确认的运行信息。仅验证源码定位，不推断运行成功。
- [TorchTitan 启动与配方](check_upstream.py)核对[上游启动脚本](https://github.com/pytorch/torchtitan/blob/78e711b483c3bdd2085d59c6f399cd03500f328e/run_train.sh)中的调试与正常训练分支。核对所选分支的 Python 配方、并行参数与未能静态推断的动态字段。
- [通信转储检查](check_flight.py)使用 [NVIDIA Resiliency Extension 的公开测试转储](https://github.com/NVIDIA/nvidia-resiliency-ext/tree/61803bca472b8554424a475fac44bb5623981304/tests/attribution/unit/fr_traces/gpu_error_1st)，验证二进制读取、16 个 Rank、跨组序号配对与完成状态。

[自定义日志测试](../tests/test_project_logs.py)覆盖原始文本、嵌套 JSONL、压缩表格、重试标识和两个版本的字段对照。脚本测试不替代[逐项任务验收](../workflows/review.md)。

## 范围

CPU 任务验证训练工程与工具的接口及分析语义。GPU 和 NPU 的实际性能、NCCL 链路带宽、CUDA 分配器采集开销、昇腾设备关联及预取收益均需在对应硬件上另行验证。
