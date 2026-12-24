# 实现依据与适用范围

## 排查和特性边界

[MindSpeed 26.1.0 FSDP2 后端模型性能优化指南](https://www.hiascend.com/document/detail/zh/MindSpeed/2610/LLM/MindSpeed_LLM/docs/zh/pytorch/tuning/fsdp2_backend_performance_optimization.md) 给出整步三轨、通信与 Free 参考范围、四类排查与优化顺序。具体训练后端的参数名、支持版本和已启用路径需另行核对。不能将文档示例参数当作本次作业配置。

## 后端语义

- [PyTorch fully_shard API](https://docs.pytorch.org/docs/main/distributed.fsdp.fully_shard.html) 说明参数分组、reshard、梯度同步与预取。实际分析先确认所用 PyTorch 版本。
- [FSDPParamGroup 标记实现](https://github.com/pytorch/pytorch/blob/main/torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py) 用于核对 `_with_fqn`、`all_gather`、`post_backward_reduce` 和预取作用域。内部标记不是稳定协议。
- [FSDPState](https://github.com/pytorch/pytorch/blob/main/torch/distributed/fsdp/_fully_shard/_fsdp_state.py) 和上面的参数组实现分别展示手动和默认反向预取如何进入同一种标记。要区分策略，仍需核对运行时配置。
- [TorchTitan 的 FSDP 说明](https://github.com/pytorch/torchtitan/blob/main/torchtitan/distributed/FSDP.md)、[并行拓扑](https://github.com/pytorch/torchtitan/blob/main/torchtitan/distributed/parallelism_context.py)、[可观测性](https://github.com/pytorch/torchtitan/blob/main/torchtitan/observability/README.md) 用于核查 HSDP、分片网格和采集格式。不同训练分支的开关以该次运行实现为准。

## Ascend 数据

- [Torch NPU 框架记录解析](https://github.com/Ascend/pytorch/blob/master/torch_npu/profiler/analysis/prof_view/prof_db_parse/_fwk_api_db_parser.py) 用于核对使用任务队列时的框架索引和 CANN 连接关系。拷出配对和冲突处理是本仓库针对可见字段的保守规则。
- [Torch NPU 汇总实现](https://github.com/Ascend/pytorch/blob/master/torch_npu/profiler/analysis/prof_view/_trace_step_time_parser.py) 提供按事件起点归步、重叠、Stage、Bubble 和 Preparing 的一种导出口径。
- [Ascend PyTorch Profiler 指南](https://github.com/Ascend/pytorch/blob/master/docs/en/developer_notes/ascend_pytorch_profiler_user_guide.md) 与 [msprof 数据库字段](https://github.com/mindstudio-docs/master/blob/master/msprof/docs/zh/user_guide/profile_data_file_references_db.md) 用于区分框架索引、CANN 连接 ID 和设备通信事件。

## 工作流参考

- [NVIDIA OmniPerf 初诊](https://github.com/NVIDIA/omniperf/blob/main/.agents/skills/diagnose-perf/SKILL.md)、[采集](https://github.com/NVIDIA/omniperf/blob/main/.agents/skills/profiling/SKILL.md)、[轨道解析](https://github.com/NVIDIA/omniperf/blob/main/.agents/skills/nsys-analyze/SKILL.md) 面向仿真工作负载。本工具借鉴按证据分流、分离诊断与基准测量、分段比较的方法，没有沿用仿真帧阈值。
- [TorchTitan-NPU 训练 Profiling 方案与评审讨论](https://gitcode.com/cann/torchtitan-npu/pull/1411) 提供了截断输入、关联歧义和独立 CLI 回归的案例。这里将其作为公开讨论参考，无需安装该插件，不假定其已经合入。

这些来源用于解释字段与设计取舍。报告颜色、样例筛选、优先级和自动关联条件为本工具的实现选择。
