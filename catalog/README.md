# 按手头材料选用外部工具

本仓的基础离线分析使用 Python 标准库，训练状态读取和采集依赖相应框架。下列链接指向对应提交的原始 Skill 和项目许可文件，供选用与核对。脚本、模型、设备、环境与权限按各项目要求准备。链接可访问不代表当前环境已安装，也不代表这些外部工具通过了本仓 CI。

使用昇腾时，可查阅 [msagent 专项工具目录](msagent.md)。两份清单有交集，引用数量不计入本仓 Skill 数量。

## 按输入选择现成工具

先检查已有环境、目标项目和数据格式。以下 13 项保留原维护关系。

| 上游 Skill | 项目与许可 | 何时适用，以及结论的范围 |
| --- | --- | --- |
| [ascend-profiler-data-validation](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/profiler/ascend-profiler-data-validation/SKILL.md) | Ascend/msagent · [MulanPSL-2.0](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/LICENSE) | 在读 Ascend 采集前确认导出完整性。跨 Rank 结论需要逐一核对目标进程。 |
| [ascend-communication-analysis](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/profiler/ascend-communication-analysis/SKILL.md) | Ascend/msagent · [MulanPSL-2.0](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/LICENSE) | 输入为对应采集的 HCCL 记录。核对同组同次通信和等待事件，缺对端时不推断跨卡因果。 |
| [ascend-cluster-fast-slow-rank-detector](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/profiler/ascend-cluster-fast-slow-rank-detector/SKILL.md) | Ascend/msagent · [MulanPSL-2.0](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/LICENSE) | 有集群级材料时筛选快慢 Rank。提示候选后再按同一次通信核验。 |
| [ascend-npu-snapshot-analyzer](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/profiler/ascend-npu-snapshot-analyzer/SKILL.md) | Ascend/msagent · [MulanPSL-2.0](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/LICENSE) | 有可信 NPU 分配快照再查瞬时峰值、碎片和 OOM。普通报错日志先看故障时间线。 |
| [nemo-mbridge-memory-snapshot-analysis](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/a89b593f49059f0ec0213fdaeac072c6b545c12d/skills/nemo-mbridge-memory-snapshot-analysis/SKILL.md) | NVIDIA-NeMo/Megatron-Bridge · [Apache-2.0](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/a89b593f49059f0ec0213fdaeac072c6b545c12d/LICENSE) | 用户有可信 CUDA 快照时使用上游。没有 Step 标记就不做逐步定位。 |
| [cuda-graph-trace-compaction](https://github.com/pytorch/torchtitan/blob/78e711b483c3bdd2085d59c6f399cd03500f328e/.claude/skills/cuda_graph_trace_compaction/SKILL.md) | pytorch/torchtitan · [BSD-3-Clause](https://github.com/pytorch/torchtitan/blob/78e711b483c3bdd2085d59c6f399cd03500f328e/LICENSE) | CUDA Graph 时间线阅读困难时生成查看副本。保留原始 Trace 做测量。 |
| [fr-analysis](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/61803bca472b8554424a475fac44bb5623981304/src/nvidia_resiliency_ext/skills/nvrx-attr/fr-analysis/SKILL.md) | NVIDIA/nvidia-resiliency-ext · [Apache-2.0](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/61803bca472b8554424a475fac44bb5623981304/LICENSE.txt) | PyTorch NCCL Flight Recorder 转储。需匹配的 NVRx 主包，独立复制脚本不能工作。 |
| [compare-result-analyzer](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/accuracy/compare-result-analyzer/SKILL.md) | Ascend/msagent · [MulanPSL-2.0](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/LICENSE) | 输入是 msProbe 的 compare 结果表。原始 dump 需要相应的读入路径。 |
| [spike-root-cause-analysis](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/accuracy/spike-root-cause-analysis/SKILL.md) | Ascend/msagent · [MulanPSL-2.0](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/LICENSE) | 已有梯度尖刺的监控资料时排查。稀疏的 loss 日志只能确定可见区间。 |
| [fake_distributed_backend](https://github.com/pytorch/torchtitan/blob/78e711b483c3bdd2085d59c6f399cd03500f328e/.claude/skills/fake_distributed_backend/SKILL.md) | pytorch/torchtitan · [BSD-3-Clause](https://github.com/pytorch/torchtitan/blob/78e711b483c3bdd2085d59c6f399cd03500f328e/LICENSE) | 目标版本支持时模拟并行拓扑和逻辑切分。需要独立运行授权，结果不能代表真实链路速度。 |
| [parity-testing](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/a89b593f49059f0ec0213fdaeac072c6b545c12d/skills/parity-testing/SKILL.md) | NVIDIA-NeMo/Megatron-Bridge · [Apache-2.0](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/a89b593f49059f0ec0213fdaeac072c6b545c12d/LICENSE) | 仅在 HF 与 Megatron-Bridge 之间验证权重映射和前向。不能代替梯度及更新核验。 |
| [verl-e2e-testing](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/a89b593f49059f0ec0213fdaeac072c6b545c12d/skills/verl-e2e-testing/SKILL.md) | NVIDIA-NeMo/Megatron-Bridge · [Apache-2.0](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/a89b593f49059f0ec0213fdaeac072c6b545c12d/LICENSE) | 有对应版本的 verl 和 Bridge 时按需做集成验证。恢复后能运行只是一项证据。 |
| [ascend-ci-case-diff-scan](https://github.com/verl-project/verl-ascend-recipe/blob/1f2f44069f6b9ad0783e18653305a2d6f2bd0bec/.agent/skills/ascend-ci-case-diff-scan/SKILL.md) | verl-project/verl-ascend-recipe · [Apache-2.0](https://github.com/verl-project/verl-ascend-recipe/blob/1f2f44069f6b9ad0783e18653305a2d6f2bd0bec/LICENSE) | 在 verl 仓按原范围查 GPU 与 NPU 测试缺口。静态发现调用不代表真实设备已运行。 |

## 配置、日志和评审流程的来源

以下 7 项提供检查方法或专用实现的参考。仓内已实现的入口见[用法](../README.md)，未提供的专项能力仍在各自项目中。

| 上游 Skill | 项目与许可 | 何时适用，以及结论的范围 |
| --- | --- | --- |
| [algorithm-training-bringup](https://github.com/cann-framework/torchtitan-npu/blob/d658d78ee900f62f73255f75e302ee9eedc50ac1/.agents/skills/algorithm-training-bringup/SKILL.md) | cann-framework/torchtitan-npu · [BSD-3-Clause](https://github.com/cann-framework/torchtitan-npu/blob/d658d78ee900f62f73255f75e302ee9eedc50ac1/LICENSE) | 按实际配置、有效分片和短训证据逐项核查。仓内只读检查，不启动集群。 |
| [hpc4-domestic-readiness](https://github.com/EnjiXiong/using-slurm-Ascend/blob/56719756a4c0d9039343f6882a1e9fa827ec74e4/skills/hpc4-domestic-readiness/SKILL.md) | EnjiXiong/using-slurm-Ascend · [MIT](https://github.com/EnjiXiong/using-slurm-Ascend/blob/56719756a4c0d9039343f6882a1e9fa827ec74e4/LICENSE) | 查 Slurm 资源请求、入口和容器。分区、账户和文件路径必须按实际站点核实。 |
| [nemo-mbridge-perf-sequence-packing](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/a89b593f49059f0ec0213fdaeac072c6b545c12d/skills/nemo-mbridge-perf-sequence-packing/SKILL.md) | NVIDIA-NeMo/Megatron-Bridge · [Apache-2.0](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/a89b593f49059f0ec0213fdaeac072c6b545c12d/LICENSE) | 核对样本边界、有效监督和输入宽度。保留目标项目自己的切分与内核约束。 |
| [training-log-visualization](https://github.com/cann-framework/torchtitan-npu/blob/d658d78ee900f62f73255f75e302ee9eedc50ac1/.agents/skills/training-log-visualization/SKILL.md) | cann-framework/torchtitan-npu · [BSD-3-Clause](https://github.com/cann-framework/torchtitan-npu/blob/d658d78ee900f62f73255f75e302ee9eedc50ac1/LICENSE) | 按共同更新对齐曲线。仓内解析器独立实现，保留 Rank、重试和来源行，避免覆盖同号更新。 |
| [numerics-debugging](https://github.com/cann-framework/torchtitan-npu/blob/d658d78ee900f62f73255f75e302ee9eedc50ac1/.agents/skills/numerics-debugging/SKILL.md) | cann-framework/torchtitan-npu · [BSD-3-Clause](https://github.com/cann-framework/torchtitan-npu/blob/d658d78ee900f62f73255f75e302ee9eedc50ac1/LICENSE) | 有相同输入的 TorchTitan-NPU 逐算子记录时，核对前向、反向和近似匹配。仓内提供排查步骤，算子读取仍用上游。 |
| [debug-training-logs](https://github.com/NVIDIA-NeMo/Speech/blob/8e1deee609bf5cbf59f993c51c7d15378ec9d5f9/.claude/skills/debug-training-logs/SKILL.md) | NVIDIA-NeMo/Speech · [Apache-2.0](https://github.com/NVIDIA-NeMo/Speech/blob/8e1deee609bf5cbf59f993c51c7d15378ec9d5f9/LICENSE) | 从多个进程恢复错误传播顺序。站点取日志方式与后端通信格式需要单独确认。 |
| [developer-tests-review](https://github.com/cann-framework/torchtitan-npu/blob/d658d78ee900f62f73255f75e302ee9eedc50ac1/.agents/skills/developer-tests-review/SKILL.md) | cann-framework/torchtitan-npu · [BSD-3-Clause](https://github.com/cann-framework/torchtitan-npu/blob/d658d78ee900f62f73255f75e302ee9eedc50ac1/LICENSE) | 用真实执行路径反查用例。单测覆盖与设备验证单独记录，测试目录按目标项目确定。 |

## 设计核验方法时可以读什么

以下 4 项适合用于设计反例和复核报告。

| 上游 Skill | 项目与许可 | 何时适用，以及结论的范围 |
| --- | --- | --- |
| [kernel-numerics-verifier](https://github.com/pytorch/torchtitan/blob/78e711b483c3bdd2085d59c6f399cd03500f328e/.claude/skills/kernel-numerics-verifier/SKILL.md) | pytorch/torchtitan · [BSD-3-Clause](https://github.com/pytorch/torchtitan/blob/78e711b483c3bdd2085d59c6f399cd03500f328e/LICENSE) | 复查高精度参考、同精度原实现和目标内核。逐一比对前向和各输入梯度。 |
| [nemo-mbridge-perf-moe-optimization-workflow](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/a89b593f49059f0ec0213fdaeac072c6b545c12d/skills/nemo-mbridge-perf-moe-optimization-workflow/SKILL.md) | NVIDIA-NeMo/Megatron-Bridge · [Apache-2.0](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/a89b593f49059f0ec0213fdaeac072c6b545c12d/LICENSE) | 先保持路由语义、工作量和起点一致，再逐项调整。具体硬件参数需实测。 |
| [nemo-mbridge-perf-nsys-analysis](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/a89b593f49059f0ec0213fdaeac072c6b545c12d/skills/nemo-mbridge-perf-nsys-analysis/SKILL.md) | NVIDIA-NeMo/Megatron-Bridge · [Apache-2.0](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/a89b593f49059f0ec0213fdaeac072c6b545c12d/LICENSE) | 借鉴区间并集、关键路径和可节省时间的区分。Nsight 报告不直接交给 FSDP2 的昇腾读取器。 |
| [persistent_straggler](https://github.com/DeepLink-org/probing/blob/c0ed8b2822dbdf867a3e6711103127b406aa81d0/python/probing/bundled_skills/persistent_straggler/SKILL.md) | DeepLink-org/probing · [Apache-2.0](https://github.com/DeepLink-org/probing/blob/c0ed8b2822dbdf867a3e6711103127b406aa81d0/LICENSE) | 用多步样本区分偶发和持续慢卡。只有一次观测时不判定长期异常。 |

## 升级与复用

先对照所用版本的输入字段、适用设备和已有测试。新版本改变数据口径时，用合成反例验证后再更新引用。若要引入第三方文件，请先检查文件级来源和许可、保留适用声明并标明修改。这里只收录索引和独立编写的实践说明。

[如何判断一次改动的收益](../workflows/experiment.md) · [数值异常与恢复检查](../workflows/recovery.md)
