# 什么时候用 msagent

同样是“这张卡慢”，只有三张卡的整步 CSV 时，可以先用 [training-rank-skew](../skills/training-rank-skew/SKILL.md) 查异常是否反复出现。手头有完整的 Ascend 集群采集时，直接看下面的集群快慢卡工具。需要解释下发间隙时再去查 Host 事件。

这里维护 20 个可选入口。文件路径和名称核对到 [Ascend/msagent 的这一版](https://github.com/Ascend/msagent/tree/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills)。这些 Skill 由上游维护，遵循[上游许可](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/LICENSE)。本仓不分发或自动运行它们。

```bash
python3 scripts/toolbox.py route "快慢卡怎么查" --kind ascend-cluster
python3 scripts/toolbox.py route "查梯度尖刺的源头" --kind grad-trend
python3 scripts/toolbox.py msagent --msagent-root .msagent/skills
```

最后一条只在已经有上游目录时使用，也可传上游项目根或其 `skills` 目录。`metadata_found` 表示找到了同名清单，`mismatched` 表示文件名和声明不相符，`not_found` 表示没找到，`unchecked` 表示没检查。工具仅读取元数据，不校验版本、依赖和设备可用性。

从本仓切换到上游前，先带上作业、尝试、Rank、更新与采集 Step 对应、怀疑的区间以及未验证项。上游有的工具需要运行训练、采集或写报告，按实际任务权限决定是否执行。只在受控环境打开可信来源的快照。

## 采集、性能与拓扑

| 上游 Skill | `--kind` | 你可以这样问 | 使用条件 |
| --- | --- | --- | --- |
| [ascend-profiler-collect-adaption](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/profiler/ascend-profiler-collect-adaption/SKILL.md) | `ascend-code` | 给训练脚本接入 Profiler，怎么控制采集窗口？ | 训练入口、框架版本和目标窗口。改代码及采集前另行确认 |
| [ascend-profiler-data-validation](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/profiler/ascend-profiler-data-validation/SKILL.md) | `ascend-run` | 检查采集是否完整，少了哪些进程？ | 原始采集目录与预期的 Rank、Step 范围 |
| [ascend-profiler-db-explorer](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/profiler/ascend-profiler-db-explorer/SKILL.md) | `ascend-db` | 这个数据库有哪些表能查算子？ | 指定 Rank 的 msprof 或 PyTorch Profiler DB 与查询范围 |
| [ascend-cluster-fast-slow-rank-detector](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/profiler/ascend-cluster-fast-slow-rank-detector/SKILL.md) | `ascend-cluster` | 找出集群慢节点，核对 Host 下发情况。 | 完整的多 Rank 采集或集群分析结果，需 msprof-analyze |
| [ascend-communication-analysis](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/profiler/ascend-communication-analysis/SKILL.md) | `ascend-db` | HCCL 小包带宽为什么低？ | 同一组的 HCCL 事件、设备及对端记录 |
| [ascend-computation-analysis](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/profiler/ascend-computation-analysis/SKILL.md) | `ascend-db` | 这张卡的计算侧瓶颈在哪？ | 单卡或指定 Rank 采集，说明目标 Step |
| [ascend-schedule-analysis](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/profiler/ascend-schedule-analysis/SKILL.md) | `ascend-db` | Host 下发间隙大在哪几段？ | 目标 Rank 的框架、运行时和设备关联事件 |
| [ascend-npu-snapshot-analyzer](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/profiler/ascend-npu-snapshot-analyzer/SKILL.md) | `npu-snapshot` | 用 NPU 快照看 OOM 前的碎片。 | 受信任的 NPU 快照。不得反序列化来源不明的 pickle |
| [ascend-cluster-compare](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/profiler/ascend-cluster-compare/SKILL.md) | `ascend-cluster-pair` | 两次集群采集里哪些 Rank 退化？ | 两轮集群级采集与可对齐的阶段 |
| [mindstudio-cpu-binding](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/profiler/mindstudio-cpu-binding/SKILL.md) | `affinity` | 这组绑核跨 NUMA 了吗？ | CPU 亲和性、NUMA 拓扑、容器限制与设备映射 |
| [op-mfu-calculator](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/profiler/op-mfu-calculator/SKILL.md) | `op-shape` | 按 GEMM 实际耗时核算 MFU。 | 算子形状、精度、耗时和对应精度硬件峰值 |

## 精度、梯度与训推差异

| 上游 Skill | `--kind` | 你可以这样问 | 使用条件 |
| --- | --- | --- | --- |
| [precision-debugger](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/accuracy/precision-debugger/SKILL.md) | `accuracy-case` | 换后端后输出乱码，先做什么对照？ | 可复现的错误输出、模型设置和可信对照 |
| [compare-result-analyzer](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/accuracy/compare-result-analyzer/SKILL.md) | `msprobe-compare` | 看这份 compare 报表，哪些层数值超标？ | msProbe compare 导出的 CSV 或 XLSX |
| [deterministic-calculation-analysis](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/accuracy/deterministic-calculation-analysis/SKILL.md) | `msprobe-dump` | 同输入复跑时，哪个 API 最先输出不同？ | 相同配置和输入的两轮 msProbe dump |
| [nan-overflow-detection](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/accuracy/nan-overflow-detection/SKILL.md) | `msprobe-dump` | 帮我找首先出现 NaN 的源卡。 | 多 Rank 的 msProbe dump 和溢出更新 |
| [spike-root-cause-analysis](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/accuracy/spike-root-cause-analysis/SKILL.md) | `grad-trend` | 能从梯度尖刺追到具体模块吗？ | trend.db 或梯度监控 CSV，可追加 msProbe 统计 |
| [rl-consistency-analysis](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/accuracy/rl-consistency-analysis/SKILL.md) | `train-infer-dump` | 两端的 logprob 从何处开始分叉？ | 两端对应输入、模块映射和可比 dump |
| [train-infer-op-diff-scanner](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/accuracy/train-infer-op-diff-scanner/SKILL.md) | `unified-rl-script` | 扫描同一 RL 脚本里训推算子的差异。 | 训推共用的 RL 启动脚本。需要执行训练和采集，须单独授权 |

## 算子开发

| 上游 Skill | `--kind` | 你可以这样问 | 使用条件 |
| --- | --- | --- | --- |
| [msot-msopprof-operator-profiler](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/operator/msot-msopprof-operator-profiler/SKILL.md) | `ascend-op` | 用 msOpProf 核实这个算子的流水。 | 算子用例、对应版本工具链和上板或仿真环境 |
| [mssanitizer-basic-usage](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/operator/mssanitizer-basic-usage/SKILL.md) | `ascend-op` | 这个自定义算子是否有内存越界？ | 可复现的 Ascend C 用例与受控的执行环境 |
