# training-infra-skills

面向训练 Infra 工程师的 Skill 工具箱，提供 11 个 Skill，用于训练启动、故障排查、断点续训、数值调试和性能优化。

每个 Skill 可以独立安装。Agent 负责阅读训练代码、确认运行配置和解释分析结果。配套脚本用于读取原始文件、计算指标和核对可重复验证的条件。默认采用只读分析。

## FSDP2 训练性能诊断

[**fsdp2-profiling-analysis**](skills/fsdp2-profiling-analysis/SKILL.md) 按 [MindSpeed 26.1.0 调优指南](skills/fsdp2-profiling-analysis/references/sources.md) 排查通信、算子计算、Host 下发和显存瓶颈，生成一份可离线打开的交互式 HTML 报告。首页直接回答**先查哪里、证据在哪个阶段、下一次实验验证什么**。

在仓库根目录运行下面的命令，打开终端打印的 `report.html` 路径即可体验。示例使用合成数据，只需 Python 3.9 及以上版本，无需加速卡。

```bash
python3 scripts/toolbox.py demo fsdp2-profiling-analysis
```

![合成报告总览。100 ms 窗口中计算占 76%，未掩盖通信占 21%，设备空闲占 3%，未采集显存峰值。](docs/images/fsdp2-profiling-overview.png)

**这一步为什么先查通信？** 示例窗口长 100 ms，通信共占 43 ms，其中 22 ms 与计算重叠，剩下的 **21 ms** 需要继续定位。报告把通信拆到前向、反向和优化器阶段，再沿调用链核对模块、通信组与参数首次使用时机。

<details>
<summary><strong>优化特性选型 · 看到 13 ms 的 AllGather，该加深预取吗？</strong></summary>

`layers.1` 的这次前向 AllGather 持续 13 ms，其中 8 ms 与计算重叠，2 ms 与其他通信并发，独占 3 ms。**先核验前向预取，暂缓调整反向预取。** 需要确认参数是否拖慢首个使用它的算子，并检查峰值显存余量。反向窗口还缺少能关联到模块的参数聚合记录。

![前向与反向预取的关联次数、重叠时间和独占尾段，以及各项优化特性的选择理由和验收条件](docs/images/fsdp2-profiling-prefetch.png)

</details>

<details>
<summary><strong>微步对照 · 第二个微步多花的 13 ms 在哪里？</strong></summary>

微步 2 用时 53 ms，微步 1 用时 40 ms。差值中，计算增加 6 ms，未掩盖通信增加 7 ms，设备空闲没有变化。在 HTML 中可切换前向和反向，继续比较同一对微步。

![微步选择器与分段条形图。差值表显示计算增加 6 ms，未掩盖通信增加 7 ms](docs/images/fsdp2-profiling-microsteps.png)

</details>

### 用自己的采集生成报告

以 Codex 为例，在仓库根目录安装这个 Skill。

```bash
python3 scripts/toolbox.py install fsdp2-profiling-analysis --dest "$HOME/.codex/skills" --apply
```

安装后，把采集目录或 Trace 文件交给 Agent。支持 Ascend Profiler 导出、整步 CSV 和 PyTorch Chrome Trace。若有同一轮的训练配置、日志和模型代码，可以一并提供，用来确认通信用途和已启用的特性。

> 用 `$fsdp2-profiling-analysis` 分析这轮采集。按通信、算子计算、Host 下发和显存逐项排查，定位到具体阶段和模块。给出优先验证的优化特性、暂缓其他方案的理由和复测指标，生成完整 HTML 报告。

[安装方法](#安装) · [各类输入与命令](skills/fsdp2-profiling-analysis/references/commands.md) · [瓶颈排查与特性选型](skills/fsdp2-profiling-analysis/references/diagnosis.md)

## 通用任务

8 个通用 Skill 按工程任务组织，适用于开源框架和自研训练工程。可以从现有源码、日志或采集记录开始，分析范围取决于材料中能确认的信息。

| Skill | 常用材料 | 核对内容 |
| --- | --- | --- |
| [training-preflight](skills/training-preflight/SKILL.md) | 工程、启动脚本、配置、调度记录、短训日志 | 生效配置、资源与进程冲突、训练依赖及首次更新 |
| [training-failure-triage](skills/training-failure-triage/SKILL.md) | 退出记录、多进程日志、通信转储 | 最后成功阶段、首条异常、故障传播和通信进度 |
| [training-resume-check](skills/training-resume-check/SKILL.md) | 保存与恢复代码、Checkpoint 或运行日志 | 恢复边界、状态缺失和下一次更新的差异 |
| [training-numerics-debug](skills/training-numerics-debug/SKILL.md) | 损失计算代码、指标日志、张量记录 | 非有限值、异常区间和首个可见数值分歧 |
| [training-step-analysis](skills/training-step-analysis/SKILL.md) | 训练循环、分段计时、Profiler Trace | 步边界、取数、内核热点和通信重叠 |
| [training-rank-skew](skills/training-rank-skew/SKILL.md) | 进程组定义、多进程日志或采集、路由计数 | 同角色进程的持续慢步、等待和负载差异 |
| [training-memory-analysis](skills/training-memory-analysis/SKILL.md) | 显存计数、OOM 日志、CUDA 分配器快照 | 阶段峰值、失败请求与仍活跃的分配 |
| [training-run-compare](skills/training-run-compare/SKILL.md) | 实验配置、计时实现、两轮或多规模日志 | 吞吐、步时、显存、数值和扩展效率 |

## 专项工具

3 个专项 Skill 分别针对权重格式、分片后端和通信基准。使用前先确认工程实际采用的实现或文件格式。

| Skill | 常用材料 | 核对内容 |
| --- | --- | --- |
| [safetensors-checkpoint-audit](skills/safetensors-checkpoint-audit/SKILL.md) | 模型目录、权重索引、分片或参考权重 | 文件完整性、键名、形状和数据类型差异 |
| [fsdp2-profiling-analysis](skills/fsdp2-profiling-analysis/SKILL.md) | Ascend Profiler 导出、整步 CSV 或 PyTorch Trace | 排查通信、算子、Host 下发和显存瓶颈，生成含优化选型的离线 HTML |
| [training-nccl-sweep](skills/training-nccl-sweep/SKILL.md) | 通信调用与 nccl-tests 输出 | 对应消息范围内的正确性、延迟和总线带宽 |

## 环境要求

- Python 3.9 及以上。读取 TOML 配置需要 Python 3.11 及以上。
- 文本日志、Trace、Safetensors 结构和分配器快照的离线分析只依赖 Python 标准库。
- YAML 配置需要 PyYAML 6 及以上。Checkpoint 状态值比较需要受维护的 PyTorch 2.6 及以上版本、NumPy 和对应的文件格式库。
- 训练端采集在原训练环境中执行。显存历史采集需要 CUDA，读取已有快照可以在 CPU 环境中完成。

## 使用

安装后可直接让 Agent 读取授权范围内的训练工程或作业记录。Agent 从相关调用点确认字段定义、时间单位和并行角色。自研工程可以沿用已有的日志格式和采集标记，无需手工制作中间 JSON。

需要单独运行脚本时，在仓库根目录使用以下命令。输入路径相对当前工作目录解析。

```text
python3 scripts/toolbox.py list
python3 scripts/toolbox.py run <skill-name> --help
python3 scripts/toolbox.py run <skill-name> <输入路径> [参数]
python3 scripts/toolbox.py demo <skill-name>
```

`run` 调用当前 Skill 的分析脚本，`demo` 使用合成数据。日志入口可通过 `--field` 绑定原始字段。脚本支持的格式、参数与限制见[命令行目录](skills/README.md)和各自的 `SKILL.md`。张量、分配栈和路由计数需要训练端已有相应记录，部分 Skill 提供可选采集脚本。

## 安装

将选定的 Skill 目录复制到 Agent 的技能目录，或使用安装脚本。每个目录包含独立的说明、脚本和测试。

```text
python3 scripts/toolbox.py install <skill-name> [<skill-name> ...] --dest <skills-dir> [--apply]
python3 scripts/toolbox.py install --domain <domain> --dest <skills-dir> [--apply]
python3 scripts/toolbox.py install --all --dest <skills-dir> [--apply]
```

安装默认显示计划。`--apply` 写入目标目录，`--grouped` 按领域分组。已有目录受到保护，升级时应先核对本地修改。

## 工作流程

- [训练性能与实验对比](workflows/experiment.md)
- [故障定位与恢复验证](workflows/recovery.md)
- [陌生工程中的逐项验收](workflows/review.md)
- [工具组织和贡献约定](DESIGN.md)

[外部工具目录](catalog/README.md)和 [msagent 专项工具](catalog/msagent.md)记录可复用的上游项目及版本。上游 Skill 独立维护，需单独安装。

## 测试

```text
python3 -B scripts/check.py
python3 -B -m unittest discover -s integration -v
```

标准库回归测试覆盖独立安装、命令行和自定义日志。[集成测试](integration/README.md)使用两进程 FSDP2 训练生成日志、Profiler Trace 和 DCP 分片。[GitHub Actions](https://github.com/Blessycat/training-infra-skills/actions/workflows/check.yml) 还会检查固定版本的 nanoGPT、PyTorch ImageNet、Accelerate、TorchTitan 源码及 NVIDIA Flight Recorder 转储。
