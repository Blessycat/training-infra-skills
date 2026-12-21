# training-infra-skills

面向训练 Infra 工程师的 Skill 工具箱。仓库提供 11 个 Skill，覆盖分布式训练的启动检查、故障定位、断点续训、数值排查、性能分析和实验对比。

各工具可以独立安装，也可以使用命令行直接分析训练工程、日志、Checkpoint 和 Profiler 采集文件。分析默认离线运行，保留原始文件。报告包含测量结果、数据来源和未能确认的项目。

## 功能

| Skill | 输入 | 分析结果 |
| --- | --- | --- |
| [training-preflight](skills/training-preflight/SKILL.md) | 工程目录、启动脚本、配方、sacct 和短训日志 | 资源冲突、并行布局、批量和启动耗时 |
| [safetensors-checkpoint-audit](skills/safetensors-checkpoint-audit/SKILL.md) | Safetensors 模型目录、分片索引或权重文件 | 缺失分片、张量映射与数据区异常 |
| [training-failure-triage](skills/training-failure-triage/SKILL.md) | 多进程日志、torchrun 目录、Flight Recorder | 各进程首条异常、集合通信分歧与完成进度 |
| [training-resume-check](skills/training-resume-check/SKILL.md) | PyTorch、DCP、Trainer Checkpoint 或恢复日志 | 恢复边界、缺失状态和下一次更新的差异 |
| [training-numerics-debug](skills/training-numerics-debug/SKILL.md) | 训练日志、指标历史、PyTorch 张量采样 | 首个非有限值、尖刺、前反向和参数更新差异 |
| [training-step-analysis](skills/training-step-analysis/SKILL.md) | PyTorch Profiler Trace | 取数耗时、内核热点和通信重叠区间 |
| [training-rank-skew](skills/training-rank-skew/SKILL.md) | 多进程日志、Ascend 导出、Kineto Trace、MoE 计数 | 持续慢步、计算与等待差异、专家负载 |
| [fsdp2-profile-analysis](skills/fsdp2-profile-analysis/SKILL.md) | Ascend Profiler 目录或 PyTorch Trace | 逐层通信、预取时序和梯度同步 |
| [training-memory-analysis](skills/training-memory-analysis/SKILL.md) | CUDA 分配器快照、OOM 日志 | 活跃分配、调用栈、显存变化和失败请求 |
| [training-nccl-sweep](skills/training-nccl-sweep/SKILL.md) | nccl-tests 标准输出或 `-J` 结果 | 分档延迟、总线带宽及正确性校验结果 |
| [training-run-compare](skills/training-run-compare/SKILL.md) | 两次训练或多种设备规模的运行日志 | 吞吐、步时、显存、数值差异和扩展效率 |

[命令行入口](skills/README.md)列出了各工具的主脚本。详细参数、格式限制和结果说明见对应的 SKILL.md。

## 环境要求

- Python 3.9 及以上。读取 TOML 配置需要 Python 3.11 及以上。
- 文本日志、Trace、Safetensors 结构和分配器快照的离线分析只依赖 Python 标准库。
- YAML 配置需要 PyYAML 6 及以上。Checkpoint 状态值比较需要受维护的 PyTorch 2.6 及以上版本、NumPy 和对应的文件格式库。
- 训练端采集在原训练环境中执行。显存历史采集需要 CUDA，读取已有快照可以在 CPU 环境中完成。

## 使用

在仓库根目录运行命令。输入路径相对当前工作目录解析。

```text
python3 scripts/toolbox.py list
python3 scripts/toolbox.py run <skill-name> --help
python3 scripts/toolbox.py run <skill-name> <输入路径> [参数]
python3 scripts/toolbox.py demo <skill-name>
```

`run` 调用指定的分析脚本，`demo` 使用仓库自带的合成数据。常规分析可直接传入已有文件或目录。涉及张量、分配调用栈和路由计数的分析需要训练端已记录相应信息。需要额外采集时，可使用对应 Skill 中的训练端脚本。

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
- [工具组织和贡献约定](DESIGN.md)

[外部工具目录](catalog/README.md)和 [msagent 专项工具](catalog/msagent.md)记录可复用的上游项目及版本。上游 Skill 独立维护，需单独安装。

## 测试

```text
python3 -B scripts/check.py
python3 -B -m unittest discover -s integration -v
```

标准库回归测试覆盖独立安装、命令行和分析结果。[集成测试](integration/README.md)使用两进程 FSDP2 训练生成日志、Profiler Trace 和 DCP 分片。[GitHub Actions](https://github.com/Blessycat/training-infra-skills/actions/workflows/check.yml) 还会核对固定版本的 TorchTitan 工程和 NVIDIA Flight Recorder 转储。
