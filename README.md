# training-infra-skills

面向训练基础设施工程师的 Skill 工具箱。仓库提供 11 个 Skill，覆盖分布式训练的启动检查、故障定位、断点续训、数值排查、性能分析和实验对比。

各工具可以独立安装，也可以使用命令行直接分析训练工程、日志、Checkpoint 和 Profiler 采集文件。分析默认离线运行，保留原始文件。报告包含测量结果、数据来源和未能确认的项目。

## 功能

| Skill | 用途 | 输入 |
| --- | --- | --- |
| [training-preflight](skills/training-preflight/SKILL.md) | 训练启动检查 | 工程目录、启动脚本、训练配置与调度记录 |
| [safetensors-checkpoint-audit](skills/safetensors-checkpoint-audit/SKILL.md) | Safetensors 权重检查 | 模型目录、分片索引或单个权重文件 |
| [training-failure-triage](skills/training-failure-triage/SKILL.md) | 训练故障排查 | 进程日志、torchrun 目录与 Flight Recorder |
| [training-resume-check](skills/training-resume-check/SKILL.md) | 断点续训核验 | Checkpoint、训练状态与恢复日志 |
| [training-numerics-debug](skills/training-numerics-debug/SKILL.md) | 训练数值排查 | 训练日志、指标历史与逐层张量采样 |
| [training-step-analysis](skills/training-step-analysis/SKILL.md) | 训练单步分析 | PyTorch Profiler Trace |
| [training-rank-skew](skills/training-rank-skew/SKILL.md) | 跨 Rank 性能分析 | 多进程日志、Ascend 采集与 MoE 路由统计 |
| [fsdp2-profile-analysis](skills/fsdp2-profile-analysis/SKILL.md) | FSDP2 通信分析 | Ascend Profiler 目录或 PyTorch Trace |
| [training-memory-analysis](skills/training-memory-analysis/SKILL.md) | 训练显存分析 | 分配器快照与 OOM 日志 |
| [training-nccl-sweep](skills/training-nccl-sweep/SKILL.md) | NCCL 通信基线 | nccl-tests 标准输出或 -J 结果 |
| [training-run-compare](skills/training-run-compare/SKILL.md) | 训练实验对比 | 两轮训练日志或多种设备规模的运行记录 |

[命令行入口](skills/README.md)列出了各工具的主脚本。详细参数、格式限制和结果说明见对应的 SKILL.md。

## 环境要求

- Python 3.9 及以上。读取 TOML 配置需要 Python 3.11 及以上。
- 文本日志、Trace、Safetensors 结构和分配器快照的离线分析只依赖 Python 标准库。
- PyTorch 状态读取和训练端采集需要对应的训练环境。依赖和支持范围见各 Skill 说明。

## 使用

在仓库根目录运行命令。输入路径相对当前工作目录解析。

```text
python3 scripts/toolbox.py list
python3 scripts/toolbox.py run <skill-name> --help
python3 scripts/toolbox.py run <skill-name> <输入路径> [参数]
python3 scripts/toolbox.py demo <skill-name>
```

`run` 调用指定的分析脚本，`demo` 使用仓库自带的合成数据。常规分析可直接传入已有文件或目录。涉及张量、分配调用栈和路由计数的分析需要训练端已记录相应信息。仓库提供可选采集代码。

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

第一条命令运行标准库回归测试。第二条命令使用 PyTorch CPU 环境生成训练产物并进行集成测试。[GitHub Actions](https://github.com/Blessycat/training-infra-skills/actions/workflows/check.yml) 记录测试环境和运行结果。
