# training-infra-skills

面向训练 Infra 工程师的 Skill 工具箱，提供分布式训练的配置检查、数据校验、故障排查、性能分析和实验评估工具。

每个 Skill 都可以单独安装到 Agent，也可以通过命令行直接运行。分析脚本读取已有的配置、日志和性能采集文件，无需启动训练作业。

[Skill 目录](skills/README.md) · [故障排查与恢复](workflows/recovery.md) · [实验设计与验收](workflows/experiment.md) · [项目设计](DESIGN.md)

## 功能

仓库提供 25 个 Skill。其中，[training-triage](skills/training-triage/SKILL.md) 根据任务描述和输入文件类型推荐工具，其余 24 个按功能分为六类。

| 领域 | `--domain` | 专项工具 |
| --- | --- | --- |
| 作业启动与资源 | `launch` | [训练配置检查](skills/training-preflight/SKILL.md)、[Slurm 与 torchrun 参数核对](skills/training-launch-audit/SKILL.md)、[权重分片校验](skills/training-checkpoint-audit/SKILL.md)、[启动耗时分析](skills/training-startup-timeline/SKILL.md) |
| 训练数据 | `data` | [样本消费核对](skills/training-sample-audit/SKILL.md)、[批次结构与监督校验](skills/training-batch-check/SKILL.md)、[因果语言模型序列边界](skills/training-packing-check/SKILL.md)、[RL 轨迹消费核对](skills/training-rl-rollout-audit/SKILL.md) |
| 数值与收敛 | `correctness` | [Loss 与梯度尖刺定位](skills/training-loss-spike/SKILL.md)、[前向、反向及参数更新比对](skills/training-numerics-diff/SKILL.md) |
| 故障与续训 | `reliability` | [多进程日志分析](skills/training-failure-triage/SKILL.md)、[集合通信序列核对](skills/training-collective-check/SKILL.md)、[断点续训校验](skills/training-resume-check/SKILL.md) |
| 性能与集群 | `performance` | [FSDP2 通信与预取](skills/fsdp2-profile-analysis/SKILL.md)、[Rank 间耗时差异](skills/training-rank-skew/SKILL.md)、[DataLoader 取数](skills/training-input-stalls/SKILL.md)、[Kernel 热点](skills/training-kernel-hotspots/SKILL.md)、[CUDA 显存](skills/training-memory-snapshot/SKILL.md)、[MoE 负载](skills/training-moe-balance/SKILL.md)、[NCCL 通信基线](skills/training-nccl-sweep/SKILL.md) |
| 实验与评审 | `experiments` | [训练实验对比](skills/training-run-compare/SKILL.md)、[扩展效率](skills/training-scaling/SKILL.md)、[长训成本](skills/training-goodput/SKILL.md)、[代码变更评审](skills/training-change-review/SKILL.md) |

## 环境要求

- Python 3.9 或更高版本。读取 TOML 配置需要 Python 3.11 或更高版本。
- 仓库内的分析脚本仅依赖 Python 标准库。第三方依赖和设备要求见[外部工具目录](catalog/README.md)。

## 安装

命令行工具无需安装。为 Agent 安装 Skill 时，可以将 `skills/<skill-name>/` 整个目录复制到 Agent 的技能目录，也可以在仓库根目录使用安装脚本。

```text
python3 scripts/toolbox.py install <skill-name> [<skill-name> ...] --dest <skills-dir> [--apply]
python3 scripts/toolbox.py install --domain <domain> --dest <skills-dir> [--apply]
python3 scripts/toolbox.py install --all --dest <skills-dir> [--apply]
```

`--dest` 指定 Agent 的技能目录，`--grouped` 可按领域创建子目录。脚本默认只显示安装计划，指定 `--apply` 后才写入文件。目标路径已存在时，脚本会停止安装，不覆盖已有文件。

## 使用

Agent 加载 Skill 后，可按名称调用。各 Skill 的 `SKILL.md` 说明了输入格式、运行参数、输出字段和适用范围。部分分析需要训练端按约定导出数据。

命令行入口为 `python3 scripts/toolbox.py <子命令> [参数]`。各子命令均支持 `--help`。

| 子命令 | 用途 |
| --- | --- |
| `list` | 列出仓库中的 Skill，支持按领域筛选 |
| `route` | 根据任务描述、`--kind` 指定的输入类型或 `--artifact` 指定的文件推荐工具 |
| `install` | 安装指定的 Skill、某个领域的全部 Skill 或整个工具箱 |
| `demo` | 使用内置合成数据运行指定 Skill |
| `msagent` | 查看 [msagent 专项工具](catalog/msagent.md)，通过 `--msagent-root` 核对已安装的 Skill 清单 |

msagent 专项工具由上游独立维护，需单独安装。

## 测试

```bash
python3 -B scripts/check.py
```

测试使用合成数据，覆盖各 Skill 的分析逻辑、独立安装和跨工具数据传递。[GitHub Actions](https://github.com/Blessycat/training-infra-skills/actions/workflows/check.yml) 在 Python 3.9、3.12 和 3.14 上运行回归测试。
