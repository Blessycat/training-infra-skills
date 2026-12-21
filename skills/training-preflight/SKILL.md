---
name: training-preflight
description: 检查分布式训练工程、Slurm 与 torchrun 脚本、TorchTitan 配方和短训日志。适用于首跑、扩容和启动耗时排查，核算进程拓扑、批量、梯度累积及排队时间。
---

# 训练启动检查

接收用户给出的工程路径或单个启动脚本。只读检查，禁止导入工程模块、执行 shell、加载环境变量文件或提交作业。`S` 是本 Skill 目录。把诊断报告放在工程外，保留原始文件。

## 从工程开始

```text
python3 "$S/scripts/project.py" <工程目录或脚本> [--config <配方>] [--log <单次运行目录或文件>]
```

1. 先运行[工程检查](scripts/project.py)。脚本按字面量查找直接调用的 `torchrun`、`python -m torch.distributed.run` 和 Slurm 指令。它优先采用启动命令引用的配方。若候选不唯一，用 `--script`、`--config` 指定同一作业的文件。配置路径相对调用方。动态模板、条件分支、包装器、容器挂载和命令行覆盖需核对实际展开值。
   TorchTitan 使用 Python 配方时，按 `--module` 和 `--config` 选择配置函数，也可给主入口 `--recipe-module` 与 `--recipe-name`。静态读取工程中 TrainingConfig、ParallelismConfig 的整数或布尔字面量与可确认的字段默认值。运行时计算、动态继承和环境默认值均需复核。选择 YAML 配置需要额外安装 PyYAML 6+，支持显式训练批量字段，拒绝自定义对象和别名。
2. 比较节点数、每节点启动器数、每个启动器的 worker 数与可用设备。`--devices-per-node` 传入实际配额，`--world-size` 明确生效的全局进程数。核对 `world_sources`，发现启动器重复或进程超配时先给出冲突算式和字段位置。只看见日志 Rank 的子集不能断言其他进程未启动。
3. 检查 TorchTitan 配方的 DP、TP、CP、PP 和分片，依据[输入口径](references/inputs.md)区分独立样本和 token 槽位。DeepSpeed JSON 与常见 Megatron 批量参数也支持定长样本核算。无法由并行轴推导独立数据副本数时，按工程实际分组补 `--data-replicas`。动态批量和非均匀分组须另行核实。
4. 短训时保留启动日志、首条可见训练指标、全局 Rank 覆盖和非有限值。多次重启时用 `--attempt`。有 Slurm 记录则加 `--accounting <sacct文件> --job <JobIDRaw>`，支持带表头的 `sacct -P`，列含 Submit、Eligible、Start、End。仅在时间基准一致时给 `--clocks-aligned`，从资源分配计到首条可见指标。日志稀疏时不要代称首次更新。没有设备配额时不估算卡时。
5. 返回具体冲突、证据路径、未确认项及最小复核动作。`--json` 可供自动化读取。工程入口返回 1 表示发现冲突，2 表示输入错误，0 表示报告已生成，仍须看 `status`。

## 独立复核

[固定批量与配方检查](scripts/preflight.py) 支持显式数值及已有短训记录。[启动器检查](scripts/launch.py) 和[启动时间线](scripts/startup.py) 可单独使用。其他核对项见[检查方法](references/checks.md)及[版本来源](references/sources.md)。
