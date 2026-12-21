# Skill 目录

每个目录都可以独立安装。主脚本的 `--help` 列出输入参数。仓库根目录的 `scripts/toolbox.py run` 将剩余参数原样传给主脚本。

| Skill | 领域 | 主脚本 | 结果 |
| --- | --- | --- | --- |
| [training-preflight](training-preflight/SKILL.md) | 启动与权重 `launch` | [project.py](training-preflight/scripts/project.py) | 关联脚本、配方与首批训练日志，核对资源和并行配置。 |
| [safetensors-checkpoint-audit](safetensors-checkpoint-audit/SKILL.md) | 启动与权重 `launch` | [shards.py](safetensors-checkpoint-audit/scripts/shards.py) | 核对权重索引、分片、张量形状和数据区边界。 |
| [training-failure-triage](training-failure-triage/SKILL.md) | 故障与续训 `reliability` | [incident.py](training-failure-triage/scripts/incident.py) | 按进程还原异常传播，核实集合通信序列分歧。 |
| [training-resume-check](training-resume-check/SKILL.md) | 故障与续训 `reliability` | [check.py](training-resume-check/scripts/check.py) | 对照连续训练和恢复分支，定位恢复边界和下一次更新的差异。 |
| [training-numerics-debug](training-numerics-debug/SKILL.md) | 数值正确性 `correctness` | [debug.py](training-numerics-debug/scripts/debug.py) | 找出首个可见非有限值或尖刺，沿前向、反向和更新定位分歧。 |
| [training-step-analysis](training-step-analysis/SKILL.md) | 训练性能 `performance` | [analyze.py](training-step-analysis/scripts/analyze.py) | 在同一时间窗分析取数、内核热点与通信重叠。 |
| [training-rank-skew](training-rank-skew/SKILL.md) | 训练性能 `performance` | [ranks.py](training-rank-skew/scripts/ranks.py) | 找出反复落后的进程，核对计算、等待及专家负载。 |
| [fsdp2-profile-analysis](fsdp2-profile-analysis/SKILL.md) | 训练性能 `performance` | [analyze_profile.py](fsdp2-profile-analysis/scripts/analyze_profile.py) | 分析逐层通信暴露、预取和梯度同步。 |
| [training-memory-analysis](training-memory-analysis/SKILL.md) | 训练性能 `performance` | [inspect_memory.py](training-memory-analysis/scripts/inspect_memory.py) | 按设备定位显存分配热点、未释放块和 OOM 现场。 |
| [training-nccl-sweep](training-nccl-sweep/SKILL.md) | 通信基线 `communication` | [sweep.py](training-nccl-sweep/scripts/sweep.py) | 核验通信正确性并按消息大小对比带宽和延迟。 |
| [training-run-compare](training-run-compare/SKILL.md) | 实验对比 `experiments` | [experiment.py](training-run-compare/scripts/experiment.py) | 对齐可比更新，比较吞吐、数值、显存和扩展效率。 |

[安装、使用与测试](../README.md)
