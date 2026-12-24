# 命令行目录

每个 Skill 可以独立安装。主脚本的 `--help` 列出可计算的项目、文件格式和参数。仓库根目录的 `scripts/toolbox.py run` 将输入和选项传给指定的脚本。Agent 的源码阅读和结果复核步骤见对应的 `SKILL.md`。

| Skill | 领域 | 主脚本 | 用途 |
| --- | --- | --- | --- |
| [training-preflight](training-preflight/SKILL.md) | 启动与权重 `launch` | [project.py](training-preflight/scripts/project.py) | 沿训练入口核对资源、配置覆盖、数据依赖与首次更新 |
| [safetensors-checkpoint-audit](safetensors-checkpoint-audit/SKILL.md) | 启动与权重 `launch` | [shards.py](safetensors-checkpoint-audit/scripts/shards.py) | 从加载代码核对实际分片和参考权重的结构差异 |
| [training-failure-triage](training-failure-triage/SKILL.md) | 故障与续训 `reliability` | [incident.py](training-failure-triage/scripts/incident.py) | 结合调用栈、退出记录和各进程进度还原训练中断 |
| [training-resume-check](training-resume-check/SKILL.md) | 故障与续训 `reliability` | [check.py](training-resume-check/scripts/check.py) | 追踪保存边界与实际加载，定位恢复后第一处分歧 |
| [training-numerics-debug](training-numerics-debug/SKILL.md) | 数值正确性 `correctness` | [debug.py](training-numerics-debug/scripts/debug.py) | 从损失和梯度的计算与打印位置追踪首次数值异常 |
| [training-step-analysis](training-step-analysis/SKILL.md) | 训练性能 `performance` | [analyze.py](training-step-analysis/scripts/analyze.py) | 沿训练循环与时间线拆解取数、计算、通信和未覆盖区间 |
| [training-rank-skew](training-rank-skew/SKILL.md) | 训练性能 `performance` | [ranks.py](training-rank-skew/scripts/ranks.py) | 按并行角色对齐多进程进度，复核慢步、等待与工作量差异 |
| [fsdp2-profiling-analysis](fsdp2-profiling-analysis/SKILL.md) | 训练性能 `performance` | [analyze_profile.py](fsdp2-profiling-analysis/scripts/analyze_profile.py) | 核对逐层通信与预取，分析通信、计算、下发和显存瓶颈并生成 HTML |
| [training-memory-analysis](training-memory-analysis/SKILL.md) | 训练性能 `performance` | [inspect_memory.py](training-memory-analysis/scripts/inspect_memory.py) | 按阶段和进程复核显存增长、分配调用栈与失败请求 |
| [training-nccl-sweep](training-nccl-sweep/SKILL.md) | 通信基线 `communication` | [sweep.py](training-nccl-sweep/scripts/sweep.py) | 从训练实际通信出发，核对可比的 nccl-tests 消息档位 |
| [training-run-compare](training-run-compare/SKILL.md) | 实验对比 `experiments` | [experiment.py](training-run-compare/scripts/experiment.py) | 核对实验条件与指标定义，对齐训练窗口后比较收益和代价 |

## 自定义日志与打点

- 启动、故障、续训、数值、跨 Rank、显存和实验对比入口接受 `--field`。先从工程确认原始键和统计口径。对比入口支持 `--field-b` 单独声明第二轮字段。命令行直接读取原文件。
- 单步和跨 Rank 分析读取带编号的自定义 Trace 标记时使用 `--step-prefix`。同一标记在不同进程代表相同工作，需要由实际打点代码证明。
- FSDP2 的 Ascend 导出目录走主入口，单个 Trace 使用 [trace_markers.py](fsdp2-profiling-analysis/scripts/trace_markers.py) 的 `--step` 或 `--start-us` 和 `--end-us`。用 [render_report.py](fsdp2-profiling-analysis/scripts/render_report.py) 的 `--output` 创建完整 HTML，详见[命令与输入](fsdp2-profiling-analysis/references/commands.md)。
- 工程入口与脚本不支持的格式按 Skill 中的代码检查和证据复核步骤处理。专项能力需要对应的后端或文件格式。

[安装、使用与测试](../README.md)
