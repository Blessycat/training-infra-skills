# 训练 Infra 工程师的 Skill 工具箱

按工程师手里能核对的材料拆分工具。例如“重启后 loss 不对”，第一步可能是比较两次更新，也可能是检查恢复的状态。如果下一批样本已经不同，先核对游标和消费顺序。直接打开每个算子的输出，往往会看到大量由输入不同引起的差异。

[工作目录](skills/README.md)按开跑、数据、数值、故障、性能和实验六类展示，磁盘上每项都是 `skills/<name>`，复制一个目录就能使用。`training-triage` 单独负责选入口。它不代替专用工具，也不跨目录导入其他 Skill 的代码。

## 一个问题如何交给下一个工具

| 起点 | 需要交给下一项的材料 | 何时停止 |
| --- | --- | --- |
| 作业起不来 | 从 sbatch 核对节点、任务与每节点进程数，再看配方的并行乘积和全局批量 | 资源数取决于运行时变量时，先要调度结果 |
| 吞吐变了 | 日志里的已提交更新、有效 token、同批样本、稳定窗口。可把对比结果 JSON 直接交给尖刺定位 | 无更新与 Profiler Step 映射时，保留训练观测，暂停设备归因 |
| 超时或失联 | 尝试编号、各进程首个异常、时钟关系。再查同组调用序号或分配器快照 | 缺 Rank 或时间不可比时不排序全局首错 |
| 恢复后轨迹变了 | 保存边界、连续对照、下一批摘要与每个 DP 分片的样本记录 | 同步训练和异步轨迹的消费语义不同，重放规则需单独确认 |
| 换了算子或通信路径 | 相同输入、前反向和一次参数更新、真实调用证据、受控训练结果和版本 | 没有当前版本的执行证据，不能声称新路径已验证 |

## 向 msagent 借鉴了什么

- 参考[按领域列问题和提示词的目录](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/README.md)，为每项列出实际问法、最少材料和下一步。安装器支持平铺或按领域分组，参考[项目级安装位置](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/src/msagent/skills/installer.py)及[清单发现机制](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/src/msagent/skills/factory.py)。
- 参考[快慢卡场景评测](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/tests/benchmark/benchmarks/cluster_fast_slow_rank_skill.yaml)，为[问题集](skills/training-triage/examples/scenarios.json)记录应该选的工具、容易误选的工具和判断边界。CI 检查确定性的路由和脚本结果。`guard` 是人工复核回答时看的条件，未对模型自由回答打分。
- 昇腾专项、msProbe 和算子工具见[可选入口](catalog/msagent.md)。只读清单，未复制上游实现。外部工具与本仓有相近功能时按输入分流，例如梯度曲线只定位到更新，msProbe 数据才适合继续追到算子。

## 目录之间的约定

- `skills/<name>/` 独立安装。入口写在 `SKILL.md`，确定的计算由 `scripts/` 实现，按需查阅 `references/`。各自保留可公开的合成输入和 `tests/`。不依赖另一个 Skill 的私有 Python 模块。
- `workflows/` 记录工程师如何在多个工具间传递证据。交接包含作业与尝试编号、Rank 与更新窗口、固定条件与工作量、带单位的原始证据位置和剩余疑问。
- `catalog/` 提供外部实现的原文、许可链接和适用条件。不自动安装依赖。外部工具需要设备、网络或写入权限时，先核对当前任务授权。
- [优化验收](examples/walkthrough.py)和[故障恢复](examples/recovery.py)用同一案例里的合成材料跑多个公开入口，不读取用户文件。
- [toolbox.py](scripts/toolbox.py) 负责查目录、演示和安装。目录数据在 [routes.json](skills/training-triage/references/routes.json)。新增能力时同时更新索引、问题集和独立安装测试。`next` 是有条件的建议，不触发下一个程序。
- 目录级 [tests](tests) 负责验证公开示例、独立安装和跨工具边界。命令行输出写到标准输出，诊断错误写到标准错误。不同入口的退出码语义见各自说明。

独立问题、有代表性的输入和能推翻错误结论的反例齐全，再考虑增加入口。只有后端字段不同，就先加到现有读取逻辑。多项结果足以支持结论时，把操作顺序写成工作示例。

## 两项容易混淆的对比

- 两套训练日志里谁完成同样工作更快，交给 `training-run-compare`。观察值、实验条件和验收目标分别列出。两份输入里的 Step 30 可能属于不同尝试，不能自动合并。
- 两份采集里同一 Rank 的通信差多少，交给 `fsdp2-profile-analysis` 的 `step_summary.py`。端到端收益需要额外核实同一工作量和实际路径。若无法对齐采集步和更新步，两份结论应并列保留。

## FSDP2 内部结构

逐层归因、预取、梯度同步和跨卡差异共用一份事件及窗口。把这些计算放在同一入口，便于复查报告里的分母和关联证据。

### 代码按证据分工

脚本入口在 [scripts](skills/fsdp2-profile-analysis/scripts)，内部代码在 [fsdp_profile](skills/fsdp2-profile-analysis/scripts/fsdp_profile)。只想用工具可以跳过这一节，直接看[命令示例](skills/fsdp2-profile-analysis/references/commands.md)。

| 改动 | 主要位置 | 要守住的边界 |
| --- | --- | --- |
| 适配新的导出格式或字段 | `ascend.py`、`ascend_links.py`、`trace_stream.py` | 在读取时处理单位、设备和连接索引。证据不足时只交出能确认的记录 |
| 调整窗口、并发或跨卡统计 | `timeline.py`、`windows.py`、`exposure.py`、`timing.py` | 区间用整数纳秒，按交集切分。组级和实例级各自加回未掩盖通信总量 |
| 适配新版本 FSDP 标记 | `fsdp.py`、`prefetch.py` | 只消费规范化事件。模块、方向、拷出与需求时刻分别判断 |
| 新增排查建议或报告视图 | `triage.py`、`report_sections.py`、`render_report.py` | 用分析结果生成可核对的结论。展示层不从算子名重新推断 FSDP 归属 |
| 组合以上步骤 | `pipeline.py` 和各命令行入口 | 先校验完整性，再输出 JSON。输入不足时缩小结论范围 |

例如，将来要支持另一种设备，先在读取层说明哪些是框架范围、哪些是设备事件、如何从一端追到另一端。如果只有 Host 标记，就先提供 Host 级视图。等到有可复查的设备轨道和事件关联，再开放设备占比和逐模块分析。保持既有命令、JSON 字段的语义及旧报告可读性。

## 回归检查

```bash
python3 -B scripts/check.py
```

[GitHub Actions](.github/workflows/check.yml) 在 Python 3.9、3.12 和 3.14 的 CPU 环境执行相同命令。Python 3.9 跳过需要 tomllib 的 TOML 用例。每个 Skill 的测试使用独立解释器。测试合成配置、日志和采集，不拉起分布式训练。新增检查同时准备一个反例，例如移除设备连线时收回归因、改变有效 token 时收回提速声明、只剩配置时收回短训通过判断。

[训前检查验收](skills/training-preflight/references/evaluation.md) · [对照实验验收](skills/training-run-compare/references/evaluation.md) · [性能采集验收](skills/fsdp2-profile-analysis/references/evaluation.md) · [统计方法](skills/fsdp2-profile-analysis/references/methodology.md)
