# 训练 Infra 工程师的 Skill 工具箱

一个训练改动通常要回答三个问题。开跑前要知道配方是否自洽，跑完要知道实际收益，遇到异常还要追到训练代码和设备事件。每个问题都有独立的输入和能验收的结果，所以保留三个入口。可以从任意一项开始。

| 用户的问题 | 本仓负责的部分 | 交给其他工具或工程师 |
| --- | --- | --- |
| 如何设计和启动实验 | [训前检查](skills/training-preflight/SKILL.md)核对配置、数据和短训证据 | 目标仓实现模型和加载器，运行平台负责启动和调度 |
| 换一版实现有什么影响 | [两轮对比](skills/training-run-compare/SKILL.md)按更新、有效工作量和控制条件比较 | 训练团队定义精度、成本与稳定性要求，决定是否扩大试验 |
| 慢在通信、计算还是别处 | [FSDP2 分析](skills/fsdp2-profile-analysis/SKILL.md)给出窗口、设备事件和模块关联 | 结合后端通信工具和目标实现验证可疑路径 |
| 数值变化、故障恢复和合入评审 | [排查与恢复流程](workflows/recovery.md)列出先后次序、反例与待补材料 | 逐算子比对、现场处置和保存加载仍使用相应框架或[上游专项工具](catalog/README.md) |

## 目录之间的约定

- `skills/<name>/` 独立安装。入口写在 `SKILL.md`，确定的计算由 `scripts/` 实现，按需查阅 `references/`。各自保留可公开的合成输入和 `tests/`。不依赖另一个 Skill 的私有 Python 模块。
- `workflows/` 记录工程师如何在多个工具间传递证据。交接包含作业与尝试编号、Rank 与更新窗口、固定条件与工作量、带单位的原始证据位置和剩余疑问。
- `catalog/` 提供外部实现的原文、许可链接和适用条件。不自动安装依赖。外部工具需要设备、网络或写入权限时，先核对当前任务授权。
- 根目录的 [walkthrough.py](examples/walkthrough.py) 只演示合成任务，不接受训练数据。各 Skill 的入口可单独调用。没有总控服务或永久状态。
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
