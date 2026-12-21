# 训练 Infra 工程师的 Skill 工具箱

工具箱按训练工程任务组织。每个 Skill 负责一项可独立验证的工作，说明适用条件、所需输入、分析方法、输出和限制。[工具目录](skills/README.md)按作业启动、训练数据、数值、故障、性能和实验六个领域索引。

## 工具的职责

| 类型 | 选择依据 | 输出 |
| --- | --- | --- |
| 任务分流 | 当前目标、已有材料和用户明确提供的约束 | 推荐工具、选择依据和缺少的材料 |
| 通用检查 | 训练过程中的配置、输入、事件、指标和统计范围 | 可复核的观测值、差异和未验证项 |
| 专项检查 | 已确认的模型约定、框架实现、设备或文件格式 | 该实现和采集范围内的结论 |
| 跨工具流程 | 一个工程任务涉及多类证据 | 需要传递的记录、执行条件和判断范围 |

通用检查只使用当前任务提供的条件。样本消费关注实际出现的样本和次数。批次检查关注字段、批量维度和有效目标。模型特有的预测规则由对应专项处理。任务、输入和判定方法相同，仅字段或格式有差别时，优先扩展已有读取逻辑。

## 选择与衔接

[training-triage](skills/training-triage/SKILL.md) 根据目标和输入筛选工具。识别到某种文件格式只能说明存在一类记录。缺少选择依据时返回未决结果。`action` 描述需要核实的条件，兼容字段 `next` 为空。已明确分析目标时，可以直接运行相应工具。

[实验设计与验收](workflows/experiment.md)和[故障排查与恢复](workflows/recovery.md)说明如何组合工具。交接时保留作业与运行尝试、记录来源、进程和设备、更新范围、计量单位及原始证据位置。

- 训练日志按更新、有效工作量和墙钟时间比较。标量检查可读取对比报告中的共同记录，完整时间范围需要原始日志。
- 性能采集按进程、设备和事件窗口分析。将设备事件用于解释训练更新前，需要查明两种时间轴的对应关系。
- 续训核验按实际保存边界和恢复约定检查。将数值偏差归到具体调用前，需要核对输入、初始状态和调用顺序。

## 目录与维护

- `skills/<name>/` 可独立安装。`SKILL.md` 说明任务和使用方法，`scripts/` 存放计算逻辑，`references/` 存放补充说明。单个 Skill 无需导入其他 Skill 的私有模块。
- [toolbox.py](scripts/toolbox.py) 读取 [routes.json](skills/training-triage/references/routes.json)，提供查询、安装和演示命令。`catalog/` 记录外部实现、适用条件和许可链接。
- [tests](tests) 验证目录一致性、独立安装和跨工具数据传递。[实验](examples/walkthrough.py)和[恢复](examples/recovery.py)脚本使用合成数据。
- 增加工具时同步更新索引、任务描述和独立安装测试。为通用任务准备不同训练设置的用例，为每项专项检查保留条件不满足时的反例。

## 外部工具与设计参考

- 参考[按领域列问题和提示词的目录](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/README.md)，为每项列出分析任务、所需输入和检查范围。安装器支持平铺或按领域分组，参考[项目级安装位置](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/src/msagent/skills/installer.py)及[清单发现机制](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/src/msagent/skills/factory.py)。
- 参考[快慢卡场景评测](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/tests/benchmark/benchmarks/cluster_fast_slow_rank_skill.yaml)，为[问题集](skills/training-triage/examples/scenarios.json)记录应该选的工具、容易误选的工具和判断边界。CI 检查确定性的路由和脚本结果。`guard` 是人工复核回答时看的条件，未对模型自由回答打分。
- 昇腾专项、msProbe 和算子工具见[可选入口](catalog/msagent.md)。只读清单，未复制上游实现。功能相近时，依据采集方式和文件格式选择对应实现。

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

接入新设备时，在读取层区分框架范围和设备事件，记录事件如何关联。只有主机标记时，结论限制在主机侧。具备可复核的设备时间线和关联证据后，才提供设备占比和逐模块分析。保留已有命令、JSON 字段语义和旧报告的可读性。

## 回归检查

```bash
python3 -B scripts/check.py
```

[GitHub Actions](.github/workflows/check.yml) 在 Python 3.9、3.12 和 3.14 的 CPU 环境执行相同命令。Python 3.9 跳过需要 tomllib 的 TOML 用例。每个 Skill 的测试使用独立解释器。测试合成配置、日志和采集，不拉起分布式训练。回归测试同时覆盖材料缺失、工作量不一致、输入无法配对和专项条件不成立的情况。

[训前检查验收](skills/training-preflight/references/evaluation.md) · [对照实验验收](skills/training-run-compare/references/evaluation.md) · [性能采集验收](skills/fsdp2-profile-analysis/references/evaluation.md) · [统计方法](skills/fsdp2-profile-analysis/references/methodology.md)
