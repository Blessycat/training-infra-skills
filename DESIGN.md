# fsdp-skills 的边界

这个仓库面向排查分布式训练性能的工程师。第一件要做好的事，是拿到一份 profile 后，能从一次慢 Step 一直查到 FSDP 参数组的某次通信。当前只发布一个 [fsdp2-profile-analysis](skills/fsdp2-profile-analysis/SKILL.md)。

### 为什么保留一个入口

“这次反向卡在哪里”往往要先分开前反向和更新，再看通信组、模块、预取，最后回到其他 Rank 查谁先到达。中间换一次窗口，结论就可能变。把这几步放在同一次分析中，能让报告里的每个数字回到同一份采集、同一个 Rank 和同一条时间轴。

用户无需预先知道问题出在预取、梯度同步还是专家通信。逐层归因、预取、跨卡比较共用这一个入口。只有任务有了独立的输入、权限和验收条件时，才值得新增 Skill。举例来说，启动训练采集要操作集群，修改并行配置做吞吐实验要控制变量并能回滚。这两件事都留在当前只读分析的范围外。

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

### 怎样判断改动有效

在仓库根目录运行以下测试。

```bash
python3 -B -m unittest discover -s skills/fsdp2-profile-analysis/tests -v
```

除了数字算对，还要检验能否在证据变少时收回结论。拿掉设备拷出任务，层名和 AG 时间应当保留，设备间隔应当缺失。把两个设备事件指向同一个连接，自动归因应当放弃。补上可信映射后，能定位的通信会增加，整步耗时应当保持不变。

公开测试只使用合成数据。接入新版本时，在有权限的环境里用同一轮原始导出复核整步汇总，并抽查下发与拷出的连线。真实 trace、配置和报告都留在仓库之外。

[验收题与预期结果](skills/fsdp2-profile-analysis/references/evaluation.md) · [统计方法](skills/fsdp2-profile-analysis/references/methodology.md) · [实现依据](skills/fsdp2-profile-analysis/references/sources.md)
