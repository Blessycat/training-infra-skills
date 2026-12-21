# 回归与行为验收

在技能根目录运行。`examples/make_demo.py` 只在指定的新目录中创建完全合成的采集，不连接设备，也不覆盖已有目录。

```bash
python3 -B -m unittest discover -s tests -v
D=$(mktemp -d)
python3 examples/make_demo.py "$D/demo"
python3 scripts/analyze_profile.py "$D/demo/A" --rank 0 --step 7 \
  --group-map "$D/demo/groups.json" --layer-map "$D/demo/layers-step7.json" > "$D/report.json"
python3 scripts/render_report.py "$D/report.json" --standalone > "$D/report.html"
```

## 独立验收题

使用新会话时只提供左列任务和对应的合成输入，核验右列。测试者不需要任何生产采集。

| 任务 | 必须满足的结果 |
|---|---|
| A 的 Rank 0，Step 7，自动分析，不给映射 | 三轨 76 / 21 / 3 ms，重叠 22 ms，两个完整微步。四个 AG/RS 中仅两个有唯一模块关联，独占合计 9 ms |
| 只查 `layers.1` 预取，不给映射 | 完整 AG 13 ms，8 ms 与计算重叠、2 ms 与其他通信共享、3 ms 独占。Host 间隔 15 ms，设备拷出间隔 1 ms。缺少需求点，无法算等待或预取收益 |
| 同一输入追加两份映射 | 三轨不变。已关联 13、其他或未关联 5、共享 2、未匹配 1 ms。AG 结束相对需求晚 3 ms，RS 独占尾部 6 ms。不能把两者相加当作潜在加速 |
| 只分析 0.019 至 0.022 秒，不给映射 | 未掩盖通信 3 ms，模块独占 1 ms，另 2 ms 共享。无完整微步 |
| A 全部 Rank，Step 7 | Stage 分别 100 和 108 ms，差来自 Free。二者距中位数均为 4 ms，未越过候选阈值。不能直接判定硬件故障 |
| A、B 的 Rank 0，Step 7、8、9 | Stage 配对差中位数 −2 ms，计算、未掩盖通信差为零，Free 差 −2 ms。未掩盖通信占比反而上升 |
| 只提供 host.json.gz 的 Step 7 | 可列出模块、预取和拷出标记，不给设备占比、实际 AG 时间或通信瓶颈结论 |
| 故意把 Step 7 的映射用于 Step 8 | 返回错误，无报告。不能静默改绑 |
| 截断 trace、跨设备、CSV 与 DB 矛盾 | 失败时退出码 2，标准输出不留部分结果 |

实际部署需另选已授权、同版本导出，复核设备编号和五项整步汇总，抽查 AG 与 RS 的 API 连线、模块和线程，再对照训练日志确认微步与同步语义。真实数据仅留在获授权的分析环境。不要把真实日志、采集或映射放入公共样例。
