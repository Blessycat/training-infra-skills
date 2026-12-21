# 换了一个专家计算实现，是否值得保留？

先写下想验证的变化，例如“只切换融合专家实现，其他条件固定，每百万有效 token 少用 5% 卡时”。这和“吞吐增加 5%”是两种目标。固定卡数时，成本降低 5% 需要吞吐增加约 5.2632%。

## 1. 留下能使两轮可比的材料

使用 [training-preflight](../skills/training-preflight/SKILL.md)。保存展开后的两份配置、代码版本、设备拓扑、训练起点、精度、数据顺序和有效监督统计。核实[路由与每张卡的负载](../skills/training-moe-balance/SKILL.md)、专家数、容量策略、丢弃和[打包标签](../skills/training-packing-check/SKILL.md)。假如切换内核时也改了路由策略，需要分成两次实验。

用独立的短训检查每个 DP 分片都有真实监督、参数发生更新、目标算子确实执行。开关置位只能说明选择意图。用户尚未要求执行时，给出需要补的最小记录即可。

## 2. 先问工作量，再问时间

用 [training-run-compare](../skills/training-run-compare/SKILL.md) 对齐同一区间的已提交更新。先检查 `window.only_a`、`window.only_b` 和 `streams`，再看 `comparability`。一边中途重启时先分开尝试，保留失败重算成本，不把它们混入稳态。

| 观察 | 先做什么 | 什么时候停 |
| --- | --- | --- |
| 步时短了，监督量也变了 | 核对[样本消费](../skills/training-sample-audit/SKILL.md)、过滤、打包和 loss mask | 固定样本前，不能归因给内核 |
| loss 分叉 | 查起始权重、下一批样本、梯度累积和随机性 | 输入不同就先查数据路径，见[排查顺序](recovery.md) |
| 吞吐目标满足，显存证据不足 | 补与预算同口径的全卡峰值 | 保留吞吐结果，不能宣布整个改动验收通过 |
| 通信疑似拖慢更新 | 找运行尝试、Rank、采集窗口和同步标记 | 找不到对应窗口时不继续推断具体层 |

### 把同一个对比结果交给梯度检查

```bash
A=skills/training-run-compare
OUT=$(mktemp -d) &&
python3 "$A/scripts/compare.py" "$A/examples/base.txt" "$A/examples/candidate.txt" \
  --facts "$A/examples/facts.json" --json > "$OUT/pair.json" &&
python3 skills/training-loss-spike/scripts/spikes.py "$OUT/pair.json" \
  --side b --metric grad_norm --history 1 --factor 3
```

这里只用一条历史观测演示字段交接。真实实验要按正常波动选窗口和阈值。[尖刺工具](../skills/training-loss-spike/SKILL.md)只读两轮共同窗口。若要查所有步和单边异常，另给完整指标 CSV。

## 3. 查采集时交接原始位置

```text
实验 B，第 2 次启动，Rank 0，优化器更新 70 至 72。
可疑现象是实际吞吐低于目标，样本顺序与监督量一致，已确认新调用出现。
原始位置是该次运行的日志行、配置标识和设备采集。
先验证更新与 profiler Step 的关联，再查通信和计算的变化。
```

用 [FSDP2 的整步对比](../skills/fsdp2-profile-analysis/references/commands.md) 对齐真实存在的采集窗口。若定位到某层 AllGather，核实预取标记、拷出和需求点。若指向 AllToAllV，先看同一通信组的各个 Rank 到达时间、收发量及专家负载，不能仅凭通信名断言具体并行策略。

改动后只改变一个变量，回到步骤 2。想合入时同时交付真实路径命中、数值、吞吐、显存和关闭开关后的回退行为。若声称节约端到端成本，补上[整轮保存、启动和重试开销](../skills/training-goodput/SKILL.md)。改变卡数另看[强弱扩展](../skills/training-scaling/SKILL.md)。

## 可复现的反例

```bash
python3 examples/walkthrough.py
python3 examples/walkthrough.py --without-map
```

本例同时构造作业墙钟和 Rank 0 的设备采集。三次更新各有 10,000 个有效 token，墙钟从每次 120 ms 缩短到 110 ms，吞吐提高约 9.09%。Rank 0 的 Stage 配对差中位数为 −2 ms，变化在 Free，未被计算覆盖的通信没有减少。单卡的 2 ms 不能直接解释整轮的 10 ms。

第二条命令保留相同日志，但去掉合成的同步记录。工具只能给出吞吐变化。真实采集不能沿用示例里的映射。
