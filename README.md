# fsdp-skills

**离线分析 PyTorch FSDP2 训练，追踪一次设备通信究竟能归到哪个模块。**

[fsdp2-profile-analysis](skills/fsdp2-profile-analysis/SKILL.md) 支持 Ascend NPU 的设备轨道、跨卡和多步统计，也能读取 TorchTitan 等训练框架导出的 PyTorch Chrome Trace 标记。脚本只用 Python 3.9+ 标准库，无需安装 PyTorch 或连接训练设备。输出为可复查的 JSON 和无外部依赖的中文 HTML。

## 快速体验

在仓库根目录运行。以下命令只生成合成数据，输出目录由 `mktemp` 创建。

```bash
S="$PWD/skills/fsdp2-profile-analysis"
OUT=$(mktemp -d)
python3 "$S/examples/make_demo.py" "$OUT/demo"
python3 "$S/scripts/analyze_profile.py" "$OUT/demo/A" --inspect
python3 "$S/scripts/analyze_profile.py" "$OUT/demo/A" --rank 0 --step 7 \
  --group-map "$OUT/demo/groups.json" \
  --layer-map "$OUT/demo/layers-step7.json" > "$OUT/analysis.json"
python3 "$S/scripts/render_report.py" "$OUT/analysis.json" --standalone > "$OUT/report.html"
echo "$OUT/report.html"
```

打开最后一行打印的文件。合成的 100 ms 窗口含 76 ms 计算、21 ms 未掩盖通信和 3 ms Free。22 ms 计算通信重叠已经包含在计算内。

| 21 ms 未掩盖通信的拆分 | 时长 | 能确认什么 |
|---|---:|---|
| 已关联模块 | 13 ms | `layers.1` 的 AG、RS 分别独占 3、6 ms，`layers.2` 的 AG 独占 4 ms |
| 其他或未关联 | 5 ms | 有通信实例，缺少唯一的模块证据 |
| 多实例共享 | 2 ms | AG 与专家通信同时发生，不能各算 2 ms |
| 未匹配 | 1 ms | 官方轨道有通信暴露，实例明细未覆盖 |

**试着去掉两个映射参数重跑。** 自动关联只能确认其中 9 ms，未掩盖通信仍为 21 ms。映射增加了归属证据，不改变测量结果。

## 作为 Agent Skill 使用

把完整的 [技能目录](skills/fsdp2-profile-analysis) 放到客户端的技能搜索路径，保持目录名 `fsdp2-profile-analysis`。Codex 用户可放在 `~/.codex/skills/` 下。如果有同名版本，先审阅差异。重新加载后可这样提问。

> 使用 $fsdp2-profile-analysis 分析这次采集的 Rank 0、Step 7。逐微步列出哪些 AllGather 和 ReduceScatter 能定位到模块。对比其他 Rank，区分已观察到的现象和需要验证的原因。

## 按证据选择入口

| 已有数据 | 脚本 | 分析范围 |
|---|---|---|
| Ascend PyTorch Profiler SQLite | `analyze_profile.py` | 官方三轨、窗口裁切、微步、AG/RS、Host、热点和空闲段 |
| 同轮多个 Rank 的整步 CSV | `analyze_profile.py --cluster` | 同步号的 Stage、分项偏差、并列与候选筛查 |
| 一轮或两轮整步 CSV | `step_summary.py` | 指定独立步号、中位数、MAD、P95、B − A 配对差 |
| Chrome Trace JSON 或 gzip | `trace_markers.py` | FSDP2 Host 标记。只有明确提供官方 Overlap Analysis PID 才计算设备三轨 |
| 已分段的历史归档 | `replay_stages.py` | 校验已有分段和通信分桶 |
| 上述分析产生的 JSON | `render_report.py --standalone` | 本地打开的 HTML 报告 |

继续使用上面的合成目录即可试跑其他入口。

```bash
python3 "$S/scripts/analyze_profile.py" "$OUT/demo/A" --cluster --step 7 > "$OUT/ranks.json"
python3 "$S/scripts/step_summary.py" "$OUT/demo/A" --rank 0 --steps 7 8 9 \
  --candidate "$OUT/demo/B" > "$OUT/steps.json"
python3 "$S/scripts/trace_markers.py" "$OUT/demo/host.json.gz" --step 7 > "$OUT/host.json"
for name in ranks steps host; do
  python3 "$S/scripts/render_report.py" "$OUT/$name.json" --standalone > "$OUT/$name.html"
done
```

## 解读边界

- Host 标记能说明框架在调用什么。自动逐层归属还要有唯一的 CANN 连接和同一线程内相容的 FSDP2 标记，或经核实的事件映射。没有证据时保留未关联时间。
- 显式预取标记不保证参数已就绪。AG 完成与独立需求点的差值、RS 反向收尾都需要额外设备边界。通信暴露不能直接换算为优化收益。
- 对比前核实工作量、并行配置、采集开关及稳态范围。带采集的耗时不能代替无采集的吞吐基准。当前不解析原生 CUDA kernel 的通信暴露、二进制 Nsight 报告或 Perfetto protobuf。
- 输入数据不会被脚本上传。JSON 可能含映射证据，HTML 可能含模块名、通信组名和算子名。分享前检查敏感信息，真实采集和生成报告应保存在仓库之外。

## 验证与参考

```bash
python3 -B -m unittest discover -s skills/fsdp2-profile-analysis/tests -v
```

[合成案例与验收预期](skills/fsdp2-profile-analysis/references/evaluation.md) · [统计口径](skills/fsdp2-profile-analysis/references/methodology.md) · [逐层关联和映射格式](skills/fsdp2-profile-analysis/references/attribution.md) · [TorchTitan 诊断与反例](skills/fsdp2-profile-analysis/references/diagnosis.md) · [来源与借鉴](skills/fsdp2-profile-analysis/references/sources.md)

测试覆盖合成数据库、区间守恒、错误映射、截断输入和命令行回放。部署到新的 PyTorch / CANN 版本时，请先用同版本实际采集复核整步数据和关联样本。
