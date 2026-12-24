# 从一份采集生成报告

以下命令使用 Bash 或 Zsh。需要 Python 3.9+，所有分析在本地完成。把 `S` 设为包含 `SKILL.md` 的目录。完整安装时也可直接设为 `"$HOME/.codex/skills/fsdp2-profiling-analysis"`。

## 先确认采到了哪些 Step

以下以用户目录安装为例。第三行会创建合成数据并打印示例报告的位置。手头有真实数据时跳过第三行，把 `RUN` 换成一轮采集的根目录或一个 `ASCEND_PROFILER_OUTPUT`。

```bash
S="$HOME/.codex/skills/fsdp2-profiling-analysis"
OUT=$(mktemp -d)
python3 "$S/examples/make_demo.py" "$OUT/demo" --report
RUN="$OUT/demo/A"
python3 "$S/scripts/analyze_profile.py" "$RUN" --inspect
```

检查 `rank`、`steps` 和 `has_official_tracks`。`has_framework_connections` 只表示相关表存在，能否认出模块还要逐条检查连接与标记。下例的 Rank 0 和 Step 7 来自示例，真实分析时请换成清单里有的编号。

## 读一个 Step

下方示例使用具备 DB 与官方三轨的 Rank。若该 Rank 在清单中只有 `summary_raw_us`、没有可用的 DB 三轨，单步和多步都用 `step_summary.py`。例如仅分析合成数据的第二张卡可运行 `python3 "$S/scripts/step_summary.py" "$RUN" --rank 1 --steps 7 > "$OUT/analysis.json"`，随后用同一渲染入口。

```bash
python3 "$S/scripts/analyze_profile.py" "$RUN" --rank 0 --step 7 > "$OUT/analysis.json" &&
python3 "$S/scripts/render_report.py" "$OUT/analysis.json" --output "$OUT/report.html"
```

用浏览器打开输出路径。若已按[同窗训练上下文](runtime.md)核实配置，在渲染命令中加 `--context "$OUT/context.json"`。先看时间花在哪一段，再展开逐模块表和预取表。失败时先查标准错误，不要使用空文件。一次分析用一个新的 `OUT`，避免混入上次结果。

只查一段时间时，把 `--step 7` 换成 `--start 0.010 --end 0.095`。单位为秒，相对最早的 `STEP_TIME.startNs`，左闭右开。缺少 `STEP_TIME` 时还要提供从元数据核对过的 `--origin-ns`，不能用第一个 kernel 的起点代替。没有完整 Step 边界时不配对拷出。

## 例子里的额外证据

快速体验的 `demo/report.html` 附带了一份已知的组用途和设备依赖。上面的 `report.html` 只用了自动关联。两者的未掩盖通信都是 21 ms，能归到具体模块的部分分别为 13 ms 和 9 ms。下面的命令可以复现前者。

```bash
python3 "$S/scripts/analyze_profile.py" "$RUN" --rank 0 --step 7 \
  --group-map "$OUT/demo/groups.json" --layer-map "$OUT/demo/layers-step7.json" \
  > "$OUT/with-map.json" &&
python3 "$S/scripts/render_report.py" "$OUT/with-map.json" --output "$OUT/with-map.html"
```

映射只能用于产生它的那一轮数据。[逐层归因和映射格式](attribution.md)解释了需要额外核对的字段。

## 多张卡、多步，或只有 Trace

```bash
python3 "$S/scripts/analyze_profile.py" "$RUN" --cluster --step 7 > "$OUT/ranks.json"
python3 "$S/scripts/step_summary.py" "$RUN" --rank 0 --steps 7 8 9 \
  --candidate "$OUT/demo/B" > "$OUT/steps.json"
python3 "$S/scripts/trace_markers.py" "$OUT/demo/host.json.gz" --step 7 > "$OUT/host.json"
for name in ranks steps host; do
  python3 "$S/scripts/render_report.py" "$OUT/$name.json" --output "$OUT/$name.html"
done
```

- 至少两张卡的同轮整步 CSV 可以做跨卡比较。归档 CSV 格式见[统计方法](methodology.md)。
- 去掉 `--candidate` 就能统计一轮的多个 Step。两轮比较前，先核对步号、工作量、并行配置和采集设置。
- Trace 支持 JSON 和 gzip。没有 `ProfilerStep` 时可省略 `--step`。多个 Host 进程用 `--pid`。只有能确认官方 Overlap Analysis 轨道与所选进程属于同设备、同一次采集时，才加 `--overlap-pid`。原生 CUDA kernel、二进制 Nsight 报告和 Perfetto protobuf 不在设备归因范围内。
- 只剩历史分段文件时，按[回放格式](methodology.md)核对输入，再运行 `python3 "$S/scripts/replay_stages.py" "$STAGES" "$COMM"`。回放无法补回单次通信的设备证据。

脚本不联网。JSON 可能含模块名、组成员和手工核验记录，HTML 可能含模块名、组名、算子和调用名。请把输出放在公开仓库以外。


## 输出兼容性

用 `--output` 新建交互式完整 HTML 文件，已有文件不会覆盖。旧版分析 JSON 若缺少新增字段，报告显示缺测项，有原采集时优先重跑分析。仅需标准输出上的无脚本完整文档时用 `--standalone`。不带渲染选项时在标准输出生成完整交互 HTML。原有内联片段改用 `--fragment`，该兼容模式不读取上下文。
