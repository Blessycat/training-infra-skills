"""Additional report sections. User data reaches HTML only through escaped cells."""

from html import escape


def ms(ns):
    return "—" if ns is None else f"{ns / 1e6:,.6f}".rstrip("0").rstrip(".")


PHASE = {
    "forward": "前向",
    "backward": "反向",
    "optimizer": "优化器调用",
    "between_optimizers": "两次优化器调用之间",
    "outside": "标记外",
    "ambiguous": "标记冲突",
}


def _names(members):
    return " ＋ ".join(f"{m.get('label') or m['group']} / {m['op']}" for m in members)


def stages(data, table):
    rows = data.get("segments", [])
    if not rows:
        return ""
    out = ['<div class="section-content"><h3>时间花在哪一段？</h3>']
    important = [
        r for r in data.get("checks", []) if r["code"] in ("between_optimizers", "micro_leader")
    ]
    if important:
        out.append(
            '<div class="reading">'
            + "".join("<p>" + escape(r["observation"]) + "</p>" for r in important)
            + "</div>"
        )
    out.append(
        '<div class="text-small">按框架标记切分同一条设备时间线。区间以秒计，从采集原点算起。最后一列只列该段未掩盖通信中时间最长的组合。</div>'
    )
    if len(rows) > 12:
        out.append(f"<details><summary>查看 {len(rows)} 段时间</summary>")
    values = []
    for row in rows[:512]:
        label = PHASE[row["kind"]]
        if row.get("index") is not None:
            label += f" #{row['index']}"
        top = row["buckets"][:1]
        leading = "—"
        if top:
            leading = (_names(top[0]["members"]) or "未匹配") + f" · {top[0]['seconds']:.4g} s"
        values.append(
            [
                label,
                f"{row['start_s']:.6f}–{row['end_s']:.6f}",
                *(
                    f"{row[k] / 1e9:.6g}"
                    for k in ("compute_ns", "exposed_ns", "free_ns", "unclassified_ns")
                ),
                leading,
            ]
        )
    out.append(
        table(
            ["阶段", "区间 / s", "计算 / s", "未掩盖 / s", "Free / s", "未分类 / s", "主要通信"],
            values,
        )
    )
    if len(rows) > 512:
        out.append("<p>仅显示前 512 段，完整数据见 JSON。</p>")
    if len(rows) > 12:
        out.append("</details>")
    calls = data.get("alltoallv_context", [])
    if calls:
        out.extend(
            [
                "<details><summary>哪些调用发起了 AllToAllV？</summary>",
                '<p class="text-small">仅统计能沿连接追到下发线程的实例。外层标记只反映调用关系。反向中出现前向调用，可能来自重计算，需结合代码确认。</p>',
                table(
                    ["通信组", "已识别的外层调用", "实例", "选区独占 / ms", "其中前反向内 / ms"],
                    [
                        [
                            x["group"],
                            " → ".join(x["parents"]) or "未确认",
                            x["count"],
                            ms(x["exclusive_ns"]),
                            ms(x["in_micro_ns"]),
                        ]
                        for x in calls[:128]
                    ],
                ),
                "</details>",
            ]
        )
        if len(calls) > 128:
            out.append("<p>仅显示前 128 组调用。</p>")
    out.append("</div>")
    return "\n".join(out)


def _timeline(entry):
    """Actual time order, not a concatenation of category totals."""
    if not entry.get("timeline"):
        return ""
    keys = {
        "compute": ("有计算", "var(--viz-series-1)"),
        "shared": ("其他通信同时在跑", "var(--blue)"),
        "exclusive": ("仅这次 AG", "var(--viz-series-2)"),
        "other": ("其余", "var(--secondary)"),
    }
    start = entry["relative_start_ns"]
    total = entry["in_window_ns"]
    caption = f"{entry['module']} · {PHASE[entry['prefetch']]} · {entry['op']}"
    out = ['<div class="card section-content">', f"<strong>{escape(caption)}</strong>"]
    left = 0
    components = []
    if len(entry["timeline"]) <= 1024:
        out.append(
            '<div class="allocation" role="img" aria-label="AG 从开始到结束的分段时间，单位毫秒">'
        )
        for k, value in entry["timeline"]:
            name, color = keys[k]
            title = f"{name} · 第 {ms(left)} 至 {ms(left + value)} ms"
            out.append(
                f'<div class="allocation-segment" style="width:{value * 100 / total:.10f}%;background:{color}" title="{escape(title)}"></div>'
            )
            left += value
        out.append("</div>")
    else:
        out.append('<div class="text-small">片段过多，仅展示分项合计。</div>')
    for k, (name, color) in keys.items():
        value = sum(n for key, n in entry["timeline"] if key == k)
        if value:
            components.append(
                f'<span class="legend-item"><i class="swatch" style="background:{color}"></i>{name} {ms(value)} ms</span>'
            )
    out.append('<div class="legend text-small">' + "".join(components) + "</div>")
    detail = f"相对采集原点 {ms(start)}–{ms(start + total)} ms，AG 持续 {ms(total)} ms。"
    if entry.get("exclusive_tail_ns"):
        detail += f"最后连续 {ms(entry['exclusive_tail_ns'])} ms 只有这次通信。"
    gap = entry.get("copy_gap_ns")
    if gap is not None:
        unit = f"{gap / 1000:.6g} µs" if gap < 1e6 else f"{ms(gap)} ms"
        detail += f"结束 {unit} 后开始拷出。"
    else:
        detail += "未确认设备拷出时刻。"
    out.append(f'<p class="text-small">{escape(detail)}</p></div>')
    return "\n".join(out)


def prefetch(info, table):
    summary = info.get("prefetch_summary", {})
    groups = summary.get("groups", [])
    if not groups:
        return (
            '<p class="text-small">没有可核验的预取标记，实际是否预取尚不清楚。</p>'
            if summary
            else ""
        )
    complete = int(summary["complete_named_ag"])
    count = int(summary["matched_prefetch"])
    out = [
        "<h3>预取的参数来得及用吗？</h3>",
        f"<p>选区内有 {complete} 次完整、已命名的 AllGather，其中 {count} 次由带预取标记的调用发起。进入预取范围后可能没有再次发起通信。仅凭这些标记也无法区分默认策略和手动配置。</p>",
    ]
    out.append(
        table(
            [
                "方向",
                "预取标记",
                "实际关联 AG",
                "累计 / ms",
                "与计算重叠 / ms",
                "与其他通信共享 / ms",
                "独占 / ms",
                "其余 / ms",
            ],
            [
                [
                    PHASE[g["direction"]],
                    g["marker_count"],
                    g["ag_count"],
                    *(
                        ms(g[k]) if g["ag_count"] else "—"
                        for k in (
                            "in_window_ns",
                            "compute_overlap_ns",
                            "shared_exposed_ns",
                            "exclusive_ns",
                            "unclassified_ns",
                        )
                    ),
                ]
                for g in groups
            ],
        )
    )
    out.append(
        '<p class="text-small">逐次累计可能重复覆盖同一段时间。共享指没有计算、但还有别的通信同时在跑。其余表示未归入上述三类的部分。标记和 AG 分别按完整落在选区内计数。</p>'
    )
    if not count:
        out.append("<p>只有标记，不能确认实际预取时长。</p>")
        return "\n".join(out)
    partners = []
    for g in groups:
        for row in g.get("shared_with", []):
            partners.append([PHASE[g["direction"]], _names(row["members"]), ms(row["shared_ns"])])
    if partners:
        out.append(
            "<details><summary>预取和哪些通信同时发生？</summary>"
            + table(["方向", "同一时段的其他通信", "共享 / ms"], partners[:128])
            + ("仅显示前 128 个组合。" if len(partners) > 128 else "")
            + "</details>"
        )
    active = sorted(
        [r for r in info["events"] if r.get("prefetch") and r.get("module") and not r["clipped"]],
        key=lambda x: (-x["exclusive_ns"], x["start_ns"]),
    )
    if len(active) != count:
        raise ValueError("Prefetch summary disagrees with device events")
    top = active[0]
    available = [r for r in active if "copy_gap_ns" in r]
    gap = top.get("copy_gap_ns")
    if top["exclusive_ns"]:
        text = f"{top['module']} 的{PHASE[top['prefetch']]} AG 独占 {ms(top['exclusive_ns'])} ms，在带预取标记的实例中居首。"
        if gap is not None:
            text += f"AG 完成后 {ms(gap)} ms，设备开始第一次可追踪的拷出。"
        out.append(f'<div class="reading">{escape(text)}</div>')
    out.append(_timeline(top))
    if available:
        tight = min(available, key=lambda x: x["copy_gap_ns"])
        if tight is not top:
            out.append(
                "<details><summary>对比拷出间隔最短的一次</summary>"
                + _timeline(tight)
                + "</details>"
            )
    out.append(
        "<p>从 AG 结束到设备开始拷出的间隔，能帮你找到两者紧挨着的层。要判断计算等了多久，还需要独立的参数需求时刻。拷出本身可能已经等过 AG。</p>"
    )
    out.append(
        table(
            [
                "方向",
                "Host 配对",
                "下发到拷出标记中位 / ms",
                "设备配对",
                "设备间隔中位 / ms",
                "最短 / ms",
            ],
            [
                [
                    PHASE[g["direction"]],
                    g["host_pairs"],
                    ms(g["host_lead_median_ns"]),
                    g["device_pairs"],
                    ms(g["copy_gap_median_ns"]),
                    ms(g["copy_gap_min_ns"]),
                ]
                for g in groups
            ],
        )
    )
    out.append("<details><summary>逐次查看预取、计算重叠与拷出间隔 · ms</summary>")
    out.append(
        table(
            [
                "模块",
                "方向",
                "通信实例",
                "相对起点",
                "AG 时长",
                "有计算",
                "共享",
                "独占",
                "Host 间隔",
                "设备间隔",
            ],
            [
                [
                    x["module"],
                    PHASE[x["prefetch"]],
                    x["op"],
                    ms(x.get("relative_start_ns")),
                    *(
                        ms(x.get(k))
                        for k in (
                            "in_window_ns",
                            "compute_overlap_ns",
                            "shared_exposed_ns",
                            "exclusive_ns",
                            "host_lead_ns",
                            "copy_gap_ns",
                        )
                    ),
                ]
                for x in active[:512]
            ],
        )
    )
    if len(active) > 512:
        out.append("<p>仅显示独占时间最长的 512 次。完整记录见 JSON。</p>")
    out.append("</details>")
    return "\n".join(out)


def layer_summary(info, table):
    layers = info["layers"]
    if not layers:
        return "<p>未确认设备通信与模块的对应关系。</p>"
    totals = []
    for kind in ("AG", "RS"):
        rows = [r for r in layers if r["kind"] == kind]
        if rows:
            maximum = max(r["exclusive_ns"] for r in rows)
            leaders = [r["module"] for r in rows if r["exclusive_ns"] == maximum]
            winner = (
                (leaders[0] if len(leaders) == 1 else f"{len(leaders)} 组并列") if maximum else "—"
            )
            totals.append(
                [
                    kind,
                    len({r["module"] for r in rows}),
                    sum(r["count"] for r in rows),
                    ms(sum(r["exclusive_ns"] for r in rows)),
                    winner,
                    ms(maximum),
                ]
            )
    out = [
        table(
            ["已命名通信", "模块数", "实例数", "独占合计 / ms", "独占最高的分组", "该组 / ms"],
            totals,
        ),
        "<details><summary>查看各模块的 AG 和 RS · 按独占时间排序</summary>",
        table(
            [
                "模块",
                "操作",
                "阶段",
                "通信组",
                "实例",
                "带预取标记",
                "跨边界",
                "累计 / ms",
                "独占 / ms",
            ],
            [
                [
                    r["module"],
                    r["kind"],
                    PHASE.get(r["phase"], "未确认"),
                    r["group"],
                    r["count"],
                    (r["prefetch_count"] or "未见") if r["kind"] == "AG" else "—",
                    r["clipped_count"],
                    ms(r.get("in_window_ns")),
                    ms(r["exclusive_ns"]),
                ]
                for r in layers[:1024]
            ],
        ),
    ]
    if len(layers) > 1024:
        out.append("<p>仅显示前 1024 组，完整记录见 JSON。</p>")
    out.append("</details>")
    return "\n".join(out)


def _callers(row):
    names = [
        p.removeprefix("autograd::engine::evaluate_function: ") for p in row.get("parents", [])
    ]
    return " → ".join(dict.fromkeys(names)) or "—"


def repeated(info, table):
    chains = info.get("repeated_calls", [])
    events = info["events"]
    reentry = [
        r for r in events if r.get("trigger") == "pre_forward" and r.get("host_phase") == "backward"
    ]
    if not chains and not reentry:
        return ""
    out = ["<details><summary>同一模块发起了几次通信？</summary>"]
    if chains:
        out.append(
            '<p class="text-small">在同一个微步、同一 Host 阶段，按模块、通信组、FSDP 方向和操作比较。按提交顺序编号，仅列有独立作用域的多次调用。同名模块的多次调用仍需核实参数范围。</p>'
        )
        rows = [events[i] for indices in chains for i in indices]
        out.append(
            table(
                [
                    "微步",
                    "模块",
                    "方向",
                    "组",
                    "操作",
                    "次序",
                    "触发标记",
                    "外层调用",
                    "独占 / ms",
                    "拷出间隔 / ms",
                ],
                [
                    [
                        r["host_micro"],
                        r["module"],
                        PHASE[r["phase"]],
                        r["group"],
                        r["kind"],
                        f"{r['call_index']}/{r['calls_in_series']}",
                        r["trigger"],
                        _callers(r),
                        ms(r["exclusive_ns"]),
                        ms(r.get("copy_gap_ns")),
                    ]
                    for r in rows[:1024]
                ],
            )
        )
        if len(rows) > 1024:
            out.append("<p>仅列前 1024 次，完整记录见 JSON。</p>")
    if reentry:
        out.append(
            "<p>反向窗口内也出现了前向标记。请核对重计算或模块复用，别把它计成新的微步。</p>"
        )
        out.append(
            table(
                ["微步", "模块", "实例", "触发标记", "外层调用", "独占 / ms"],
                [
                    [
                        r["host_micro"],
                        r.get("module") or "未命名",
                        r["op"],
                        r["trigger"],
                        _callers(r),
                        ms(r["exclusive_ns"]),
                    ]
                    for r in reentry[:128]
                ],
            )
        )
        if len(reentry) > 128:
            out.append("<p>仅列前 128 次。</p>")
    out.append("</details>")
    return "\n".join(out)


def instances(data, table):
    origin = data.get("window", {}).get("origin_ns")
    rows = [r for r in data["fsdp2"]["events"] if r.get("module") or r.get("scope_confirmed")]
    if origin is None or not rows:
        return ""
    path = {
        "verified_map": "事件映射",
        "dispatch_and_map": "下发与映射",
        "cann_and_map": "下发与映射",
        "pytorch_connection_and_marker": "框架连接",
        "cann_connection_and_marker": "CANN 直连",
    }
    return (
        "<details><summary>核对单次 AG / RS 的连接与设备起止时间</summary>"
        '<p class="text-small">时间相对采集原点，保留完整设备边界。只有独占列按选区裁切。事件映射的核验说明仅保留在 JSON。</p>'
        + table(
            [
                "模块",
                "操作",
                "阶段",
                "通信组",
                "实例",
                "来源",
                "连接 ID",
                "起点 / ms",
                "终点 / ms",
                "独占 / ms",
            ],
            [
                [
                    r.get("module") or "未命名",
                    r["kind"],
                    PHASE.get(r.get("phase"), "未确认"),
                    r["group"],
                    r["op"],
                    path.get(r["source"], r["source"]),
                    r.get("connection_id", "—"),
                    ms(r["start_ns"] - origin),
                    ms(r["end_ns"] - origin),
                    ms(r["exclusive_ns"]),
                ]
                for r in rows[:2048]
            ],
        )
        + ("<p>仅展示前 2048 次，完整实例见 JSON。</p>" if len(rows) > 2048 else "")
        + "</details>"
    )


def backend(data, table):
    info = data.get("fsdp2")
    if info is None:
        return ""
    out = ['<div class="section-content"><h3>FSDP2 模块与通信</h3>']
    if "exposure" in info:
        exp = info["exposure"]
        if not info["events"]:
            out.append("<div>没有可识别的 AG / RS 实例，无法推断这些通信是否发生。</div>")
        else:
            total = len(info["events"])
            linked = int(info["linked_events"])
            anonymous = int(info.get("unnamed_scope_events", 0))
            out.append(
                f"<p>设备记录里共找到 {total} 次 AllGather（AG）和 ReduceScatter（RS）。其中 {linked} 次能定位到模块。"
                + (f"另有 {anonymous} 次能确认 FSDP 调用，但缺少模块名。" if anonymous else "")
                + "其他并行组也会使用这两种通信。</p>"
            )
            out.append(
                '<p class="text-small">下表将未被计算覆盖的通信时间分为四类。只有当时仅有一个通信实例，才把这段时间单独记到它名下，称为独占。每段时间只算一次。</p>'
            )
        out.append(
            table(
                ["关联模块 / ms", "其他或未关联 / ms", "多实例共享 / ms", "未匹配 / ms"],
                [
                    [
                        ms(exp[k])
                        for k in ("linked_ns", "other_or_unlinked_ns", "shared_ns", "unmatched_ns")
                    ]
                ],
            )
        )
        out.append(layer_summary(info, table))
        out.append(instances(data, table))
        out.append(repeated(info, table))
        micro = info.get("micro_exposure", [])
        if micro and info.get("linked_events"):
            out.append("<details><summary>按微步查看已关联的 AG 与 RS 暴露 · ms</summary>")
            out.append(
                '<div class="text-small">按时间交集切分。零值只表示没有匹配到独占暴露，不代表没有发起通信。</div>'
            )
            out.append(
                table(
                    ["Step", "微步", "AG", "RS", "其他或未关联", "共享", "未匹配"],
                    [
                        [r["step"], r["index"]]
                        + [
                            ms(r[k])
                            for k in ("ag_ns", "rs_ns", "other_ns", "shared_ns", "unmatched_ns")
                        ]
                        for r in micro
                    ],
                )
            )
            out.append("</details>")
        out.append(prefetch(info, table))
        timed = [
            r for r in info["events"] if "ag_end_minus_need_ns" in r or "rs_exclusive_tail_ns" in r
        ]
        if timed:
            out.append(
                '<div class="text-small">AG 正差表示通信晚于独立需求时刻结束。RS 尾部仅计反向设备计算结束后的独占暴露。两者都不能直接换算为加速收益。</div>'
            )
            out.append(
                table(
                    ["模块", "通信实例", "AG 结束减需求 / ms", "RS 尾部 / ms"],
                    [
                        [
                            r["module"],
                            r["op"],
                            ms(r.get("ag_end_minus_need_ns")),
                            ms(r.get("rs_exclusive_tail_ns")),
                        ]
                        for r in timed[:64]
                    ],
                )
            )
            if len(timed) > 64:
                out.append('<div class="text-small">显示前 64 个带设备边界的实例。</div>')
    markers = info["host_markers"]
    if markers:
        out.append(
            "<details"
            + (" open" if "exposure" not in info else "")
            + "><summary>框架标记 · Host 耗时，不能当作设备通信耗时</summary>"
        )
        out.append(
            table(
                ["模块", "标记", "分片组大小", "次数", "累计 / ms", "并集 / ms"],
                [
                    [
                        r["module"] or "未命名",
                        r["marker"],
                        r["mesh_size"] or "—",
                        r["count"],
                        ms(round(r["sum_s"] * 1e9)),
                        ms(round(r["union_s"] * 1e9)),
                    ]
                    for r in markers[:128]
                ],
            )
        )
        if len(markers) > 128:
            out.append('<div class="text-small">仅显示前 128 组标记。</div>')
        out.append("</details>")
    else:
        out.append('<div class="text-small">未记录支持的 FSDP2 Host 标记。</div>')
    out.append("</div>")
    return "\n".join(out)


def checks(data, table):
    items = data.get("checks")
    if not items:
        return ""
    return (
        "<details><summary>接下来查什么？</summary>"
        + table(["观测", "下一项核验"], [[r["observation"], r["verify"]] for r in items])
        + "</details>"
    )


def summary(data, table):
    head = f"<h2>Rank {escape(str(data['rank']))} · {len(data['steps'])} 个完整 Step</h2>"
    compare = "candidate" in data
    rows = []
    for k, name in (
        ("duration_s", "Stage / ms"),
        ("compute", "计算 / ms"),
        ("uncovered_communication", "未掩盖通信 / ms"),
        ("free", "Free / ms"),
        ("bubble_s", "Bubble / ms"),
        ("uncovered_pct", "未掩盖占比 / %"),
    ):
        mult = 1 if k == "uncovered_pct" else 1000
        line = [name]
        for label in ["baseline", "candidate"] if compare else ["baseline"]:
            if k not in data[label]["stats"]:
                line.extend(["未记录"] * 3)
                continue
            item = data[label]["stats"][k]
            line.extend(f"{item[v] * mult:.4f}" for v in ("median", "mad", "p95"))
        if compare:
            delta = data["paired_median_delta"].get(k)
            line.append("—" if delta is None else f"{delta * mult:+.4f}")
        rows.append(line)
    cols = ["指标", "A 中位数", "A MAD", "A P95"]
    if compare:
        cols += ["B 中位数", "B MAD", "B P95", "配对差中位数"]
    subtitle = "仅描述采集窗口，P95 采用最近秩法。"
    if compare:
        subtitle += " 同步号逐对计算 B − A，占比差用百分点。"
    result = [
        head,
        "<p>" + subtitle + "</p>",
        table(cols, rows),
        "<details><summary>逐步明细 · ms</summary>",
    ]
    values = []
    for label, legend in (("baseline", "A"), ("candidate", "B")):
        if label in data:
            values.extend(
                [
                    [legend, r["step"]]
                    + [
                        ms(round(r[k] * 1e9)) if r[k] is not None else "—"
                        for k in (
                            "duration_s",
                            "compute",
                            "uncovered_communication",
                            "free",
                            "bubble_s",
                        )
                    ]
                    for r in data[label]["rows"]
                ]
            )
    result.extend(
        [
            table(["样本", "Step", "Stage", "计算", "未掩盖通信", "Free", "Bubble"], values),
            "</details>",
        ]
    )
    return "\n".join(result)
