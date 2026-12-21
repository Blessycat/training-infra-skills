"""Additional report sections. User data reaches HTML only through escaped cells."""

from html import escape


def ms(ns):
    return "—" if ns is None else f"{ns / 1e6:,.6f}".rstrip("0").rstrip(".")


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
            out.append(
                f"<div>已关联 {int(info['linked_events'])} / {len(info['events'])} 个 AG 或 RS 实例。"
                "每一段未掩盖通信只计入一个类别。</div>"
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
        out.append(
            table(
                [
                    "模块",
                    "操作",
                    "阶段",
                    "通信组",
                    "实例",
                    "有显式预取标记",
                    "跨边界",
                    "独占暴露 / ms",
                ],
                [
                    [
                        r["module"],
                        r["kind"],
                        r["phase"] or "未确认",
                        r["group"],
                        r["count"],
                        (r["prefetch_count"] or "未见") if r["kind"] == "AG" else "—",
                        r["clipped_count"],
                        ms(r["exclusive_ns"]),
                    ]
                    for r in info["layers"][:32]
                ],
                "未确认设备通信与模块的对应关系。",
            )
        )
        if len(info["layers"]) > 32:
            out.append('<div class="text-small">仅列独占暴露最高的 32 行，完整明细见 JSON。</div>')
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
        '<div class="section-content"><h3>诊断与复核</h3>'
        + table(["观测", "下一项核验"], [[r["observation"], r["verify"]] for r in items])
        + "</div>"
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
