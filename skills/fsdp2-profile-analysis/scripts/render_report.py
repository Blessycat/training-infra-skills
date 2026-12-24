#!/usr/bin/env python3
"""Render a full HTML report (--output/--standalone) or a compact inline fragment.

--output writes an offline interactive file. --standalone prints a script-free
document to stdout. The default is interactive HTML on stdout. Use --fragment
for the compact compatibility view.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import sys
import uuid
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from fsdp_profile import report_sections as sections
from fsdp_profile import long_report, runtime

MISSING = "未记录"
STATUSES = {
    "good": ("良好", "var(--green, currentColor)"),
    "observe": ("中间区间", "var(--orange, currentColor)"),
    "attention": ("需要关注", "var(--red, currentColor)"),
    "no_reference": ("无参考范围", "var(--muted-foreground, currentColor)"),
}
METRICS = (
    ("uncovered_communication", "未掩盖通信", "var(--viz-series-2, var(--orange, currentColor))"),
    ("free", "Device Free", "var(--viz-series-3, var(--red, currentColor))"),
    ("compute", "计算/非通信任务（含重叠）", "var(--viz-series-1, var(--blue, currentColor))"),
)


def escape(value):
    return html.escape(str(value) if value is not None else MISSING, quote=True)


def numeric(value):
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def number(value, digits=None, suffix=""):
    value = numeric(value)
    if value is None:
        return MISSING
    if digits is None:
        # Durations use seconds here. Do not render an 8.5 ms median as 9 ms.
        digits = 3
        if 0 < abs(value) < 1:
            digits = max(3, len(f"{value:.9f}".rstrip("0").split(".")[1]))
    return f"{value:,.{digits}f}{suffix}"


def mapping(value):
    return value if isinstance(value, dict) else {}


def rows(value):
    return value if isinstance(value, list) else []


def table(headers, values, empty=MISSING):
    if not values:
        return f'<div class="text-small">{escape(empty)}</div>'
    head = "".join(f'<th scope="col">{escape(h)}</th>' for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(v)}</td>" for v in row) + "</tr>" for row in values
    )
    return (
        '<div class="table-responsive"><table class="table table-sm"><thead><tr>'
        + head
        + "</tr></thead><tbody>"
        + body
        + "</tbody></table></div>"
    )


def communication_table(items, limit=8):
    values = []
    for entry in items[:limit]:
        names = []
        for member in entry["members"]:
            label = member.get("label") or member["group"]
            names.append(f"{label} / {member['op']}")
        mode = "并发" if len(names) > 1 else "独占" if names else "未匹配"
        values.append([mode, " ＋ ".join(names) or "未确认", number(entry["seconds"])])
    return table(["归属", "通信组 / 算子", "未掩盖通信 / s"], values)


def breakdown_chart(records, series, title):
    """Comparable absolute seconds, with exact values retained in the detail table."""
    maximum = max((sum(values) for _, values in records), default=0)
    if not maximum:
        return ""
    chunks = [
        f'<div class="section-content"><div class="text-small">{escape(title)}</div><div class="legend text-small">'
    ]
    for label, index in series:
        chunks.append(
            f'<span class="legend-item"><span class="swatch" style="background:var(--viz-series-{index})"></span>{escape(label)}</span>'
        )
    chunks.append("</div>")
    for name, values in records:
        caption = "，".join(
            f"{label} {number(value)} s" for (label, _), value in zip(series, values)
        )
        chunks.append(
            f'<div class="breakdown text-small tabular-nums"><span>{escape(name)}</span>'
            f'<div class="allocation" role="img" aria-label="{escape(caption)}">'
        )
        for (label, index), value in zip(series, values):
            chunks.append(
                f'<div class="allocation-segment" style="width:{100 * value / maximum:.8f}%;background:var(--viz-series-{index})" data-tooltip="{escape(label)} {number(value)} s"></div>'
            )
        chunks.append(f'</div><span class="text-end">{number(sum(values))}</span></div>')
    return "".join(chunks) + "</div>"


def micro_report(data):
    cycles = rows(data.get("micro_steps"))
    parts = ['<div class="section-content"><h3>微步拆解</h3>']
    comm = "uncovered_communication"
    if cycles:
        peak = max(cycles, key=lambda x: x[comm])
        stats = data["micro_summary"]
        text = (
            f"{len(cycles)} 个微步 · 前反向未掩盖通信合计 {number(sum(r[comm] for r in cycles))} s"
        )
        if len(cycles) > 1:
            text += (
                f" · 中位数 {number(stats['median_s'][comm])} s"
                f" · 第 {escape(peak['index'])} 个最高 {number(peak[comm])} s"
            )
            if stats.get("max_to_median") is not None:
                text += f"（{number(stats['max_to_median'], 2)} 倍）"
        parts.append(f"<div>{text}</div>")
        visible = cycles if len(cycles) <= 64 else sorted(cycles, key=lambda x: -x[comm])[:64]
        if len(cycles) > 1:
            parts.append(
                breakdown_chart(
                    [
                        (f"#{r['index']}", [r["forward"][comm], r["backward"][comm]])
                        for r in visible
                    ],
                    [("前向", 1), ("反向", 2)],
                    "各微步未掩盖通信 / s" if len(cycles) <= 64 else "未掩盖通信前 64 个微步 / s",
                )
            )
        caption = "各微步前反向耗时" if len(cycles) <= 64 else "未掩盖通信最高的 64 个微步"
        parts.append(f"<details><summary>{caption} · 秒</summary>")
        values = []
        for r in visible:
            for key, phase, a, b in (
                ("forward", "前向", "start_s", "backward_start_s"),
                ("backward", "反向", "backward_start_s", "end_s"),
            ):
                values.append(
                    [
                        r.get("step", "—"),
                        r["index"],
                        phase,
                        f"{number(r[a])}–{number(r[b])}",
                        number(r[b] - r[a]),
                        number(r[key]["compute"]),
                        number(r[key][comm]),
                        number(r[key]["free"]),
                    ]
                )
        parts.append(
            table(["Step", "微步", "阶段", "区间", "时长", "计算", "未掩盖通信", "Free"], values)
        )
        parts.append("</details>")
        parts.append(
            f"<details><summary>第 {escape(peak['index'])} 个微步 · 通信耗时前 8 项</summary>"
        )
        parts.append(communication_table(peak["buckets"]))
        parts.append("</details>")
    else:
        parts.append("<div>未确认完整的前反向标记对</div>")
    attr = data["attribution"]
    parts.append('</div><div class="section-content"><h3>所选区间的未掩盖通信</h3>')
    text = (
        f"总计 {number(attr['total_s'])} s · 其中多组或多算子并发 {number(attr['concurrent_s'])} s"
        f" · 未匹配 {number(attr['unassigned_s'])} s"
    )
    if attr.get("outside_micro_s") is not None:
        text += f" · 微步区间外 {number(attr['outside_micro_s'])} s"
    parts.append(f"<div>{text}</div>")
    parts.append("<details><summary>通信组与算子 · 耗时前 8 项</summary>")
    parts.append(communication_table(attr["buckets"]))
    parts.append("</details></div>")
    return "\n".join(parts)


def rank_report(data):
    ranks = data["rows"]
    statuses = {
        "slow_candidate": "偏慢候选",
        "fast_candidate": "偏快候选",
        "within_range": "范围内",
    }
    values = [
        [
            r["rank"],
            number(r["duration_s"]),
            number(r["delta_pct"], 3, "%"),
            number(r["compute"]),
            number(r["uncovered_communication"]),
            number(r["free"]),
            number(r.get("bubble_s")),
            statuses.get(r["status"], MISSING),
        ]
        for r in ranks
    ]
    slow = [str(r["rank"]) for r in ranks if r["status"] == "slow_candidate"]
    flag = "偏慢候选 Rank " + escape("、".join(slow)) if slow else "未发现偏慢候选"
    view = ranks if len(ranks) <= 32 else ranks[:8] + ranks[-8:]
    chart = breakdown_chart(
        [(f"R{r['rank']}", [r["compute"], r["uncovered_communication"], r["free"]]) for r in view],
        [("计算", 1), ("未掩盖通信", 2), ("Free", 3)],
        "三轨合计 / s" if len(ranks) <= 32 else "耗时最短、最长各 8 个 Rank · 三轨合计 / s",
    )

    def leader(field, label, action, choose=max):
        peak = choose(r[field] for r in ranks)
        ids = [str(r["rank"]) for r in ranks if r[field] == peak]
        if len(ids) == len(ranks):
            return label + "各 Rank 相同"
        tie = "并列" if len(ids) > 1 else ""
        caption = "、".join(ids[:8]) + (f" 等 {len(ids)} 卡" if len(ids) > 8 else "")
        return label + tie + action + " Rank " + escape(caption)

    stage = leader("duration_s", "Stage ", "最短", min)
    if data["spread_s"] > 0:
        stage += " · " + leader("duration_s", "Stage ", "最长")
    comm = leader("uncovered_communication", "未掩盖通信", "最高")
    free = leader("free", "Free ", "最高")
    detail = table(
        [
            "Rank",
            "Stage / s",
            "相对中位数",
            "计算 / s",
            "未掩盖通信 / s",
            "Free / s",
            "Bubble / s",
            "Stage 判定",
        ],
        values,
    )
    return (
        f'<div class="section-content"><h3>Step {escape(data["step"])} · {len(ranks)} 个采样 Rank</h3><div class="text-small">Stage 单独比较。存在 Bubble 时，三轨合计包含 Bubble。偏慢候选不代表故障卡。</div>'
        f"<div>Stage 极差 {number(data['spread_s'] * 1000, 2)} ms · {flag}</div>"
        f'<div class="text-small">中位数 {number(data["median_s"]["duration_s"] * 1000, 3)} ms · 候选阈值 ±{number(data["threshold_s"] * 1000, 3)} ms</div>'
        f'<div class="text-small">{stage} · {comm} · {free}</div>'
        f"{chart}"
        f"<details><summary>逐卡对比</summary>{detail}</details></div>"
    )


def render(data):
    """Return the report fragment; strings from the report are never markup."""
    if not isinstance(data, dict):
        raise ValueError("The report must be a JSON object.")
    if data.get("schema_version", 1) != 1:
        raise ValueError("Unsupported report schema_version.")
    root = "fsdp2-" + uuid.uuid4().hex[:12]
    window = mapping(data.get("window"))
    metrics = mapping(data.get("metrics"))
    parts = [f'<section id="{root}" aria-label="FSDP2 性能采集结果分析">']
    css = Path(__file__).with_name("report.css").read_text(encoding="utf-8")
    parts.append("<style>" + css.replace("#ROOT", "#" + root) + "</style>")
    if data.get("example") is True:
        parts.append(
            '<div class="card"><strong>合成示例</strong><p>下列数据用于验证诊断流程。</p></div>'
        )
    if data.get("source_kind") == "step_summary":
        return "\n".join(parts + [sections.summary(data, table), "</section>"])
    if data.get("source_kind") == "chrome_trace":
        parts.append("<h2>FSDP2 · Chrome Trace</h2>")
        step = " · Step " + escape(data["step"]) if data.get("step") is not None else ""
        parts.append(
            f"<div>Host PID {escape(data.get('pid'))}{step} · 选区 {number(window.get('duration_s'), 6)} s</div>"
        )
        if not metrics:
            parts.append("<div>仅有框架标记，设备占比与逐层通信暴露未确认。</div>")
            return "\n".join(parts + [sections.backend(data, table), "</section>"])
    if "rank_comparison" in data or data.get("source_kind") == "segmented_archive":
        if "rank_comparison" in data:
            parts.append(rank_report(data["rank_comparison"]))
        else:
            parts.append("<h2>历史分段回放 · 仅前反向</h2>")
            parts.append(micro_report(data))
        return "\n".join(parts + ["</section>"])
    rank = data.get("rank")
    rank_label = MISSING if rank is None else str(rank)
    parts.append('<div class="section-content"><h2>设备时间分解</h2>')
    if data.get("source_kind") == "chrome_trace":
        parts.append(
            f"<div>Overlap PID {escape(data['overlap_pid'])} · 官方三轨覆盖 {number(metrics['denominator_seconds'], 6)} s</div>"
        )
    else:
        step = " · Step " + escape(window["step"]) if window.get("step") is not None else ""
        parts.append(
            f"<div>Rank {escape(rank_label)}{step} · {number(window.get('start_s'), 6)}–{number(window.get('end_s'), 6)} s</div>"
        )
    if "validation" in data:
        val = data["validation"]
        status = {
            "matched": "五项汇总已核对",
            "partial": "仅部分汇总可核对",
            "unavailable": "未提供可核对的完整汇总",
        }.get(val["status"], "未确认")
        parts.append(
            f'<div class="text-small">三轨覆盖 {number(metrics.get("denominator_seconds"), 6)} s · {escape(status)} · 颜色按筛查阈值标记</div>'
        )
    parts.append("</div>")
    parts.append('<div class="viz-grid">')
    valid_partition = True
    allocations = []
    for key, label, color in METRICS:
        metric = mapping(metrics.get(key))
        status_label, status_color = STATUSES.get(
            metric.get("status"), (MISSING, "var(--muted-foreground, currentColor)")
        )
        percent = numeric(metric.get("percent"))
        if percent is None or not 0 <= percent <= 100:
            valid_partition = False
        allocations.append((label, percent, color))
        parts.append('<div class="card viz-stat">')
        parts.append(
            f'<div>{escape(label)}</div><div class="viz-stat-value tabular-nums">{number(metric.get("percent"), 2, "%")}</div>'
        )
        parts.append(
            f'<div class="text-small">{number(metric.get("seconds"))} s · <span class="status-dot" style="background:{status_color}" aria-hidden="true"></span>{escape(status_label)}</div></div>'
        )
    parts.append("</div>")
    if valid_partition and abs(sum(p for _, p, _ in allocations) - 100) <= 0.1:
        summary = "，".join(f"{label} {value:.2f}%" for label, value, _ in allocations)
        parts.append(
            f'<div class="section-content"><div class="allocation" role="img" aria-label="{escape(summary)}">'
        )
        for label, value, color in allocations:
            parts.append(
                f'<div class="allocation-segment" style="width:{value:.8f}%;background:{color}" data-tooltip="{escape(label)} {value:.2f}%"></div>'
            )
        parts.append('</div><div class="legend">')
        for label, value, color in allocations:
            parts.append(
                f'<span class="legend-item"><span class="swatch" style="background:{color}" aria-hidden="true"></span>{escape(label)} {value:.2f}%</span>'
            )
        parts.append("</div></div>")
    else:
        parts.append(
            '<div class="text-small">占比数据未完整记录或未合计为 100%，未绘制分配条。</div>'
        )
    parts.append(
        f'<div class="text-small">计算与通信重叠 {number(metrics.get("overlap_seconds"))} s（已计入计算部分）</div>'
    )
    parts.append(sections.stages(data, table))
    parts.append(sections.backend(data, table))
    parts.append(sections.checks(data, table))
    if data.get("source_kind") == "chrome_trace":
        return "\n".join(parts + ["</section>"])
    if "attribution" in data:
        parts.append(micro_report(data))
        parts.append("<details><summary>训练阶段、通信事件、Host 与设备明细</summary>")
    phases = rows(data.get("phases"))
    parts.append('<div class="section-content"><h3>训练阶段</h3>')
    phase_rows = []
    for row in phases[:40]:
        row = mapping(row)
        pm = mapping(row.get("metrics"))
        phase_rows.append(
            [
                row.get("name", MISSING),
                f"{number(row.get('start_s'))}–{number(row.get('end_s'))}",
                number(row.get("duration_s")),
                number(mapping(pm.get("compute")).get("seconds")),
                number(mapping(pm.get("uncovered_communication")).get("seconds")),
                number(mapping(pm.get("free")).get("seconds")),
            ]
        )
    parts.append(
        table(
            ["阶段", "区间 / s", "总时长 / s", "计算 / s", "未掩盖通信 / s", "Free / s"], phase_rows
        )
    )
    parts.append("</div>")
    groups = rows(data.get("communication_groups"))
    parts.append('<div class="section-content"><h3>通信事件</h3>')
    group_rows = []
    for group in groups[:16]:
        group = mapping(group)
        operations = rows(group.get("operations"))
        for op in operations[:12] or [{}]:
            op = mapping(op)
            group_rows.append(
                [
                    group.get("label") or "未确认",
                    group.get("group", MISSING),
                    op.get("name", MISSING),
                    op.get("count", MISSING),
                    number(op.get("sum_s")),
                    number(op.get("union_s")),
                ]
            )
    parts.append(
        table(
            ["类型", "通信组", "HCCL 事件", "次数", "累计 / s", "并集 / s"],
            group_rows,
            "未记录通信组事件 / 未确认",
        )
    )
    parts.append("</div>")
    parts.append('<div class="section-content"><h3>Host 下发与同步</h3>')
    host = rows(data.get("host_events"))
    host_rows = []
    for row in host[:20]:
        row = mapping(row)
        host_rows.append(
            [
                row.get("name", MISSING),
                row.get("count", MISSING),
                number(row.get("sum_s")),
                number(row.get("union_s")),
            ]
        )
    parts.append(table(["事件", "次数", "累计 / s", "并集 / s"], host_rows))
    parts.append("</div>")
    tasks = [
        mapping(row)
        for row in rows(data.get("top_device_tasks"))
        if mapping(row).get("category") == "compute"
    ]
    tasks.sort(key=lambda row: numeric(row.get("union_s")) or 0, reverse=True)
    if tasks:
        parts.append('<div class="section-content"><h3>非通信设备任务 · 耗时前 8 项</h3>')
        parts.append(
            table(
                ["任务", "次数", "累计 / s", "并集 / s"],
                [
                    [
                        row.get("name", MISSING),
                        row.get("count", MISSING),
                        number(row.get("sum_s")),
                        number(row.get("union_s")),
                    ]
                    for row in tasks[:8]
                ],
            )
        )
        parts.append("</div>")
    parts.append('<div class="section-content"><h3>Device Free 区间</h3>')
    free_rows = []
    free = sorted(
        rows(data.get("free_intervals")),
        key=lambda x: numeric(mapping(x).get("duration_s")) or 0,
        reverse=True,
    )
    for row in free[:8]:
        row = mapping(row)
        free_rows.append(
            [number(row.get("start_s")), number(row.get("end_s")), number(row.get("duration_s"))]
        )
    parts.append(table(["开始 / s", "结束 / s", "时长 / s"], free_rows))
    if len(free) > 8:
        parts.append('<div class="text-small">显示最长 8 段。</div>')
    parts.append("</div>")
    if "attribution" in data:
        parts.append("</details>")
    parts.append("</section>")
    return "\n".join(parts)


def document(data, context=None, *, interactive=False):
    return long_report.build(data, context or {}, render(data), interactive)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Analyzer JSON report path")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--standalone", action="store_true", help="Print full static HTML without scripts")
    mode.add_argument("--fragment", action="store_true", help="Print only the compact legacy fragment")
    parser.add_argument("--context", type=Path, help="Verified facts bound to this rank and window")
    mode.add_argument("--output", type=Path, help="Create a new self-contained interactive .html file")
    args = parser.parse_args()
    if args.fragment and args.context:
        parser.error("--context requires a full HTML report")
    try:
        data = json.loads(args.report.read_text(encoding="utf-8"))
        if args.output:
            if args.output.suffix.lower() != ".html":
                raise ValueError("--output needs a new .html file")
            ctx = runtime.load_context(args.context, data)
            result = document(data, ctx, interactive=True)
            with args.output.open("x", encoding="utf-8") as f:
                f.write(result)
            print(args.output.resolve())
        elif args.fragment:
            print(render(data))
        else:
            print(document(data, runtime.load_context(args.context, data),
                           interactive=not args.standalone))
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        OverflowError,
    ) as exc:
        print(f"render_report: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
