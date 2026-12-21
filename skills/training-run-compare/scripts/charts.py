"""Standalone SVG charts with no external assets or raw log text."""
from html import escape
from pathlib import Path

from summary import NOTE, STATES, context, decisions, display, observed, percent, takeaways


def sample(points):
    """Keep temporal range, extrema and their source lines for dense charts."""
    if len(points) <= 1200:
        return points
    stride = (len(points) + 299) // 300
    selected = []
    for i in range(0, len(points), stride):
        span = points[i:i + stride]
        selected.extend(sorted({span[0], span[-1], min(span, key=lambda t: t[1]), max(span, key=lambda t: t[1])}))
    return selected


def chart(pairs, field, title):
    series = {}
    for side in ("a", "b"):
        rows = (pair[side] for pair in pairs)
        series[side] = [(r["step"], r[field], r.get("time_line", r["line"]) if field == "seconds" else r["line"])
                        for r in rows if field in r]
    values = [point[1] for curve in series.values() for point in curve]
    if not values:
        return ""
    lo, hi = min(values), max(values)
    start, end = pairs[0]["a"]["step"], pairs[-1]["a"]["step"]
    def x(step):
        return 310 if start == end else 94 + (step - start) / (end - start) * 438

    def y(value):
        return 88 if hi == lo else 22 + (hi - value) / (hi - lo) * 132

    def tick(px, py, text, anchor):
        return f'<text x="{px:.1f}" y="{py:.1f}" text-anchor="{anchor}">{escape(text)}</text>'

    parts = [f'<figure><figcaption>{title}<small>A {len(series["a"])} · B {len(series["b"])}</small></figcaption>',
             f'<svg role="img" aria-label="{title}" viewBox="0 0 550 202">']
    for value in sorted({lo, hi}):
        h = y(value)
        parts.extend([f'<path class="grid" d="M94 {h}H532"/>', tick(84, h + 5, f"{value:.5g}", "end")])
    if start == end:
        parts.append(tick(x(start), 189, f"更新 {start}", "middle"))
    else:
        parts.extend([tick(x(start), 189, str(start), "start"), tick(312, 189, "更新步", "middle"),
                      tick(x(end), 189, str(end), "end")])
    for side, curve in series.items():
        previous = None
        segments, marks = [], []
        for step, value, line in sample(curve):
            px, py = x(step), y(value)
            # Never bridge gaps, even when the display has been downsampled.
            cmd = "L" if previous is not None and step == previous + 1 else "M"
            segments.append(f"{cmd}{px:.2f} {py:.2f}")
            previous = step
            description = f"{side.upper()} · 更新 {step} · {display(value)} · 第 {line} 行"
            radius = (4.8 if side == "a" else 2.8) if len(curve) <= 80 else (1.9 if side == "a" else 1.2)
            marks.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="{radius}"><title>{description}</title></circle>')
        if segments:
            parts.append(f'<g class="{side}"><path d="{" ".join(segments)}"/>{"".join(marks)}</g>')
    parts.append("</svg></figure>")
    return "".join(parts)


def document(r):
    style = Path(__file__).with_name("compare.css").read_text(encoding="utf-8")
    info = context(r)
    decision_rows = "".join(
        f'<li><strong>{name}</strong><b class="{state}">{STATES[state]}</b><span>{detail}</span></li>'
        for name, state, detail in decisions(r))
    table = "".join("<tr>" + "".join(f"<td>{escape(v)}</td>" for v in row) + "</tr>" for row in observed(r))
    plots = "".join(chart(r["pairs"], key, label) for key, label in [
        ("loss", "Loss"), ("grad_norm", "梯度范数"), ("seconds", "步时 · 秒"),
        ("effective_tokens", "有效 token"), ("effective_samples", "有效样本"), ("tps", "日志 tps"), ("memory_gib", "显存 · GiB")])
    proof = r["comparability"]["state"]
    notes = "".join(f"<p>{escape(line)}</p>" for line in info[2:])
    steps = len(r["window"]["common"])
    density = "超过 1,200 个点的序列按区间保留首尾和极值。统计使用全部记录。" if steps > 1200 else ""
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>两轮训练实验对比</title><style>{style}</style></head>
<body><main><header>TRAINING INFRA SKILLS　/　实验对比<span>基线 A　→　候选 B</span></header>
<h1>两轮训练实验对比</h1><p>{info[0]}</p>
<section class="summary">
<div>观测吞吐变化<strong>{percent(r['observed_throughput_change_pct'])}</strong></div>
<div>步时中位数变化<strong>{percent(r['median_time_change_pct'])}</strong></div>
<div>实验条件<strong class="{proof}">{STATES[proof]}</strong></div></section>
<aside><b>{takeaways(r)}</b>{notes}</aside>
<h2>逐项核对</h2><ul>{decision_rows}</ul><p>{NOTE}</p>
<h2>共同更新的记录</h2><p class="legend"><b>基线 A · 实线</b>　　<b>候选 B · 虚线</b></p>
<p>悬停在数据点上可查看原始行号。缺失的步不连线。{density}</p><section class="charts">{plots}</section>
<h2>窗口统计</h2><p>括号内为有值的记录数与共同步数。横线表示无法计算。</p>
<table><thead><tr><th>指标</th><th>基线 A</th><th>候选 B</th></tr></thead><tbody>{table}</tbody></table>
<footer>离线报告 · 收益仅限上述窗口。请核对实际调用、更新语义和原始日志。</footer>
</main></body></html>"""
