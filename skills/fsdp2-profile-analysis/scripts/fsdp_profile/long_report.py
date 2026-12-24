"""Full offline report. All capture strings are text; optional JS contains no capture code."""
from collections import defaultdict
from html import escape
from pathlib import Path
import math

from .tuning import AREAS, DIRECTIONS, assess, duration
from .timeline import KEYS

ASSETS = Path(__file__).resolve().parents[2] / "assets"
GUIDE = ("https://www.hiascend.com/document/detail/zh/MindSpeed/2610/LLM/"
         "MindSpeed_LLM/docs/zh/pytorch/tuning/fsdp2_backend_performance_optimization.md")
COLORS = dict(comm="peach", compute="mint", host="lilac", memory="lemon")
MISSING = "未采集"
METRICS = dict(comm="uncovered_communication", compute="compute", host="free")
TRACKS = (("compute", "计算", "comp"), ("uncovered_communication", "未掩盖通信", "comm"),
          ("free", "设备空闲", "host"))


def text(v):
    return escape(str(v) if v is not None and v != "" else MISSING)


def num(x, digits=3):
    if x is None or not math.isfinite(float(x)):
        return MISSING
    if x and abs(x) < 10 ** -digits:
        return f"{x:.4g}"
    return f"{x:,.{digits}f}"


def table(columns, rows, css=""):
    body = "".join("<tr>" + "".join(f"<td>{text(c)}</td>" for c in row) + "</tr>" for row in rows)
    if not body:
        return ""
    thead = "".join(f"<th>{text(c)}</th>" for c in columns)
    return (f'<div class="scroll"><table class="{css}"><thead><tr>{thead}</tr></thead>'
            f'<tbody>{body}</tbody></table></div>')


def h(n, label):
    return f'<h3><span class="ord">{n}</span>{text(label)}</h3>'


def note(v):
    return f'<p class="note">{text(v)}</p>'


def box(label, v):
    return f'<div class="box"><b>{text(label)}</b><p>{text(v)}</p></div>'


def strip(label, title, v):
    return (f'<div class="strip"><div class="over">{text(label)}</div>'
            f'<h2>{text(title)}</h2><p>{text(v)}</p></div>')


def stats(xs):
    return '<div class="metrics">' + "".join(
        f"<div><small>{text(k)}</small><strong>{text(x)}</strong><small>{text(n)}</small></div>"
        for k, x, n in xs) + "</div>"


def legend(m=None):
    return '<div class="legend">' + "".join(
        f'<span><i style="background:var(--{color})"></i>{label}'
        + (" " + duration(m[k]["s"]) if m else "") + "</span>"
        for k, label, color in TRACKS) + "</div>"


def donut(m, primary):
    if not m:
        return ""
    central = METRICS.get(primary) or max(KEYS, key=lambda k: m[k]["s"])
    title = dict((k, label) for k, label, _ in TRACKS)[central]
    val = m[central]["pct"]
    svg = (f'<svg class="ring" viewBox="0 0 208 208" role="img" aria-label="{title} {val:.2f}%">'
           '<circle cx="104" cy="104" r="79" fill="none" stroke="#f3f5f6" stroke-width="26"/>')
    start = 0
    for key, _, color in TRACKS:
        pct = m[key]["pct"]
        if pct:
            arc = pct - min(.6, pct * .02)
            svg += (f'<circle cx="104" cy="104" r="79" pathLength="100" fill="none" '
                    f'stroke="var(--{color})" stroke-width="26" stroke-dasharray="{arc} {100-arc}" '
                    f'stroke-dashoffset="{-start}" transform="rotate(-90 104 104)"/>')
        start += pct
    return (svg + f'<text x="104" y="105" text-anchor="middle" fill="#293b47" font-size="26" '
            f'font-weight="700">{val:.2f}%</text><text x="104" y="127" text-anchor="middle" '
            f'fill="#526572" font-size="12">{title}</text></svg>')


def overview(r, ctx, diag):
    m, primary, areas = diag["metrics"], diag["primary"], diag["areas"]
    window = r.get("window", {})
    tags = [ctx.get("backend", "").upper()]
    for k, lab in (("world_size", "卡数"), ("sp", "SP"), ("ep", "EP"), ("cp", "CP")):
        if k in ctx:
            tags.append(f"{lab} {ctx[k]}")
    identity = [diag["scope"]]
    if r.get("rank") is not None:
        identity.append("Rank " + str(r["rank"]))
    step = window.get("step", r.get("step", r.get("rank_comparison", {}).get("step")))
    if step is not None:
        identity.append(f"Profiler Step {step}")
    if r.get("micro_steps"):
        identity.append(f'{len(r["micro_steps"])} 个完整微步')
    if "duration_s" in window:
        identity.append("窗口 " + duration(window["duration_s"]))
    name = ctx.get("model") or "FSDP2 训练性能诊断"
    if r.get("example"):
        name = "合成示例 · " + name
    s = (f'<div class="series"><span class="pin"></span>{text(name)} '
         f'{text(ctx["stage"]) if ctx.get("stage") else ""}'
         f'<span class="minor">{text("　/　".join(filter(None, tags)) or "性能诊断与优化选型")}</span></div>')
    chosen = areas.get(primary, {})
    title = chosen.get("action")
    first = f'<br><em>条件试验 · {text(title)}</em>' if title else ""
    s += (f'<div class="hero{"" if m else " single"}"><div><h1>{text(diag["headline"])}{first}</h1>'
          f'<p>{text(diag["summary"])}</p><div class="scope">{text("　·　".join(identity))}</div></div>'
          f'{donut(m, primary)}</div><div class="cards">')
    for i, (key, label) in enumerate(AREAS.items(), 1):
        area = areas[key]
        value = m.get(METRICS.get(key), {}).get("pct")
        shown = f'{value:.2f}%' if value is not None else MISSING
        if key == "memory":
            if "memory_peak_gib" in ctx:
                shown = num(ctx["memory_peak_gib"], 2) + " GiB"
            elif ctx.get("oom"):
                shown = "OOM"
            elif r.get("memory", {}).get("peaks"):
                shown = "组件采样"
        label = "Host 下发" if key == "host" else label
        s += (f'<a href="#{key}" class="card {COLORS[key]}"><span class="cardlabel">'
              f'<b>{i:02d}　{label}</b><span>↘</span></span><strong>{text(shown)}</strong>'
              f'<span class="state">{text(area["state"])}</span><small>'
              f'{text(area["tip"])}'
              '</small></a>')
    s += '</div>'
    if m:
        s += '<h3>训练时间分布</h3>' + legend(m)
        totals = defaultdict(lambda: [0] * 4)
        labels = {"forward": "前向", "backward": "反向（含重计算窗口）",
                  "optimizer": "优化器核心调用", "between_optimizers": "更新间未归段", "outside": "其他区间"}
        for seg in r.get("segments", []):
            dst = totals[labels.get(seg["kind"], seg["kind"])]
            for i, x in enumerate([seg["end_ns"]-seg["start_ns"], seg["compute_ns"],
                                   seg["exposed_ns"], seg["free_ns"]]):
                dst[i] += x / 1e9
        totals["三轨合计"] = [sum(x["s"] for x in m.values())] + [m[k]["s"] for k in KEYS]
        s += table(["范围", "时长 / s", "计算 / s", "通信暴露 / s", "Free / s"],
                   [[k, *(num(v) for v in row)] for k, row in totals.items()])
        if "duration_s" in window:
            edges = window["duration_s"] - totals["三轨合计"][0]
            if edges > 1e-8:
                s += note(f"采集窗口中有 {duration(edges)} 未归入三轨，不计入占比分母。")
        s += note("占比按计算、未掩盖通信、Free 的并集计算。阶段按 Host 标记切窗，设备任务可能跨界。"
                  + ("未归段时间包含在窗口内。" if totals and len(totals) > 1 else "缺少可互斥切分的阶段标记。"))
    else:
        s += note("未获得完整设备区间。Host 持续时间不能代替设备计算、通信或 Free。")
    if not m and r.get("source_kind") == "chrome_trace":
        s += box("当前可用信息", "仅有框架标记。模块和预取作用域见实测明细，设备证据需要同窗的 Overlap Analysis。")
    if "rank_comparison" in r or r.get("source_kind") == "step_summary":
        s += comparison(r)
    if primary:
        s += box("下一步", areas[primary]["check"])
    return s


def comparison(r):
    keys = ["duration_s", *KEYS]
    body = []
    if "rank_comparison" in r:
        items = r["rank_comparison"]["rows"]
        title = "同一步跨卡对照"
        for row in sorted(items, key=lambda x: -x["duration_s"])[:12]:
            body.append([f'Rank {row["rank"]}', *[num(row[k], 6) for k in keys]])
        hint = "按 Stage 时长列前 12 张卡，需校时并对齐同次通信才能判断迟到卡。"
    else:
        from statistics import median
        title = "多步对照"
        for k, label in (("baseline","基线"), ("candidate","候选")):
            if k in r:
                body.append([f'{label}中位数', *[num(median(x[key] for x in r[k]["rows"]), 6) for key in keys]])
        if "paired_median_delta" in r:
            body.append(["配对差中位数", *[num(r["paired_median_delta"][k], 6) for k in keys]])
        hint = "逐步配对后取差值的中位数。首页四类筛查使用基线步合计。" if "candidate" in r else "首页按全部入选步的三轨合计计算占比。"
    return f"<h3>{title}</h3>" + table(["范围", "Stage / s", "计算 / s", "通信暴露 / s", "Free / s"], body) + note(hint)


def features(area, i):
    s = h(i, "优化特性选型与理由")
    body = ""
    for k, state, why in area["features"]:
        cls = {"条件试验": "pick", "保留": "pick", "按需验证": "go", "核验": "go"}.get(state, "quiet")
        body += (f'<tr><td>{text(k)}</td><td><span class="badge {cls}">{text(state)}</span>'
                 f'</td><td>{text(why)}</td></tr>')
    s += ('<div class="scroll"><table class="choices"><thead><tr><th>特性</th><th>本轮决策</th>'
          '<th>依据与适用条件</th></tr></thead><tbody>' + body + '</tbody></table></div>')
    if area["setting"]:
        s += '<div class="code"><code>' + text(area["setting"]) + '</code></div>'
    return s + box("验收条件", area["validate"])


def communication(r, diag):
    m, rows = r.get("metrics", {}), diag["communications"]
    area = diag["areas"]["comm"]
    val = diag["metrics"].get("uncovered_communication", {}).get("s")
    bw = r.get("communication", {}).get("bandwidth", {})
    s = strip("01　通信瓶颈　/　业务定位", area["state"], area["summary"])
    s += h(1, "通信泳道与链路") + stats([
        ("通信并集", duration(m.get("communication_union_seconds")), "同一时刻去重"),
        ("与计算重叠", duration(m.get("overlap_seconds")), "已计入计算轨"),
        ("未掩盖通信", duration(val), "参考 ≤ 10% · 关注 > 20%")])
    if bw.get("tasks") and not bw.get("valid"):
        s += note(f'共 {bw["tasks"]:,} 条传输任务，没有大小与带宽同时有效的样本。无法据此判断链路拥塞。')
    elif bw.get("tasks"):
        s += note(f'共 {bw["tasks"]:,} 条传输任务，具备有效大小与带宽的记录 {bw["valid"]:,} 条。'
                  "按传输类型展示导出原值。需核对单位、消息大小和拓扑基线后才能判断带宽。")
        s += table(["传输类型", "记录", "有效", "带宽中位原值", "P95 原值"],
                   [[x["transport"], x["tasks"], x["valid"], num(x["median_raw"]), num(x["p95_raw"])]
                    for x in bw.get("by_transport", []) if x["valid"]])
    else:
        s += note("缺少有效传输任务记录，无法判定物理带宽或拥塞。")
    s += h(2, "通信业务、长尾与并发")
    focus = diag["business"]
    if focus:
        def phase(row, k):
            return num(row["phase_only_s"].get(k, 0)) if row["phase_only_s"] else MISSING
        if val:
            slices = [(f'{x["business"]} · {x["op"]}', x["only_s"], c)
                      for x, c in zip(focus, ("peachD", "comm"))]
            slices += [("其他独占", sum(x["only_s"] for x in focus[2:]), "grey"),
                       ("并发或未归属", max(0, val - sum(x["only_s"] for x in focus)), "slate")]
            s += '<div class="breakdown" role="img" aria-label="未掩盖通信的独占与并发占比">' + "".join(
                f'<i style="width:{v * 100 / val:.5f}%;background:var(--{c})"></i>'
                for _, v, c in slices if v) + '</div>'
            s += '<div class="legend">' + "".join(
                f'<span><i style="background:var(--{c})"></i>{text(lab)} {text(duration(v))}</span>'
                for lab, v, c in slices if v) + "</div>"
        s += table(["业务", "组 · 操作", "次数", "独占 / s", "前向 / s", "反向 / s", "更新 / s"],
                   [[x["business"], f'{x["group"]} · {x["op"]}', x["count"], num(x["only_s"]),
                     phase(x,"forward"), phase(x,"backward"), phase(x,"optimizer")]
                    for x in focus[:5]], "wide")
        s += note("按同组、同操作、同规格及业务归并独占时间。跨阶段的尾段按实际区间切分，未归段部分只计入总量。")
        s += "<details open><summary>报文规格与框架上下文</summary>"
    if rows and "only_s" in rows[0]:
        s += table(["业务 / 上下文", "组 · 操作", "元素 × 类型", "次数", "中位 / ms", "P95 / ms", "涉及 / s", "独占 / s"],
                   [[" · ".join(dict.fromkeys(filter(None, (x["business"], x.get("context"))))), f'{x["group"]} · {x["op"]}',
                     f'{x.get("elements") if x.get("elements") is not None else "?"} × {x.get("dtype") or "?"}',
                     x["count"], num(x["median_ms"]), num(x["p95_ms"]),
                     num(x["uncovered_s"]), num(x["only_s"])] for x in rows[:10]], "wide")
        s += note("按独占时间列前 10 组。分位数仅含完整实例。涉及时间可能共享，独占剔除计算和其他通信，不能直接估算收益。")
        s += table(["长调用样例", "持续 / ms", "其中独占 / s", "同组 ≥100 ms 次数"],
                   [[t.get("name"), num(t.get("duration_ms")), num(t.get("only_s")), x.get("over_100ms_count")]
                    for x in rows[:3] for t in [x.get("example") or {}] if t and not t.get("clipped")])
    elif rows:
        s += table(["用途", "通信组", "操作", "仅此组合 / s"],
                   [[x["business"], x["group"], x["op"], num(x["combination_s"])] for x in rows[:8]])
        s += note("只有通信组合汇总，无法判断逐实例独占、报文规格或调用分位数。")
    else:
        s += note("缺少可独立归因的通信实例。核对通信导出表和多实例并发区间。")
    if focus:
        s += "</details>"
    attr = r.get("attribution", {})
    if attr.get("concurrent_s") is not None:
        s += note(f'多通信组合并发 {duration(attr["concurrent_s"])}，未匹配 {duration(attr.get("unassigned_s"))}。')
    return s + box("追踪业务依赖", area["check"])


def prefetch(r, ctx, diag):
    a, pf = diag["areas"]["comm"], diag["prefetch"]
    s = strip("01　通信瓶颈　/　特性选型", a["action"] or "核对参数准备与选择条件",
              "前向与反向分别统计。参数预取只改变参数准备时序，其他同步点需独立验证。")
    linked = r.get("fsdp2", {}).get("layers", [])
    s += h(3, "参数预取与首个消费者")
    if linked:
        s += note("已关联模块 " + "，".join(
            f'{k} 独占 {duration(sum(x["exclusive_ns"] for x in linked if x["kind"] == k) / 1e9)}'
            for k in ("AG", "RS")) + "。")
    if any(x["linked"] for x in pf.values()):
        s += table(["方向", "当前深度", "预取 / 完整 AG", "拷出配对", "计算重叠 / s", "通信并发 / s", "独占 / s", "紧邻拷出"],
                   [[DIRECTIONS[k], ctx.get(k+"_depth", "未知"), f'{x["count"]} / {x["linked"]}', x["pairs"],
                     num(x["compute_overlap_s"]), num(x["shared_exposed_s"]), num(x["exclusive_s"]),
                     x["close"] if x["pairs"] else "未配对"] for k, x in pf.items()])
        s += table(["方向", "模块", "微步", "独占 / ms", "尾段 / ms", "结束至拷出 / μs"],
                   [[DIRECTIONS[k], x["module"], x["host_micro"], num(x["exclusive_ns"]/1e6),
                     num(x["exclusive_tail_ns"]/1e6 if x["exclusive_tail_ns"] is not None else None),
                     num(x["copy_gap_ns"]/1e3 if x["copy_gap_ns"] is not None else None, 2)]
                    for k, p in pf.items() for x in p["examples"]], "wide")
        s += note("表中时间统计完整预取调用。独占尾段后 10 μs 内开始拷出只作为筛选例子的线索。还需确认独立参数需求和峰值显存余量。")
    else:
        s += note("未找到可按方向核验的完整参数聚合。不能由普通 AllGather 推断 FSDP 预取表现。")
    return s + features(a, 4)



def computation(diag, ctx):
    a = diag["areas"]["compute"]
    ops = diag["operators"]
    s = strip("02　算子计算瓶颈", a["action"] or a["state"], a["summary"])
    s += h(1, "设备热点与输入分布")
    selected = [x for x in ops[8:] if x["name"] == ctx.get("op_verified")] + ops[:8]
    s += table(["设备任务", "次数", "累计 / s", "并集 / s", "平均 / ms", "P95 / ms"],
               [[x["name"], x.get("count"), num(x.get("sum_s")), num(x["union_s"]),
                 num(x.get("mean_ms")), num(x.get("p95_ms"))] for x in selected], "wide")
    sigs = [[x["name"], t.get("shape"), t.get("dtype"), t.get("count"),
             num(t.get("sum_s")), num(t.get("mean_ms"))]
            for x in selected for t in x.get("signatures", [])[:3]
            if any(t.get(k) not in (None, "", "N/A") for k in ("shape", "dtype"))]
    framework = [[x["name"], t.get("api"), t.get("shape"), t.get("dtype"), t.get("count"),
                  num(t.get("sum_s")), num(t.get("mean_ms"))]
                 for x in selected for t in x.get("framework_signatures", [])[:3]]
    if framework:
        scope = [[x["name"], x["count"], sum(t["count"] for t in x["framework_signatures"]),
                  len(x["framework_signatures"]), num(sum(t["sum_s"] for t in x["framework_signatures"]))]
                 for x in selected if x.get("framework_signatures")]
        s += "<h4>框架输入关联范围</h4>" + table(
            ["设备任务", "总次数", "已关联", "输入组合数", "已关联累计 / s"], scope, "wide")
        s += table(["设备任务", "框架调用", "首输入形状", "类型", "次数", "累计 / s", "平均 / ms"],
                   framework, "wide")
        s += note("从设备任务沿下发、出队和入队回溯框架调用。每项仅列唯一关联且累计时间最长的三种首输入。其余调用不沿用这些形状。")
    if sigs:
        s += "<details open><summary>热点算子的常见输入组合</summary>" + table(
            ["任务", "输入形状", "类型", "次数", "累计 / s", "平均 / ms"], sigs, "wide") + "</details>"
        s += note("每个任务仅列最常见的三种实测组合，形状数据不代表其余调用。")
    elif not framework:
        s += note("未获得可关联的形状或类型。需要补采输入和算子详情，不能推断特定形状劣化。")
    s += h(2, "执行效率与代码路径")
    s += "<p>" + text(a["check"]) + "</p>" + note("计算轨含非通信设备任务和重叠部分。无固定占比阈值。不同算子的并集也可能彼此重叠。")
    return s + features(a, 3)


def host(r, diag):
    a = diag["areas"]["host"]
    w = r.get("workload", {})
    s = strip("03　Host 下发瓶颈", a["action"] or a["state"], a["summary"])
    s += h(1, "从设备空闲追到首个任务")
    bins = w.get("free_bins", [])
    if bins:
        s += table(["空闲区间", "段数", "总时长 / s"],
                   [[x["label"], x["count"], num(x["seconds"])] for x in bins])
    s += table(["空闲后设备任务", "段数", "对应 Free / s", "有效下发", "空闲内下发", "顺序倒置"],
               [[x["name"], x["count"], num(x["free_s"]), x["launch_count"],
                 x["launch_in_gap_count"], x["late_launch_count"]] for x in w.get("next_tasks", [])[:6]], "wide")
    s += note("Free ≥ 3% 时重点检查。仅匹配恰好在空闲终点启动的唯一任务。下发时间晚于设备启动的记录不用于推算等待。")
    links = w.get("next_tasks", [])
    if links and links[0].get("launch_count"):
        item = links[0]
        s += note(f'首行中 {item["launch_count"]} 条可用连线的空闲分解为下发前 {duration(item.get("pre_launch_free_s"))}、'
                  f'下发中 {duration(item.get("launch_in_free_s"))}、下发后 {duration(item.get("post_launch_free_s"))}。'
                  "仅统计时间顺序有效的子集。")
    s += h(2, "核对 Host 调用和下发")
    relevant = [x for x in w.get("apis", []) if x["free_s"] > 0]
    s += table(["调用", "轨道", "次数", "区间并集 / s", "与 Free 相交 / s"],
               [[x["name"], x["source"], x["count"], num(x["union_s"]), num(x["free_s"])]
                for x in relevant[:8]], "wide")
    if w.get("gaps"):
        s += "<details><summary>最长空闲与下发样例 · 相对所选窗口起点</summary>" + table(
            ["开始 / s", "结束 / s", "持续 / ms", "后继", "下发 / s", "主要相交 API"],
            [[num(x["start_s"], 6), num(x["end_s"], 6), num(x["duration_s"] * 1000),
              x["next_task"], num(x["launch_start_s"], 6), " · ".join(x["apis"][:3])]
             for x in w["gaps"][:10]], "wide") + "</details>"
    s += note("API 可嵌套，交集不相加，不能直接认定 Host 阻塞。" if relevant else
              "尚无可核验的 Host 与空闲交集。不能从 API 总耗时判断下发瓶颈。")
    return s + box("沿依赖核验", a["check"]) + features(a, 3)


def memory(r, diag, ctx):
    a = diag["areas"]["memory"]
    s = strip("04　显存瓶颈", a["action"] or a["state"], a["summary"])
    s += h(1, "峰值与容量")
    s += stats([(title, num(ctx[key], 2) + " GiB" if key in ctx else MISSING, hint)
                for key, title, hint in [("memory_peak_gib", "已分配峰值", "max_memory_allocated"),
                                         ("reserved_peak_gib", "预留峰值", "max_memory_reserved"),
                                         ("capacity_gib", "单卡容量", "不同阶段峰值不可直接相减")]])
    counters = r.get("memory", {})
    if counters.get("peaks"):
        s += table(["来源", "组件", "采样数", "单位", "分配峰值", "预留峰值", "分配峰值时刻 / s"],
                   [[x["source"], x["component"], x["samples"], x["unit"], num(x["allocated"]),
                     num(x["reserved"]), num(x.get("allocated_at_s"), 6)]
                    for x in counters["peaks"]], "wide")
        s += note("组件样本按原始单位显示，相对选区起点计时。不同组件和独立峰值不能相加或代替完整更新的全卡峰值。")
    for warning in counters.get("notes", []):
        s += note(warning)
    updates = [x for x in r.get("segments", []) if x["kind"] == "optimizer"]
    if updates:
        span = sum(x["end_ns"] - x["start_ns"] for x in updates) / 1e9
        idle = sum(x["free_ns"] for x in updates) / 1e9
        s += note(f"优化器核心调用 {duration(span)}，其中 Free 为 {duration(idle)}。需要传输或内存快照证据才能归因到换入换出。")
    s += h(2, "核实显存来源与当前策略") + f'<p>{text(a["check"])}</p>'
    return s + features(a, 3)


def _micro_values(x):
    duration_s = x["duration_s"]
    def values(row, total):
        data = [total] + [row[k] for k in KEYS]
        if not all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in data):
            raise ValueError("Invalid micro-step values")
        return data
    return [values(x, duration_s), values(x["forward"], x["backward_start_s"] - x["start_s"]),
            values(x["backward"], x["end_s"] - x["backward_start_s"])]


def microsteps(r, interactive):
    raw = r.get("micro_steps", [])
    if not raw:
        return ""
    series = [_micro_values(x) for x in raw]
    n = len(series)
    slow = max(range(n), key=lambda j: series[j][0][0])
    alt = [j for j in range(n) if j != slow]
    ref = min(alt, key=lambda j: abs(series[slow][0][1] - series[j][0][1])) if alt else None
    title = f'微步 {raw[slow]["index"]} 用时最长' if alt else "本窗只有一个完整微步"
    why = (f'默认对照为计算时长最接近的微步 {raw[ref]["index"]}。切换阶段可查看同一对微步的时间差。'
           if ref is not None and interactive else "完整微步按时间排列。只有同等工作量才能判断回归。")
    s = strip("05　微步对照", title, why)
    if interactive and alt:
        s += ('<div class="controls"><label>所选微步<select id="subject"></select></label>'
              '<label>对照<select id="reference"></select></label>'
              '<label>阶段<select id="period"><option>完整微步</option><option>前向</option>'
              '<option>反向</option></select></label><button id="restore">恢复默认</button></div>')
    s += '<div class="compare"><div>' + legend() + '<div id="micros">'
    longest = max(x[0][0] for x in series) or 1
    for i, x in enumerate(raw):
        tag = "button" if alt and interactive else "div"
        values = " ".join(str(v) for phase in series[i] for v in phase)
        s += f'<{tag} class="micro" data-times="{values}"><b>{text(x["index"])}</b><span class="bar">'
        for v, cls in zip(series[i][0][1:], ("cmp", "com", "free")):
            s += f'<i class="{cls}" style="width:{v * 100 / longest:.5f}%"></i>'
        s += f'</span><em>{num(series[i][0][0])}</em></{tag}>'
    s += '</div></div><div aria-live="polite" id="differences">'
    if alt:
        s += table(["指标 / s", "所选", "对照", "差值"], [
            [lab, num(v), num(b), num(v-b)] for lab, v, b in zip(
                ("总时长", "计算", "未掩盖通信", "Free"), series[slow][0], series[ref][0])])
        s += note(f'默认选择微步 {raw[slow]["index"]}，对照微步 {raw[ref]["index"]}。')
    else:
        s += note("缺少第二个完整微步，不计算差值。")
    s += "</div></div>" + note("横条单位为秒，差值为所选减对照。反向窗口可含重计算。有效 token 和专家负载需另行核对。")
    return s


def plan(diag, ctx, r):
    number = "06" if r.get("micro_steps") else "05"
    s = strip(number + "　实验计划与复测", "按证据选择一个实验",
              "先确认工作量和数据边界。每次只改变一项，候选配置需确认后端、模型适配与资源余量。")
    primary = diag["primary"]
    order = sorted(AREAS, key=lambda k: k != primary)
    s += h(1, "实测基线与排查顺序")
    s += stats([(lab, num(ctx[k], 2) if k in ctx else MISSING, unit) for k, lab, unit in [
        ("stable_step_ms", "稳态更新耗时", "ms / optimizer step"),
        ("tokens_per_s", "有效吞吐", "tokens/s"), ("mfu_pct", "MFU", "% · 需对齐 FLOPs 口径")]])
    s += table(["方向", "本轮决策", "前置核验"], [
        [AREAS[k], a["action"] or a["state"], a["check"]] for k in order for a in [diag["areas"][k]]
    ], "choices plan")
    if primary:
        focus = diag["areas"][primary]
        if focus["action"]:
            s += box("首个条件试验 · " + focus["action"], focus["validate"])
        else:
            s += box("先补证据，再改配置", focus["check"])
    s += h(2, "统一验收")
    s += box("同口径复测", "固定数据、有效 token、精度、硬件拓扑和无关并行配置。排除预热、保存和采集开销，交替重复基线和候选。比较稳态 Step 中位数和 P95、有效吞吐、同口径 MFU、显存、loss 与梯度。若仅转移等待或收益未超出波动，恢复基线。")
    if r.get("validation"):
        state = {"matched": "官方整步统计已对账", "partial": "仅部分汇总可对账",
                 "unavailable": "缺少完整整步汇总"}.get(r["validation"].get("status"), "未确认")
        s += note(state + "。单个 Profiler Step 不保证覆盖一个稳态更新。")
    s += (f'<p class="note">选型依据　<a href="{GUIDE}" rel="noopener" target="_blank">'
          'MindSpeed 26.1.0 · FSDP2 后端模型性能优化指南</a>。本报告为离线分析，没有执行训练。</p>')
    return s


def build(report, ctx, appendix, interactive=False):
    d = assess(report, ctx)
    pages = [
        ("summary", "总览", "peach", overview(report, ctx, d)),
        ("comm", "通信", "peach", communication(report, d)),
        ("prefetch", "", "peach", prefetch(report, ctx, d)),
        ("compute", "计算", "mint", computation(d, ctx)),
        ("host", "Host", "lilac", host(report, d)),
        ("memory", "显存", "lemon", memory(report, d, ctx)),
    ]
    if report.get("micro_steps"):
        pages.append(("micro", "微步对照", "sky", microsteps(report, interactive)))
    pages.append(("plan", "实验计划", "sky", plan(d, ctx, report)))
    css = (ASSETS / "report.css").read_text(encoding="utf-8")
    nav = "".join(f'<a class="link" href="#{key}">{label}</a>' for key, label, _, _ in pages if label)
    main = "".join(f'<section id="{k}" class="sheet {color}"><div class="folio">'
                   f'<span>FSDP2 性能诊断</span><b>{i:02d} / {len(pages):02d}</b></div>{body}</section>'
                   for i, (k, _, color, body) in enumerate(pages, 1))
    js = ""
    if interactive:
        js = "<script>" + (ASSETS / "report.js").read_text(encoding="utf-8") + "</script>"
    return ('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<meta http-equiv="Content-Security-Policy" content="default-src \'none\'; '
            'style-src \'unsafe-inline\'; script-src \'unsafe-inline\'; base-uri \'none\'">'
            f'<title>FSDP2 性能瓶颈诊断与优化选型</title><style>{css}</style></head><body>'
            '<nav><div class="nav"><a class="brand" href="#summary">'
            '<i><b></b><b></b><b></b><b></b></i>FSDP2 诊断</a>' + nav +
            '<a class="link" href="#details">实测明细</a></div></nav><main>' + main +
            '<details id="details" class="sheet sky"><summary>实测明细 · 原始统计、逐层事件与对照</summary>'
            + appendix + '</details></main><footer>FSDP2　/　离线诊断<a href="#summary">回到总览 ↑</a>'
            '</footer>' + js + '</body></html>')

