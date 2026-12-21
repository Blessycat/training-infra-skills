"""Route observations to discriminating checks, without prescribing changes."""

from collections import Counter


def _time(seconds):
    return f"{seconds:.4g} s" if seconds >= 1 else f"{seconds * 1e3:.4g} ms"


def _training_checks(report, add):
    # Compare like windows. A profiler step may contain a long, unlabelled
    # interval with very different communication from the forward/backward.
    stages = report.get("segments", [])
    gaps = [s for s in stages if s["kind"] == "between_optimizers"]
    if gaps:
        duration = sum(s["end_ns"] - s["start_ns"] for s in gaps) / 1e9
        exposed = sum(s["exposed_ns"] for s in gaps) / 1e9
        add(
            "between_optimizers",
            f"优化器调用之间有 {_time(duration)} 未落在完整前反向内，其中未掩盖通信 {_time(exposed)}。",
            "先用日志核对这段在做什么。不要直接将其摊到各层，也不要仅凭间隔认定在保存权重。",
        )
    buckets = Counter()
    for row in report.get("micro_steps", []):
        for piece in row["buckets"]:
            names = tuple((m["group"], m["op"]) for m in piece["members"])
            buckets[names] += round(piece["seconds"] * 1e9)
    if not buckets:
        return
    highest = max(buckets.values())
    winners = [key for key, v in buckets.items() if v == highest]
    if len(winners) != 1 or not winners[0]:
        return
    key = winners[0]
    label = " ＋ ".join(f"{g}/{op}" for g, op in key)
    mode = "仅见这组通信" if len(key) == 1 else "这些通信同时出现"
    hint = (
        "按同组同次交换，比较各 Rank 的到达时间和收发量，再区分正向、重计算与反向。"
        if any("alltoall" in op.lower().replace("_", "") for _, op in key)
        else "对齐通信组、调用与设备依赖。多个实例并发的部分只计一次。"
    )
    add(
        "micro_leader",
        f"在完整前反向的未掩盖通信中，{label} 占比最高。{mode}的时间为 {_time(buckets[key] / 1e9)}。",
        hint,
    )


def checks(report):
    out = []

    def add(code, observation, check):
        out.append(dict(code=code, observation=observation, verify=check))

    metrics = report["metrics"]
    fs = report["fsdp2"]
    val = report["validation"]
    if val["status"] != "matched":
        add(
            "summary",
            "完整 Step 的五项汇总未全部复核。",
            "核对同设备、同步号的 step_trace_time.csv 和采集边界。",
        )
    if any(i["method"] == "by_event_start" for i in val["checked"]):
        add(
            "boundaries",
            "CSV 按事件起点归步，本窗口按区间裁切。",
            "跨步事件会产生差值，比较时统一归步口径。",
        )
    _training_checks(report, add)
    summary = fs.get("prefetch_summary", {})
    if summary.get("matched_prefetch"):
        n = summary["matched_prefetch"]
        exposed = sum(g["exclusive_ns"] for g in summary["groups"]) / 1e9
        add(
            "prefetch",
            f"选区内 {n} 次完整 AG 有预取标记，独占未掩盖通信合计 {_time(exposed)}。",
            "先看独占时间较长且紧接着拷出的实例。要判断是否等待，还需知道去掉参数依赖后，计算最早何时能开始。",
        )
    later = []
    for indices in fs.get("repeated_calls", []):
        rows = [fs["events"][i] for i in indices]
        if rows[0].get("prefetch"):
            later.extend(r for r in rows[1:] if r.get("trigger") in ("pre_forward", "pre_backward"))
    if later:
        duration = sum(r["exclusive_ns"] for r in later) / 1e9
        add(
            "repeated_ag",
            f"首次 AG 带预取标记后，又有 {len(later)} 次同模块同方向的 AG 在进入模块时发起，独占合计 {_time(duration)}。",
            "展开同一模块的多次通信，区分每次的外层调用。核实参数组是否相同、两次调用之间是否重新分片，再考虑调整预取。",
        )
    missing = metrics["leading_unclassified_seconds"] + metrics["trailing_unclassified_seconds"]
    if missing:
        add(
            "coverage",
            f"窗口首尾共 {missing * 1000:.4g} ms 未分类。",
            "检查 Preparing 与采集边缘，未分类时间不计入 Free。",
        )
    if fs["events"] and fs["linked_events"] < len(fs["events"]):
        add(
            "unlinked",
            f"有 {len(fs['events']) - fs['linked_events']} 个 AG/RS 未关联模块，其中可能包含其他并行组的通信。",
            "先按组和框架标记确认用途，再核对下发记录与事件映射。",
        )
    if fs["exposure"]["shared_ns"] or fs["exposure"]["unmatched_ns"]:
        add(
            "coverage_ops",
            "部分暴露区间同时命中多个通信实例或没有命中。",
            "保留共享和未匹配时间，检查各通信实例的边界与采集完整性。",
        )
    for kind in ("AG", "RS"):
        top = next((r for r in fs["layers"] if r["kind"] == kind and r["exclusive_ns"]), None)
        if top:
            check = (
                "对齐预取发起、AG 完成、参数拷出和独立的需求时刻，区分下发晚与通信慢。"
                if kind == "AG"
                else "对照反向设备计算终点、梯度累积及同步开关。HSDP 的 RS 和副本 AllReduce 分开检查。"
            )
            tied = [
                r
                for r in fs["layers"]
                if r["kind"] == kind and r["exclusive_ns"] == top["exclusive_ns"]
            ]
            label = f"{len(tied)} 个分组并列，每组" if len(tied) > 1 else f"{top['module']} 的"
            add(
                kind,
                f"{label} {kind} 独占暴露 {top['exclusive_ns'] / 1e6:.4g} ms，居已关联同类分组首位。",
                check,
            )
    if metrics["free"]["status"] == "attention":
        add(
            "free",
            "Free 达到本工具的筛查阈值。",
            "对齐最长空闲段、Host 下发、同步与跨卡到达时间，避免直接归因于 CPU。",
        )
    if metrics["uncovered_communication"]["status"] != "good":
        add(
            "comm",
            "未掩盖通信达到本工具的筛查阈值。",
            "比较同一通信组、同一序号的各卡到达时间。等待时间长的卡可能更早到达。",
        )
    if (
        report["top_device_tasks"]
        and metrics["compute"]["seconds"] > metrics["denominator_seconds"] / 2
    ):
        add(
            "compute",
            "计算轨道超过三轨合计的一半。",
            "按任务并集检查热点及调用次数。该占比不能替代 MFU。",
        )
    return out
