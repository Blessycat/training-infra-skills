"""Present the same observed values and evidence in the CLI and HTML."""
STATES = {"insufficient": "证据不足", "comparable": "可比", "not_comparable": "不可比",
          "pass": "通过", "fail": "未通过"}
NAMES = {
    "rank_view": "两边 Rank 视角不一致或一侧未标注", "hardware": "设备型号与拓扑", "workload": "样本与监督范围", "precision": "精度",
    "controls": "其余固定条件", "devices": "卡数", "update_set": "更新步集合",
    "complete_interval": "连续更新记录", "steady_window": "明确的稳态窗口",
    "seconds": "逐步耗时", "effective_tokens": "逐步全局有效 token",
    "effective_samples": "逐步全局有效样本数", "work_amount": "全局有效工作量",
    "skipped_update": "存在跳过更新", "empty_update": "空更新", "nonfinite": "非有限指标",
    "a.path_verified": "基线实现命中", "b.path_verified": "候选实现命中",
}


def display(value):
    return "—" if value is None else f"{value:.7g}"


def takeaways(r):
    proof = r["comparability"]
    problems = set(proof["conflicts"] + proof["missing"])
    if "nonfinite" in problems:
        return "发现非有限指标。先定位异常更新并核对数据和参数状态。"
    if any(item["outside_comparison"] for item in r["stream_health"].values()):
        return "对比窗口以外出现非有限指标。保留窗口内的结果，先复核异常所在的原始记录。"
    if "empty_update" in problems:
        return "有更新的有效工作量为零。核对数据输入、计数方式和更新状态。"
    work_keys = {"effective_tokens", "effective_samples", "work_amount", "workload"}
    if problems & work_keys:
        if work_keys & set(proof["conflicts"]):
            return "工作量或样本改变了。先核对样本范围和计数规则，当前差异不能归因给这次改动。"
        return "现有记录不足以确认两轮完成了相同的有效工作量。日志 TPS 与全局有效吞吐分开报告。"
    if problems & {"rank_view", "complete_interval", "update_set", "steady_window"}:
        return "核对进程、重试和共同稳态窗口，先排除缺步或错误配对。"
    if problems:
        return "先核实列出的实验条件和目标实现的实际调用，再讨论改动收益。"
    if r["loss"]["state"] == "fail" or r["grad_norm"]["state"] == "fail":
        return "观测数值超出容差。先复核首个异常前的输入、累积和更新状态。"
    if r["memory"]["state"] == "fail":
        return "候选记录已超出显存预算，先核对峰值来源及对应进程。"
    if r["throughput"]["state"] == "fail":
        return "吞吐未达目标。核对分段开销，有对应采集再追查设备侧差异。"
    if any(r[key]["state"] == "insufficient" for key in ("throughput", "loss", "grad_norm", "memory")):
        return "实验条件可比，仍有未验证指标。按事先约定的验收标准逐项检查。"
    return "这段记录满足所列条件。交付前还需考虑重复试验波动和整轮成本。"


def context(r):
    w, proof = r["window"], r["comparability"]
    steps = w["common"]
    lines = [f"共同更新 {steps[0]}–{steps[-1]}，共 {len(steps)} 个观测点",
             f"性能归因　{STATES[proof['state']]}"]
    for key, label in (("conflicts", "冲突或异常"), ("missing", "缺少")):
        if proof[key]:
            lines.append(label + "　" + "、".join(NAMES[k] for k in proof[key]))
    for side in ("a", "b"):
        meta = r["streams"][side]
        rank = meta["rank"] if meta["rank"] is not None else "未标注"
        attempt = meta["attempt"] if meta["attempt"] is not None else "未标注"
        additional = (f"　文件中未绑定的计时 {meta['unbound_times_in_file']} 条"
                      if meta.get("unbound_times_in_file") is not None else "")
        lines.append(f"{side.upper()}　Rank {rank}　区段 {attempt}"
                     f"　单侧步数 {len(w['only_' + side])}　排除 {sum(w['excluded_' + side].values())} 条"
                     + additional)
        health = r["stream_health"][side]
        event = health["first_outside"] or health["first_nonfinite"]
        if event:
            scope = "窗口内" if event["in_comparison"] else "窗口外"
            lines.append(f"{side.upper()}　该区段共发现 {health['nonfinite_count']} 个非有限指标，"
                         f"其中 {health['outside_comparison']} 个在窗口外。"
                         f"{scope}首例为更新 {event['step']} 的 {event['field']}，第 {event['line']} 行")
    lines.extend(r.get("warnings", []))
    return lines


def observed(r):
    n = len(r["window"]["common"])
    rows = []
    for key, label in (("seconds", "步时中位数 (s)"), ("tps", "日志 tps 中位数"),
                       ("loss", "loss 中位数"), ("grad_norm", "grad_norm 中位数"),
                       ("memory_gib", "记录中的最大显存 (GiB)")):
        agg = "max" if key == "memory_gib" else "median"
        cells = [f"{display(x[key][agg])} ({x[key]['count']}/{n})" for x in (r["a"], r["b"])]
        rows.append([label, *cells])
    if "p95" in r["a"]["seconds"]:
        rows.append(["步时 P95 (s)", *[display(r[s]["seconds"]["p95"]) for s in ("a", "b")]])
        if any(r[s]["nominal_samples_per_second"] is not None for s in ("a", "b")):
            rows.append(["名义样本/s 中位数", *[display(r[s]["nominal_samples_per_second"]) for s in ("a", "b")]])
    units = [r.get("work_unit")] if r.get("work_unit") else []
    rows.append(["耗时合计 (s)", display(r["a"]["total_seconds"]), display(r["b"]["total_seconds"])])
    for unit in units:
        label = "有效样本" if unit == "samples" else "有效 token"
        for key, title in (("total_effective_" + unit, label + "合计"),
                           (unit + "_per_second", "全局" + label + "/s"),
                           ("device_hours_per_million_" + unit, "每百万" + label + "卡时")):
            rows.append([title, display(r["a"][key]), display(r["b"][key])])
    return rows


def decisions(r):
    rows = []
    for key, label, units in (("throughput", "吞吐目标", "%"), ("loss", "loss 观测容差", ""),
                              ("grad_norm", "grad_norm 观测容差", ""), ("memory", "候选显存", " GiB")):
        outcome = r[key]
        bound = next(outcome[k] for k in ("min_gain_pct", "atol", "limit_gib") if k in outcome)
        detail = f"阈值 {display(bound)}{units}" if bound is not None else "未指定阈值"
        event = outcome.get("first_violation")
        if event:
            detail += (f"　首次可见异常在更新 {event['step']}，"
                       f"A 第 {event['a_line']} 行，B 第 {event['b_line']} 行")
        rows.append((label, outcome["state"], detail))
    return rows


def percent(v):
    return "—" if v is None else f"{v:+.2f}%"


NOTE = "数值检查只比较已记录的值。输入不同时不作精度归因。单次观测不证明收敛或长期稳定性。"


def report(r):
    lines = [takeaways(r), "", *context(r), "", "| 观测指标 | 基线 A | 候选 B |", "| --- | ---: | ---: |"]
    lines.extend("| " + " | ".join(row) + " |" for row in observed(r))
    if r.get("logged_tps_change_pct") is not None:
        lines.append("日志 TPS 中位数变化　" + percent(r["logged_tps_change_pct"]))
    lines.extend(["", "步时中位数变化　" + percent(r["median_time_change_pct"]),
                  "观测吞吐变化　" + percent(r["observed_throughput_change_pct"])])
    lines.extend(f"{name}　{STATES[state]}　{detail}" for name, state, detail in decisions(r))
    return "\n".join([*lines, NOTE])
