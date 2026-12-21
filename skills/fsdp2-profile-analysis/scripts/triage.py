"""Route observations to discriminating checks, without prescribing changes."""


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
            f"有 {len(fs['events']) - fs['linked_events']} 个 AG/RS 事件未关联模块。",
            "检查通信组、连接 ID、同线程标记或补充事件映射。仅凭算子名称不能确定 FSDP 归属。",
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
