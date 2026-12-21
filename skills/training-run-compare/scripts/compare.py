"""Compare optimizer updates, keeping observations and evidence checks separate."""
import argparse
import json
import math
import statistics
import sys
from collections import Counter

from trainlog import distinct, read

IDENTITY = ("hardware", "workload", "precision", "controls")
RUN_FIELDS = set(IDENTITY) | {"devices", "tokens_per_update", "path_verified"}
LIMITS = {"loss_atol", "grad_norm_atol", "min_gain_pct", "memory_limit_gib"}


def validate_facts(data):
    if not isinstance(data, dict) or set(data) - {"a", "b"} - LIMITS:
        raise ValueError("facts 顶层字段不符合约定")
    for name in LIMITS & data.keys():
        val = data[name]
        if type(val) not in (int, float) or not math.isfinite(val) or val < 0:
            raise ValueError(f"{name} 需要有限非负数")
    for side in ("a", "b"):
        item = data.get(side, {})
        if not isinstance(item, dict) or set(item) - RUN_FIELDS:
            raise ValueError(f"facts.{side} 有未知字段或格式错误")
        for key, val in item.items():
            if key in IDENTITY and (not isinstance(val, str) or not val.strip()):
                raise ValueError(f"{side}.{key} 需要非空标识")
            if key in {"devices", "tokens_per_update"} and (type(val) is not int or val <= 0):
                raise ValueError(f"{side}.{key} 应为正整数")
            if key == "path_verified" and type(val) is not bool:
                raise ValueError(f"{side}.path_verified 应为布尔值")
    return data


def window(rows, facts, steps):
    keep, excluded = {}, Counter()
    for row in rows:
        step = row["step"]
        if steps and not steps[0] <= step <= steps[1]:
            excluded["outside_window"] += 1
            continue
        if row.get("phase", "steady") != "steady":
            excluded[row["phase"]] += 1
            continue
        row = row.copy()
        if "tokens_per_update" in facts:
            if row.setdefault("effective_tokens", facts["tokens_per_update"]) != facts["tokens_per_update"]:
                raise ValueError(f"第 {row['line']} 行有效 token 与 facts 冲突")
        keep[step] = row
    return keep, dict(excluded)


def stats(rows, facts):
    out = {}
    for key in ("loss", "grad_norm", "seconds", "memory_gib", "tps", "effective_tokens"):
        values = [row[key] for row in rows if key in row]
        out[key] = {"count": len(values), "median": statistics.median(values) if values else None,
                    "max": max(values, default=None)}
    out["tokens_per_second"] = out["device_hours_per_million_tokens"] = None
    out["total_seconds"] = out["total_effective_tokens"] = None
    if out["seconds"]["count"] == len(rows):
        out["total_seconds"] = math.fsum(row["seconds"] for row in rows)
    if out["effective_tokens"]["count"] == len(rows):
        out["total_effective_tokens"] = sum(row["effective_tokens"] for row in rows)
    if out["total_seconds"] and out["total_effective_tokens"] is not None:
        rate = out["total_effective_tokens"] / out["total_seconds"]
        out["tokens_per_second"] = rate
        if rate and "devices" in facts:
            out["device_hours_per_million_tokens"] = facts["devices"] * 1e6 / (3600 * rate)
    return out


def pct(before, after):
    if before in (None, 0) or after is None:
        return None
    return (after - before) * 100.0 / before


def evidence(a, b, common, facts, steps):
    missing, conflicts = [], []
    fa, fb = facts.get("a", {}), facts.get("b", {})
    for key in (*IDENTITY, "devices"):
        if key not in fa or key not in fb:
            missing.append(key)
        elif fa[key] != fb[key]:
            conflicts.append(key)
    for label, run in (("a", fa), ("b", fb)):
        if "path_verified" not in run:
            missing.append(label + ".path_verified")
        elif not run["path_verified"]:
            conflicts.append(label + ".path_verified")
    if a.keys() != b.keys():
        conflicts.append("update_set")
    first, last = steps or (common[0], common[-1])
    if len(common) != last - first + 1:
        missing.append("complete_interval")
    if not steps and any("phase" not in stream[i] for stream in (a, b) for i in common):
        missing.append("steady_window")
    for key in ("seconds", "effective_tokens"):
        if any(key not in stream[i] for stream in (a, b) for i in common):
            missing.append(key)
    if any(a[i]["effective_tokens"] != b[i]["effective_tokens"] for i in common
           if "effective_tokens" in a[i] and "effective_tokens" in b[i]):
        conflicts.append("effective_tokens")
    if any(stream[i].get("effective_tokens") == 0 for stream in (a, b) for i in common):
        conflicts.append("empty_update")
    if any(stream[i]["nonfinite"] for stream in (a, b) for i in common):
        conflicts.append("nonfinite")
    return {
        "state": "not_comparable" if conflicts else "insufficient" if missing else "comparable",
        "conflicts": conflicts, "missing": missing,
    }


def parity(pairs, field, limit):
    first = None
    diffs = []
    for pair in pairs:
        a, b = pair["a"], pair["b"]
        invalid = any(field in r["nonfinite"] for r in (a, b))
        error = None
        if field in a and field in b:
            error = abs(a[field] - b[field])
            diffs.append(error)
        if first is None and (invalid or (error is not None and limit is not None and error > limit)):
            first = {"step": a["step"], "a_line": a["line"], "b_line": b["line"],
                     "nonfinite": invalid, "abs_diff": error}
    if first:
        state = "fail"
    elif len(diffs) != len(pairs) or limit is None:
        state = "insufficient"
    else:
        state = "pass"
    return {"state": state, "atol": limit, "observations": len(diffs),
            "max_abs_diff": max(diffs, default=None), "first_violation": first}


def compare(a_rows, b_rows, facts, steps=None):
    """Compare already selected streams, never aggregating ranks or retries."""
    validate_facts(facts)
    if steps and (steps[0] < 0 or steps[0] > steps[1]):
        raise ValueError("窗口应满足 0 <= FIRST <= LAST")
    a, excluded_a = window(a_rows, facts.get("a", {}), steps)
    b, excluded_b = window(b_rows, facts.get("b", {}), steps)
    common = sorted(a.keys() & b.keys())
    if not common:
        raise ValueError("两轮没有共同的可用更新步，请检查区段、阶段和步号")
    pairs = [{"a": a[i], "b": b[i]} for i in common]
    left = stats([a[i] for i in common], facts.get("a", {}))
    right = stats([b[i] for i in common], facts.get("b", {}))
    proof = evidence(a, b, common, facts, steps)
    gain = pct(left["tokens_per_second"], right["tokens_per_second"])
    speed = proof["state"]
    if speed == "comparable":
        speed = ("insufficient" if "min_gain_pct" not in facts or gain is None else
                 "pass" if gain >= facts["min_gain_pct"] else "fail")
    peak = right["memory_gib"]["max"]
    budget = facts.get("memory_limit_gib")
    memory = "insufficient"
    if peak is not None and budget is not None:
        if peak > budget:
            memory = "fail"
        elif right["memory_gib"]["count"] == len(common):
            memory = "pass"
    return {
        "schema": "training-run-compare/v1",
        "window": {"requested": steps, "common": common, "only_a": sorted(a.keys() - b.keys()),
                   "only_b": sorted(b.keys() - a.keys()), "excluded_a": excluded_a, "excluded_b": excluded_b},
        "a": left, "b": right, "comparability": proof,
        "median_time_change_pct": (pct(left["seconds"]["median"], right["seconds"]["median"])
                                   if left["seconds"]["count"] == right["seconds"]["count"] == len(common)
                                   else None),
        "observed_throughput_change_pct": gain,
        "throughput": {"state": speed, "min_gain_pct": facts.get("min_gain_pct")},
        "memory": {"state": memory, "limit_gib": budget},
        "loss": parity(pairs, "loss", facts.get("loss_atol")),
        "grad_norm": parity(pairs, "grad_norm", facts.get("grad_norm_atol")),
        "pairs": pairs,
    }


STATES = {"insufficient": "证据不足", "comparable": "可比", "not_comparable": "不可比",
          "pass": "通过", "fail": "未通过"}
NAMES = {
    "hardware": "设备型号与拓扑", "workload": "样本与监督范围", "precision": "精度",
    "controls": "其余固定条件", "devices": "卡数", "update_set": "更新步集合",
    "complete_interval": "连续更新记录", "steady_window": "明确的稳态窗口",
    "seconds": "逐步耗时", "effective_tokens": "逐步全局有效 token",
    "empty_update": "空更新", "nonfinite": "非有限指标",
    "a.path_verified": "基线实现命中", "b.path_verified": "候选实现命中",
}


def display(value):
    return "—" if value is None else f"{value:.7g}"


def report(r):
    w, proof = r["window"], r["comparability"]
    steps = w["common"]
    lines = [f"共同更新 {steps[0]}–{steps[-1]}，共 {len(steps)} 个观测点",
             f"性能归因　{STATES[proof['state']]}"]
    for key, label in (("conflicts", "冲突或异常"), ("missing", "缺少")):
        if proof[key]:
            lines.append(label + "　" + "、".join(NAMES[k] for k in proof[key]))
    for side in ("a", "b"):
        meta = r["streams"][side]
        lines.append(f"{side.upper()}　Rank {meta['rank'] if meta['rank'] is not None else '未标注'}"
                     f"　区段 {meta['attempt']}　单侧步数 {len(w['only_' + side])}"
                     f"　排除 {sum(w['excluded_' + side].values())} 条"
                     f"　文件中未绑定的计时 {meta['unbound_times_in_file']} 条")
    lines.extend(["", "| 观测指标 | 基线 A | 候选 B |", "| --- | ---: | ---: |"])
    for key, label in (("seconds", "步时中位数 (s)"), ("tps", "日志 tps 中位数"),
                       ("loss", "loss 中位数"), ("grad_norm", "grad_norm 中位数"),
                       ("memory_gib", "记录中的最大显存 (GiB)")):
        agg = "max" if key == "memory_gib" else "median"
        cells = [f"{display(x[key][agg])} ({x[key]['count']}/{len(steps)})" for x in (r["a"], r["b"])]
        lines.append(f"| {label} | {cells[0]} | {cells[1]} |")
    for key, label in (("total_effective_tokens", "有效 token 合计"), ("total_seconds", "耗时合计 (s)"),
                       ("tokens_per_second", "全局有效 token/s"),
                       ("device_hours_per_million_tokens", "每百万有效 token 卡时")):
        lines.append(f"| {label} | {display(r['a'][key])} | {display(r['b'][key])} |")
    lines.append("")
    for key, label in (("median_time_change_pct", "步时中位数变化"),
                       ("observed_throughput_change_pct", "观测吞吐变化")):
        if r[key] is not None:
            lines.append(f"{label}　{r[key]:+.2f}%")
    for key, label in (("throughput", "吞吐目标"), ("loss", "loss 观测容差"), ("grad_norm", "grad_norm 观测容差"),
                       ("memory", "候选显存")):
        outcome = r[key]
        bound = next(outcome[k] for k in ("min_gain_pct", "atol", "limit_gib") if k in outcome)
        detail = f"　阈值 {display(bound)}" if bound is not None else ""
        event = outcome.get("first_violation")
        if event:
            detail += (f"　首次可见异常在更新 {event['step']}，"
                      f"A 第 {event['a_line']} 行，B 第 {event['b_line']} 行")
        lines.append(f"{label}　{STATES[outcome['state']]}{detail}")
    lines.append("数值检查只比较已记录的值。输入不同时不作精度归因。单次观测不证明收敛或长期稳定性。")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for side in ("a", "b"):
        parser.add_argument(side, help="TorchTitan text log or normalized .jsonl")
        parser.add_argument("--rank-" + side, type=int)
        parser.add_argument("--attempt-" + side, type=int)
    parser.add_argument("--steps", nargs=2, type=int, metavar=("FIRST", "LAST"),
                        help="inclusive confirmed steady optimizer updates")
    parser.add_argument("--facts", help="optional JSON control identifiers and thresholds")
    parser.add_argument("--json", action="store_true", help="include all aligned rows and line numbers")
    args = parser.parse_args()
    try:
        facts = {}
        if args.facts:
            with open(args.facts, encoding="utf-8-sig") as stream:
                facts = json.load(stream, object_pairs_hook=distinct)
        streams, rows = {}, []
        for side in ("a", "b"):
            try:
                data, streams[side] = read(getattr(args, side), getattr(args, "rank_" + side),
                                           getattr(args, "attempt_" + side))
                rows.append(data)
            except ValueError as exc:
                raise ValueError(f"{side.upper()} 日志，{exc}") from exc
        result = compare(*rows, facts, args.steps)
        result["streams"] = streams
        output = json.dumps(result, allow_nan=False, ensure_ascii=False, indent=2)
        print(output if args.json else report(result))
    except (OSError, ValueError, OverflowError) as exc:
        print(f"无法对比　{exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
