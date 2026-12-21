"""Compare optimizer updates, keeping observations and evidence checks separate."""
import argparse
import json
import math
import statistics
import sys
from collections import Counter

from trainlog import distinct, read
from summary import report

IDENTITY = ("hardware", "workload", "precision", "controls")
RUN_FIELDS = set(IDENTITY) | {"devices", "tokens_per_update", "samples_per_update", "path_verified"}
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
            if key in {"devices", "tokens_per_update", "samples_per_update"} and (type(val) is not int or val <= 0):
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
        for unit in ("samples", "tokens"):
            fixed = unit + "_per_update"
            if fixed in facts and row.setdefault("effective_" + unit, facts[fixed]) != facts[fixed]:
                raise ValueError(f"第 {row['line']} 行的 {unit} 与 facts 冲突")
        keep[step] = row
    return keep, dict(excluded)


def midpoint(values):
    if not values:
        return None
    result = statistics.median(values)
    if not math.isfinite(result):
        raise ValueError("中位数超出数值范围")
    return result


def stats(rows, facts):
    out = {}
    for key in ("loss", "grad_norm", "seconds", "memory_gib", "tps", "effective_tokens", "effective_samples"):
        values = [row[key] for row in rows if key in row]
        out[key] = {"count": len(values), "median": midpoint(values),
                    "max": max(values, default=None)}
    out["total_seconds"] = None
    if out["seconds"]["count"] == len(rows):
        out["total_seconds"] = math.fsum(row["seconds"] for row in rows)
    for unit in ("tokens", "samples"):
        key = "effective_" + unit
        speed_key = unit + "_per_second"
        cost_key = "device_hours_per_million_" + unit
        out[speed_key] = out[cost_key] = out["total_" + key] = None
        if out[key]["count"] != len(rows):
            continue
        total = sum(row[key] for row in rows)
        out["total_" + key] = total
        if out["total_seconds"]:
            rate = total / out["total_seconds"]
            if not math.isfinite(rate):
                raise ValueError("有效吞吐超出数值范围，请核实单位")
            out[speed_key] = rate
            if rate and "devices" in facts:
                out[cost_key] = facts["devices"] * 1e6 / (3600 * rate)
    return out


def pct(before, after):
    if before in (None, 0) or after is None:
        return None
    change = (after - before) / before * 100.0
    if not math.isfinite(change):
        raise ValueError("变化幅度超出数值范围，请核实输入单位")
    return change


def evidence(a, b, common, facts, steps, units):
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
    if a[common[0]].get("rank") != b[common[0]].get("rank"):
        missing.append("rank_view")
    if a.keys() != b.keys():
        conflicts.append("update_set")
    first, last = steps or (common[0], common[-1])
    if len(common) != last - first + 1:
        missing.append("complete_interval")
    if not steps and any("phase" not in stream[i] for stream in (a, b) for i in common):
        missing.append("steady_window")
    if not units:
        missing.append("work_amount")
    if any("seconds" not in stream[i] for stream in (a, b) for i in common):
        missing.append("seconds")
    for unit in sorted(units):
        key = "effective_" + unit
        if any(key not in stream[i] for stream in (a, b) for i in common):
            missing.append(key)
        if any(a[i][key] != b[i][key] for i in common if key in a[i] and key in b[i]):
            conflicts.append(key)
    if any(stream[i].get("effective_" + u) == 0 for stream in (a, b) for i in common for u in units):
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
            if not math.isfinite(error):
                raise ValueError("指标差异超出数值范围")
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


def health(rows, paired_steps):
    """Surface nonfinite values even when the throughput window excludes them."""
    findings = []
    for row in rows:
        for field in row["nonfinite"]:
            line = row.get("time_line", row["line"]) if field == "seconds" else row["line"]
            findings.append({"step": row["step"], "field": field, "line": line,
                             "in_comparison": row["step"] in paired_steps})
    return {
        "records_checked": len(rows),
        "nonfinite_count": len(findings),
        "outside_comparison": sum(not e["in_comparison"] for e in findings),
        "first_nonfinite": findings[0] if findings else None,
        "first_outside": next((e for e in findings if not e["in_comparison"]), None),
    }


def compare(a_rows, b_rows, facts, steps=None, work_unit=None):
    """Compare already selected streams, never aggregating ranks or retries."""
    validate_facts(facts)
    if steps and (steps[0] < 0 or steps[0] > steps[1]):
        raise ValueError("窗口应满足 0 <= FIRST <= LAST")
    a, excluded_a = window(a_rows, facts.get("a", {}), steps)
    b, excluded_b = window(b_rows, facts.get("b", {}), steps)
    common = sorted(a.keys() & b.keys())
    if not common:
        raise ValueError("两轮没有共同的可用更新步，请检查区段、阶段和步号")
    paired_steps = set(common)
    pairs = [{"a": a[i], "b": b[i]} for i in common]
    left = stats([a[i] for i in common], facts.get("a", {}))
    right = stats([b[i] for i in common], facts.get("b", {}))
    units = {u for u in ("tokens", "samples")
             if left["effective_" + u]["count"] or right["effective_" + u]["count"]}
    if work_unit is None:
        if len(units) > 1:
            raise ValueError("存在多种工作量单位，请用 --work-unit 选择计量单位，两侧需提供相同单位")
        work_unit = next(iter(units), None)
    elif work_unit not in ("samples", "tokens") or (units and work_unit not in units):
        raise ValueError("计量单位与实际记录不符")
    if work_unit:
        units.add(work_unit)
    proof = evidence(a, b, common, facts, steps, units)
    rate_key = work_unit + "_per_second" if work_unit else None
    gain = pct(left.get(rate_key), right.get(rate_key))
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
        "schema": "training-run-compare/v1", "work_unit": work_unit,
        "window": {"requested": steps, "common": common, "only_a": sorted(a.keys() - b.keys()),
                   "only_b": sorted(b.keys() - a.keys()), "excluded_a": excluded_a, "excluded_b": excluded_b},
        "a": left, "b": right, "comparability": proof,
        "stream_health": {"a": health(a_rows, paired_steps), "b": health(b_rows, paired_steps)},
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


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for side in ("a", "b"):
        parser.add_argument(side, help="TorchTitan text log or normalized .jsonl")
        parser.add_argument("--rank-" + side, type=int)
        parser.add_argument("--attempt-" + side, type=int)
    parser.add_argument("--steps", nargs=2, type=int, metavar=("FIRST", "LAST"),
                        help="inclusive confirmed steady optimizer updates")
    parser.add_argument("--work-unit", choices=("tokens", "samples"), help="unit for the primary throughput comparison")
    parser.add_argument("--facts", help="optional JSON control identifiers and thresholds")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--html", action="store_true", help="print a standalone HTML report")
    output.add_argument("--json", action="store_true", help="include all aligned rows and line numbers")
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
        result = compare(*rows, facts, args.steps, args.work_unit)
        result["streams"] = streams
        if args.html:
            from charts import document
            print(document(result))
        elif args.json:
            print(json.dumps(result, allow_nan=False, ensure_ascii=False, indent=2))
        else:
            print(report(result))
    except (OSError, ValueError, OverflowError) as exc:
        print(f"无法对比　{exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
