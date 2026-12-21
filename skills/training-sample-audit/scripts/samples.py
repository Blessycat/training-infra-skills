"""逐更新样本守恒检查。Offline analysis, Python 3.9+."""
import argparse
import json
from pathlib import Path
import sys
from collections import Counter, defaultdict


def unique(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"字段重复 {key!r}")
        data[key] = value
    return data


def records(path):
    with path.open(encoding="utf-8-sig") as source:
        for line, raw in enumerate(source, 1):
            if raw.strip():
                try:
                    row = json.loads(raw, object_pairs_hook=unique)
                except ValueError as exc:
                    raise ValueError(f"第 {line} 行 JSON 无效") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"第 {line} 行不是对象")
                yield line, row


def integer(value, field, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} 必须是大于等于 {minimum} 的整数")
    return value


def windows(path, dp, expected_micro):
    integer(dp, "DP", 1)
    if expected_micro is not None:
        integer(expected_micro, "micro batches", 1)
    grouped = defaultdict(dict)
    for line, r in records(path):
        step = integer(r.get("update"), "update")
        worker = integer(r.get("dp"), "dp")
        micro = integer(r.get("micro", 0), "micro")
        ids = r.get("ids")
        if not isinstance(ids, list) or not all(isinstance(x, str) and x and x.isprintable() for x in ids):
            raise ValueError(f"第 {line} 行需要样本 ID 数组")
        if (worker, micro) in grouped[step] or worker >= dp:
            raise ValueError(f"第 {line} 行 DP 越界或微批重复")
        n = integer(r["effective_tokens"], "effective_tokens") if "effective_tokens" in r else None
        grouped[step][worker, micro] = (ids, n)
    if not grouped:
        raise ValueError("没有更新记录")
    out = {}
    for step, parts in grouped.items():
        workers = Counter(k[0] for k in parts)
        complete = len(workers) == dp and all(m < workers[w] for w, m in parts)
        if expected_micro is not None:
            complete = complete and all(n == expected_micro for n in workers.values())
        sequence = [(k, parts[k][0]) for k in sorted(parts)]
        totals = [v[1] for v in parts.values()]
        out[step] = (sequence, Counter(x for _, ids in sequence for x in ids),
                     sum(totals) if None not in totals else None, complete)
    return out


def analyze(args):
    a, b = windows(args.a, args.dp_a, args.micro_a), windows(args.b, args.dp_b, args.micro_b)
    rows = []
    for step in sorted(a.keys() | b.keys()):
        if step not in a or step not in b or not a[step][3] or not b[step][3]:
            rows.append(dict(update=step, status="incomplete"))
            continue
        sa, ca, ta, _ = a[step]
        sb, cb, tb, _ = b[step]
        loss, extra = ca - cb, cb - ca
        state = "changed" if loss or extra else "redistributed" if sa != sb else "same"
        if not ca or not cb:
            state = "empty"
        rows.append(dict(update=step, status=state, missing=sum(loss.values()), extra=sum(extra.values()),
                         missing_examples=loss.most_common(5), extra_examples=extra.most_common(5),
                         effective_delta=None if None in (ta, tb) else tb - ta))
    changed = [r for r in rows if r["status"] in ("changed", "empty") or r.get("effective_delta")]
    gaps = [r["update"] for r in rows if r["status"] == "incomplete"]
    details = [f"更新 {r['update']}　{r['status']}　监督量变化 {r.get('effective_delta')}" for r in rows
               if r["status"] != "same" or r.get("effective_delta") != 0][:12]
    first = changed[0]["update"] if changed else None
    if changed:
        details.insert(0, f"首个可见差异在更新 {first}，少 {changed[0]['missing']} 次，多 {changed[0]['extra']} 次")
    return dict(summary=f"检查 {len(rows)} 个更新，{len(changed)} 个样本或监督量异常，{len(gaps)} 个记录不全。",
                details=details, first_changed=first, incomplete=gaps, updates=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--dp-a", type=int, required=True)
    parser.add_argument("--dp-b", type=int, required=True)
    parser.add_argument("--micro-a", type=int, help="A 每次更新、每个 DP 分片预期微批数")
    parser.add_argument("--micro-b", type=int, help="B 每次更新、每个 DP 分片预期微批数")
    parser.add_argument("--json", action="store_true", help="输出结构化结果")
    args = parser.parse_args()
    try:
        result = analyze(args)
        result["schema"] = "training-sample-audit/v1"
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        else:
            print(result["summary"])
            for note in result.get("details", []):
                print(f"- {note}")
    except (ValueError, OSError, OverflowError, RecursionError) as exc:
        print(f"输入无法使用　{exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
