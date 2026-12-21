"""训练样本消费核对。Offline analysis, Python 3.9+."""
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


def read_updates(path, dp, micro_count, side):
    """A file represents committed updates from a single sampling stream or replica set."""
    if dp is not None:
        integer(dp, "DP", 1)
    if micro_count is not None:
        integer(micro_count, "micro batches", 1)
    shards = defaultdict(dict)
    explicit = None
    for line, row in records(path):
        update = integer(row.get("update"), "update")
        if explicit is not None and explicit != ("dp" in row):
            raise ValueError(f"第 {line} 行混用了全局与按分片记录的数据")
        explicit = "dp" in row
        if explicit and dp is None:
            raise ValueError(f"分片记录需要 --dp-{side} 指定独立数据分片总数")
        if not explicit and dp not in (None, 1):
            raise ValueError("全局记录不应声明多个数据分片")
        rank = integer(row.get("dp", 0), "dp")
        micro = integer(row.get("micro", 0), "micro")
        if rank >= (dp or 1) or (rank, micro) in shards[update]:
            raise ValueError(f"第 {line} 行分片号越界或同一更新的微批记录重复")
        ids = row.get("ids")
        if "ids" in row:
            if not isinstance(ids, list) or not all(type(x) is int or
                    (isinstance(x, str) and x.strip() and x.isprintable()) for x in ids):
                raise ValueError(f"第 {line} 行 ids 需要非空字符串或整数构成的数组")
        count = integer(row.get("count", len(ids) if ids is not None else None), "count")
        if ids is not None and len(ids) != count:
            raise ValueError(f"第 {line} 行样本计数与 ID 数量不一致")
        tokens = integer(row["effective_tokens"], "effective_tokens") if "effective_tokens" in row else None
        shards[update][rank, micro] = (ids, count, tokens, line)
    if not shards:
        raise ValueError("没有消费记录")
    result = {}
    for update, parts in shards.items():
        workers = Counter(rank for rank, _ in parts)
        complete = len(workers) == (dp or 1) and all(i < workers[w] for w, i in parts)
        if micro_count is not None:
            complete = complete and all(n == micro_count for n in workers.values())
        ordered = sorted(parts.items())
        counts = sum(item[1] for _, item in ordered)
        tokens = [item[2] for _, item in ordered]
        sequence = [(key, item[0]) for key, item in ordered]
        identities = None
        if all(ids is not None for _, ids in sequence):
            identities = Counter(x for _, ids in sequence for x in ids)
        result[update] = dict(complete=complete, count=counts, ids=identities, layout=sequence,
                              tokens=sum(tokens) if None not in tokens else None,
                              lines=[item[3] for _, item in ordered])
    return result


def total(records):
    parts = list(records)
    ids = None
    if all(row["ids"] is not None for row in parts):
        ids = Counter()
        for row in parts:
            ids.update(row["ids"])
    tokens = [row["tokens"] for row in parts]
    return dict(count=sum(row["count"] for row in parts), ids=ids,
                tokens=sum(tokens) if None not in tokens else None)


def describe(record):
    counts = record["ids"]
    return dict(samples=record["count"], effective_tokens=record["tokens"],
                unique_ids=len(counts) if counts is not None else None,
                repeated_occurrences=record["count"] - len(counts) if counts is not None else None)


def compare(a, b):
    ids_known = a["ids"] is not None and b["ids"] is not None
    token_delta = b["tokens"] - a["tokens"] if None not in (a["tokens"], b["tokens"]) else None
    out = dict(count_delta=b["count"] - a["count"], effective_delta=token_delta,
               identity_compared=ids_known, missing=None, extra=None)
    if ids_known:
        less, more = a["ids"] - b["ids"], b["ids"] - a["ids"]
        out.update(missing=sum(less.values()), extra=sum(more.values()),
                   missing_examples=less.most_common(5), extra_examples=more.most_common(5))
    return out


def analyze(args):
    if args.b is None and (args.dp_b is not None or args.micro_b is not None):
        raise ValueError("未提供第二份记录，不能使用 B 侧参数")
    a = read_updates(args.a, args.dp_a, args.micro_a, "a")
    b = read_updates(args.b, args.dp_b, args.micro_b, "b") if args.b else None
    steps = sorted(set(a) | set(b or {}))
    gaps = []
    if args.updates:
        lo, hi = args.updates
        if not 0 <= lo <= hi:
            raise ValueError("--updates 需要非负递增的起止编号")
        steps = [i for i in steps if lo <= i <= hi]
        if not steps:
            raise ValueError("指定范围内没有消费记录")
        edges = [lo - 1, *steps, hi + 1]
        gaps = [[x + 1, y - 1] for x, y in zip(edges, edges[1:]) if y > x + 1]
    rows, incomplete, changes, layout = [], [], [], []
    for step in steps:
        left, right = a.get(step), b.get(step) if b is not None else None
        row = dict(update=step, lines_a=left["lines"] if left else [])
        if b is not None:
            row["lines_b"] = right["lines"] if right else []
        if not left or not left["complete"] or (b is not None and (not right or not right["complete"])):
            row["status"] = "incomplete"
            incomplete.append(step)
        elif right is None:
            row.update(status="observed", **describe(left))
        else:
            row.update(compare(left, right))
            if row["count_delta"] or row["missing"] or row["extra"]:
                row["status"] = "changed"
            elif not row["identity_compared"]:
                row["status"] = "counts_only"
            elif not left["count"]:
                row["status"] = "empty"
            elif left["layout"] != right["layout"]:
                row["status"] = "redistributed"
                layout.append(step)
            else:
                row["status"] = "same"
            if row["status"] == "changed" or row["effective_delta"]:
                changes.append(step)
        rows.append(row)
    details, window = [], None
    if incomplete or gaps:
        details.append(f"记录不完整的更新 {incomplete[:12]}，缺失区间 {gaps[:12]}。整体统计不可用。")
    else:
        left = total(a[k] for k in steps)
        window = {"a": describe(left)}
        if b is not None:
            right = total(b[k] for k in steps)
            window.update(b=describe(right), comparison=compare(left, right))
        for name in ("a", "b"):
            if name in window:
                obs = window[name]
                repeated = obs["repeated_occurrences"]
                label = str(repeated) if repeated is not None else "未知"
                details.append(f"{name.upper()} 记录样本 {obs['samples']} 次，重复出现 {label} 次")
        if b is not None:
            diff = window["comparison"]
            if diff["identity_compared"]:
                details.append(f"整个区间按 ID 统计，B 相对 A 少 {diff['missing']} 次，多 {diff['extra']} 次")
            else:
                details.append("ID 记录不全，只能对照计数")
            if diff["effective_delta"] is not None:
                details.append(f"有效 token 总数变化 {diff['effective_delta']:+d}")
    if changes:
        details.append(f"样本次数或有效监督量首次可见差异在更新 {changes[0]}")
    if layout:
        details.append(f"样本及次数一致但分片、微批或顺序不同的更新 {layout[:12]}")
    details.append("重复出现和两侧计数差均为观测值，是否符合预期取决于采样策略和记录范围。")
    return dict(summary=f"{'两份记录对照' if b is not None else '单份记录统计'}，覆盖 {len(steps)} 个可见更新。",
                details=details, updates=rows, incomplete=incomplete, missing_ranges=gaps,
                first_changed=changes[0] if changes else None, layout_changes=layout, window=window)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path, nargs="?")
    parser.add_argument("--dp-a", type=int)
    parser.add_argument("--dp-b", type=int)
    parser.add_argument("--micro-a", type=int, help="A 每次更新、每个独立分片的预期微批数")
    parser.add_argument("--micro-b", type=int, help="B 每次更新、每个独立分片的预期微批数")
    parser.add_argument("--updates", type=int, nargs=2, metavar=("FIRST", "LAST"),
                        help="限定应连续记录的更新范围，包含首尾")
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
