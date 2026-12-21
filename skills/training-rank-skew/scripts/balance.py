"""MoE 专家与设备负载核对。Offline analysis, Python 3.9+."""
import argparse
import json
from pathlib import Path
import sys
import csv
from collections import defaultdict


def ratio(xs):
    return max(xs) * len(xs) / sum(xs) if sum(xs) else None


def table(stream, **opts):
    reader = csv.DictReader(stream, strict=True, **opts)
    fields = reader.fieldnames or []
    if not fields or len(fields) != len(set(fields)) or any(not x.strip() for x in fields):
        raise ValueError("缺少表头、列名为空或重复")
    for row in reader:
        if None in row or None in row.values():
            raise ValueError(f"第 {reader.line_num} 行列数与表头不一致")
        yield reader.line_num, row


def analyze(args):
    if not 1 <= args.ep <= args.experts <= 1000000:
        raise ValueError("核实 EP 和专家数量")
    if (args.tokens is None) != (args.top_k is None):
        raise ValueError("tokens 和 top-k 需要一起给出")
    if args.tokens is not None and (args.tokens < 1 or not 1 <= args.top_k <= args.experts):
        raise ValueError("无效的 token 数或 top-k")
    batches = defaultdict(dict)
    dropped_unknown = set()
    with args.csv.open(encoding="utf-8-sig", newline="") as stream:
        for _, r in table(stream):
            fields = ("step", "layer", "expert", "ep_rank", "routed")
            if not all((r.get(k) or "").isdecimal() for k in fields) or not r.get("group"):
                raise ValueError("缺少分组或非负计数")
            step, layer, expert, rank, routed = (int(r[k]) for k in fields)
            dropped = int(r["dropped"]) if r.get("dropped") else None
            if dropped is None:
                dropped_unknown.add((step, layer, r["group"]))
            if r.get("experts") and int(r["experts"]) != args.experts or r.get("ep") and int(r["ep"]) != args.ep:
                raise ValueError("采集记录的专家数与 EP 规模不匹配")
            bucket = batches[step, layer, r["group"]]
            if expert >= args.experts or rank >= args.ep or (dropped is not None and not 0 <= dropped <= routed) or expert in bucket:
                raise ValueError("专家重复、越界或丢弃量大于分配量")
            bucket[expert] = (rank, routed, dropped)
    if not batches:
        raise ValueError("没有专家计数")
    results, details = [], []
    for key, items in sorted(batches.items()):
        if len(items) != args.experts or len({t[0] for t in items.values()}) != args.ep:
            raise ValueError(f"组 {key} 专家或 Rank 不全，零负载也需记录")
        loads = [0] * args.ep
        routed = [items[i][1] for i in range(args.experts)]
        attempted = [0] * args.ep
        for rank, n, lost in items.values():
            attempted[rank] += n
            loads[rank] += n - (lost or 0)
        total = sum(routed)
        if args.tokens is not None and total != args.tokens * args.top_k:
            raise ValueError(f"组 {key} 的 token × top-k 与路由总数不符")
        measured = key not in dropped_unknown
        loss = total - sum(loads) if measured else None
        peak = max(routed)
        hot = [i for i, n in enumerate(routed) if n == peak] if total else []
        results.append(dict(step=key[0], layer=key[1], group=key[2], routed=total, dropped=loss,
                            drop_fraction=loss / total if total and measured else None, expert_max_mean=ratio(routed),
                            routed_by_rank=attempted, rank_max_mean=ratio(loads) if measured else None,
                            accepted_by_rank=loads if measured else None, hot_experts=hot))
        details.append(f"{key}　专家峰均比 {ratio(routed)}，接收峰均比 {ratio(loads) if measured else '未知'}，丢弃 {loss if measured else '未知'}/{total}")
    return dict(summary=f"独立核算了 {len(results)} 个更新、层、组组合。", details=details[:20], groups=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--experts", required=True, type=int)
    parser.add_argument("--ep", required=True, type=int)
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--json", action="store_true", help="输出结构化结果")
    args = parser.parse_args()
    try:
        result = analyze(args)
        result["schema"] = "training-rank-skew/experts/v1"
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        else:
            print(result["summary"])
            for note in result.get("details", []):
                print(f"- {note}")
    except (ValueError, OSError, OverflowError, RecursionError, csv.Error) as exc:
        print(f"输入无法使用　{exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
