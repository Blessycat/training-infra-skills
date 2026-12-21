"""打包样本与标签检查。Offline analysis, Python 3.9+."""
import argparse
import json
from pathlib import Path
import sys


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


def vector(row, key):
    data = row.get(key)
    if not isinstance(data, list) or not all(type(x) is int for x in data):
        raise ValueError(f"{key} 需要整数数组")
    return data


def inspect(r, line, args):
    tokens, labels = vector(r, "input_ids"), vector(r, "labels")
    offsets = vector(r, "cu_seqlens")
    if (len(offsets) < 2 or offsets[0] != 0 or offsets[-1] > len(tokens) or len(labels) != len(tokens)
            or any(i >= j for i, j in zip(offsets, offsets[1:]))):
        raise ValueError(f"第 {line} 行长度或边界无效")
    pos = vector(r, "position_ids") if args.reset_positions else None
    if pos is not None and len(pos) != len(tokens):
        raise ValueError("position_ids 长度与输入不一致")
    findings, count = [], 0
    for start, end in zip(offsets, offsets[1:]):
        for i in range(start, end):
            if pos is not None and pos[i] != i - start:
                findings.append([i, "position"])
            if labels[i] == args.ignore:
                continue
            shifted = args.labels == "shifted"
            if (shifted and i == end - 1) or (not shifted and i == start):
                if shifted or i != 0:
                    findings.append([i, "document_boundary"])
                continue
            count += 1
            if labels[i] != tokens[i + int(shifted)]:
                findings.append([i, "target"])
    for i in range(offsets[-1], len(labels)):
        if labels[i] != args.ignore:
            findings.append([i, "padding"])
    if count == 0:
        findings.append([None, "no_supervision"])
    return dict(line=line, targets=count, issue_count=len(findings), examples=findings[:12])


def analyze(args):
    results = [inspect(r, line, args) for line, r in records(args.input)]
    if not results:
        raise ValueError("空输入")
    bad = [r for r in results if r["issue_count"]]
    return dict(summary=f"抽检 {len(results)} 个包，{len(bad)} 个含可疑标签或位置。",
                details=[f"第 {r['line']} 行，位置及问题 {r['examples']}" for r in bad[:12]],
                affected=len(bad), packs=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("input", type=Path)
    parser.add_argument("--labels", choices=["shifted", "unshifted"], required=True)
    parser.add_argument("--reset-positions", action="store_true")
    parser.add_argument("--ignore", type=int, default=-100)
    parser.add_argument("--json", action="store_true", help="输出结构化结果")
    args = parser.parse_args()
    try:
        result = analyze(args)
        result["schema"] = "training-packing-check/v1"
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
