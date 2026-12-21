"""前向、反向与更新数值比对。Offline analysis, Python 3.9+."""
import argparse
import json
from pathlib import Path
import sys
import math
from itertools import zip_longest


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


def label(row, field):
    value = row.get(field)
    if not isinstance(value, str) or not value.strip() or not value.isprintable():
        raise ValueError(f"{field} 需要非空标识")
    return value


def stream(path):
    seen = set()
    for n, row in records(path):
        key = tuple(integer(row.get(k), k) for k in ("step", "micro", "rank", "call"))
        key += tuple(label(row, k) for k in ("phase", "module", "slot"))
        if row["phase"] not in ("forward", "backward", "update") or key in seen:
            raise ValueError(f"第 {n} 行阶段无效或调用键重复")
        seen.add(key)
        signature = (label(row, "input_id"), label(row, "dtype"), row.get("shape"))
        shape, values = signature[-1], row.get("values")
        if not isinstance(shape, list) or not isinstance(values, list) or not values:
            raise ValueError(f"第 {n} 行缺少形状或非空张量切片")
        if math.prod(integer(d, "shape", 1) for d in shape) != len(values):
            raise ValueError(f"第 {n} 行切片长度不符")
        full = row.get("tensor_shape", shape)
        if not isinstance(full, list) or math.prod(integer(d, "tensor_shape", 1) for d in full) < len(values):
            raise ValueError(f"第 {n} 行原始形状无效")
        signature += (full, row.get("sampling"))
        values = [float(v) if v in ("nan", "inf", "-inf") else v for v in values]
        if any(type(v) not in (float, int) for v in values):
            raise ValueError(f"第 {n} 行 values 需要数值")
        yield n, key, signature, values


def analyze(args):
    if not all(math.isfinite(x) and x >= 0 for x in (args.atol, args.rtol)):
        raise ValueError("容差须有限且非负")
    last, issue, matched = None, None, 0
    for a, b in zip_longest(stream(args.reference), stream(args.candidate)):
        lines = [a[0] if a else None, b[0] if b else None]
        if not a or not b or a[1] != b[1] or a[2] != b[2]:
            issue = dict(kind="alignment", lines=lines, left=a[1] if a else None, right=b[1] if b else None)
            break
        for index, (x, y) in enumerate(zip(a[3], b[3])):
            if not math.isfinite(x) or not math.isfinite(y):
                issue = dict(kind="nonfinite", lines=lines, key=a[1], element=index)
                break
            error, tolerance = abs(x - y), args.atol + args.rtol * abs(x)
            if not math.isfinite(error) or not math.isfinite(tolerance):
                raise ValueError("误差或容差超出可计算范围")
            if error > tolerance:
                issue = dict(kind="difference", lines=lines, key=a[1], element=index,
                             abs_error=error, bound=tolerance)
                break
        if issue:
            break
        matched += 1
        last = dict(key=a[1], lines=lines)
    if not matched and not issue:
        raise ValueError("没有数值记录")
    details = []
    if last:
        details.append(f"上一处一致记录在两侧第 {last['lines']} 行")
    if issue and issue["kind"] != "alignment":
        key = issue["key"]
        details.append(f"{key[4]}　{key[5]}　{key[6]}　元素 {issue['element']}，行号 {issue['lines']}")
    message = {"alignment": "调用、输入、形状或精度无法配对", "difference": "出现超出容差的元素",
               "nonfinite": "出现非有限值"}
    status = message[issue["kind"]] if issue else "给定切片均在容差内"
    return dict(summary=f"连续一致 {matched} 处。{status}。", details=details, matched=matched,
                last_match=last, first_issue=issue)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--atol", type=float, required=True)
    parser.add_argument("--rtol", type=float, required=True)
    parser.add_argument("--json", action="store_true", help="输出结构化结果")
    args = parser.parse_args()
    try:
        result = analyze(args)
        result["schema"] = "training-numerics-debug/tensors/v1"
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
