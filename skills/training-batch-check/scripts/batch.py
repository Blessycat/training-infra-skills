"""训练批次校验。Offline analysis, Python 3.9+."""
import argparse
import json
import math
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


def scan(array):
    """Summarize structure without exporting input values."""
    shape = []
    leaves = []
    uneven = False

    def walk(value, depth):
        nonlocal uneven
        width = len(value) if isinstance(value, list) else None
        if depth == len(shape):
            shape.append(width)
        elif shape[depth] != width:
            uneven = True
        if isinstance(value, list):
            for item in value:
                walk(item, depth + 1)
        elif isinstance(value, dict):
            raise ValueError("字段中含对象。请先选择按批排列的数组")
        else:
            leaves.append(value)

    walk(array, 0)
    return None if uneven else [i for i in shape if i is not None], leaves


def same_structure(left, right):
    if not isinstance(left, list) or not isinstance(right, list):
        return not isinstance(left, list) and not isinstance(right, list)
    return len(left) == len(right) and all(same_structure(a, b) for a, b in zip(left, right))


def bad(value):
    return value is None or (isinstance(value, float) and not math.isfinite(value))


def inspect(row, line, args, last):
    issues, shapes, counts = [], {}, {}
    fields = [*args.field, *[k for k in (args.target, args.mask) if k is not None]]
    size, active = None, None
    flat = {}
    for key in fields:
        values = row.get(key)
        if not isinstance(values, list):
            issues.append(dict(field=key, reason="missing_or_not_array"))
            continue
        if key == args.field[0]:
            size = len(values)
            if not size:
                issues.append(dict(field=key, reason="empty_batch"))
            if args.batch_size is not None and size != args.batch_size and not (
                    last and args.allow_short_last and 0 < size < args.batch_size):
                issues.append(dict(field=key, reason="unexpected_batch_size"))
        elif size is not None and len(values) != size:
            issues.append(dict(field=key, reason="batch_axis"))
        shape, elements = scan(values)
        shapes[key] = shape
        counts[key] = len(elements)
        flat[key] = elements
        if shape is None and not args.allow_ragged:
            issues.append(dict(field=key, reason="ragged"))
        if values and not elements:
            issues.append(dict(field=key, reason="empty_field"))
        missing = sum(v is None for v in elements)
        nonfinite = sum(isinstance(v, float) and not math.isfinite(v) for v in elements)
        if missing:
            issues.append(dict(field=key, reason="null", count=missing))
        if nonfinite:
            issues.append(dict(field=key, reason="nonfinite", count=nonfinite))
    if args.target in flat:
        target = flat[args.target]
        mask = flat.get(args.mask)
        compatible = True
        if args.mask is not None:
            if mask is None or not same_structure(row[args.mask], row[args.target]):
                issues.append(dict(field=args.mask, reason="mask_shape"))
                compatible = False
            elif any(v not in (0, 1) for v in mask):
                issues.append(dict(field=args.mask, reason="nonbinary_mask"))
                compatible = False
        if compatible and size and len(row[args.target]) == size and not any(bad(v) for v in target):
            active = sum((args.ignore_index is None or v != args.ignore_index)
                         and (mask is None or bool(mask[i])) for i, v in enumerate(target))
            if not active:
                issues.append(dict(field=args.target, reason="no_active_targets"))
    return dict(line=line, batch_size=size, shapes=shapes, elements=counts, active_targets=active, issues=issues)


def analyze(args):
    fields = [*args.field, *[k for k in (args.target, args.mask) if k is not None]]
    if len(set(fields)) != len(fields) or any(not k.strip() for k in fields):
        raise ValueError("字段名必须非空且角色互不重复")
    if (args.mask is not None or args.ignore_index is not None) and not args.target:
        raise ValueError("使用损失掩码或忽略值需要 --target")
    if args.batch_size is not None and args.batch_size < 1:
        raise ValueError("--batch-size 必须为正数")
    if args.allow_short_last and args.batch_size is None:
        raise ValueError("--allow-short-last 需要 --batch-size")
    previous, results = None, []
    for item in records(args.input):
        if previous is not None:
            results.append(inspect(previous[1], previous[0], args, False))
        previous = item
    if previous is None:
        raise ValueError("没有批次记录")
    results.append(inspect(previous[1], previous[0], args, True))
    problems = [r for r in results if r["issues"]]
    details = [f"第 {r['line']} 行　" + "，".join(x["field"] + " " + x["reason"] for x in r["issues"])
               for r in problems[:12]]
    if not problems:
        details.append("所选字段通过结构检查，样本身份和业务标签含义仍需另行核对。")
    return dict(summary=f"检查 {len(results)} 个批次，{len(problems)} 个批次需复核。",
                details=details, affected=len(problems), batches=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("input", type=Path)
    parser.add_argument("--field", action="append", required=True, help="输入字段，可重复指定")
    parser.add_argument("--target", help="可选的监督目标字段")
    parser.add_argument("--mask", help="与目标同形状，1 为参与损失，0 为忽略")
    parser.add_argument("--ignore-index", type=int, help="由损失函数声明的标签忽略值")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--allow-short-last", action="store_true")
    parser.add_argument("--allow-ragged", action="store_true")
    parser.add_argument("--json", action="store_true", help="输出结构化结果")
    args = parser.parse_args()
    try:
        result = analyze(args)
        result["schema"] = "training-batch-check/v1"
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
