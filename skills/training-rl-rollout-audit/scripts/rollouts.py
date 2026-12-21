"""异步 RL 轨迹消费核对。Offline analysis, Python 3.9+."""
import argparse
import json
from pathlib import Path
import sys
from collections import defaultdict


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


def analyze(args):
    integer(args.max_lag, "max-lag")
    integer(args.group_size, "group-size", 1)
    integer(args.max_uses, "max-uses", 1)
    made, used, groups = {}, defaultdict(list), defaultdict(list)
    for line, row in records(args.events):
        key = label(row, "id")
        action = label(row, "event")
        if action == "produce":
            if key in made:
                raise ValueError(f"生产事件 ID 不唯一，第 {line} 行")
            policy = integer(row.get("policy"), "policy")
            made[key] = policy
            groups[label(row, "group")].append(key)
        elif action == "consume":
            used[key].append((line, integer(row.get("learner"), "learner"), integer(row.get("update"), "update")))
        else:
            raise ValueError(f"未知事件，第 {line} 行")
    if not made and not used:
        raise ValueError("没有事件")
    violations = []
    for key, events in used.items():
        if len(events) > args.max_uses:
            violations.append(dict(id=key, kind="overuse", count=len(events)))
        if key not in made:
            continue
        for line, version, step in events:
            lag = version - made[key]
            if lag < 0 or lag > args.max_lag:
                violations.append(dict(id=key, kind="version", lag=lag, line=line, update=step))
    unpaired = sorted(used.keys() - made.keys())
    waiting = sorted(made.keys() - used.keys())
    uneven = {k: len(v) for k, v in groups.items() if len(v) != args.group_size}
    if args.closed:
        violations.extend(dict(kind="unconsumed", id=k) for k in waiting)
        violations.extend(dict(kind="group_size", group=k, count=n) for k, n in uneven.items())
    details = [f"缺生产记录 {unpaired[:10]}，待消费 {waiting[:10]}，组大小待核实 {list(uneven)[:10]}"]
    details += [str(item) for item in violations[:10]]
    return dict(summary=f"生产 {len(made)} 条，消费 {sum(map(len, used.values()))} 次，"
                        f"{len(violations)} 项违反当前约定，{len(unpaired)} 条缺生产记录。",
                details=details, violations=violations, missing_producers=unpaired, pending=waiting, groups=uneven)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("events", type=Path)
    parser.add_argument("--group-size", type=int, required=True)
    parser.add_argument("--max-lag", type=int, required=True)
    parser.add_argument("--max-uses", type=int, required=True)
    parser.add_argument("--closed", action="store_true")
    parser.add_argument("--json", action="store_true", help="输出结构化结果")
    args = parser.parse_args()
    try:
        result = analyze(args)
        result["schema"] = "training-rl-rollout-audit/v1"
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
