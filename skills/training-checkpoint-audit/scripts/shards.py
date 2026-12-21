"""权重分片与索引核对。Offline analysis, Python 3.9+."""
import argparse
import json
from pathlib import Path
import sys
import math


def unique(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"字段重复 {key!r}")
        data[key] = value
    return data


def read_object(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)
    if not isinstance(data, dict):
        raise ValueError("需要 JSON 对象")
    return data


def integer(value, field, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} 必须是大于等于 {minimum} 的整数")
    return value


SIZES = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
         "F16": 2, "BF16": 2, "I16": 2, "U16": 2, "I32": 4, "U32": 4,
         "F32": 4, "F64": 8, "I64": 8, "U64": 8}


def header(path):
    size = path.stat().st_size
    with path.open("rb") as stream:
        prefix = stream.read(8)
        n = int.from_bytes(prefix, "little")
        if len(prefix) < 8 or not 2 <= n <= min(100_000_000, size - 8):
            raise ValueError("头部长度无效或文件截断")
        raw = stream.read(n)
    if not raw.startswith(b"{"):
        raise ValueError("头部必须以对象起始")
    data = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    if not isinstance(data, dict):
        raise ValueError("头部结构错误")
    data.pop("__metadata__", None)
    return data, size - 8 - n


def inspect(path, expected):
    tensors, length = header(path)
    errors, unknown, spans = [], [], []
    for name in sorted(expected - tensors.keys()):
        errors.append(f"索引中的 {name} 不在文件头")
    for name in sorted(tensors.keys() - expected):
        errors.append(f"文件头的 {name} 未登记在该分片")
    for name, info in tensors.items():
        if not isinstance(info, dict) or not isinstance(info.get("dtype"), str):
            raise ValueError(f"{name} 张量信息缺失")
        shape, offsets = info.get("shape"), info.get("data_offsets")
        if not isinstance(shape, list) or not isinstance(offsets, list) or len(offsets) != 2:
            raise ValueError(f"{name} 形状或偏移无效")
        start, stop = (integer(x, "offset") for x in offsets)
        elements = math.prod(integer(x, "shape") for x in shape)
        width = SIZES.get(info["dtype"])
        if width is None:
            unknown.append(f"{name} 的 dtype 未覆盖")
        elif elements * width != stop - start:
            errors.append(f"{name} 字节数与形状不符")
        spans.append((start, stop, name))
    end = 0
    for start, stop, name in sorted(spans):
        if start != end or stop < start or stop > length:
            errors.append(f"{name} 偏移不连续、重叠或超出数据区")
        end = stop
    if end != length:
        errors.append("数据区总长度不一致")
    return errors, unknown, length


def analyze(args):
    index = read_object(args.index)
    mapping = index.get("weight_map")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("索引没有 weight_map")
    groups = {}
    for name, shard in mapping.items():
        if (not name or not isinstance(shard, str) or not shard.endswith(".safetensors")
                or "\\" in shard or Path(shard).is_absolute() or ".." in Path(shard).parts):
            raise ValueError("不支持的张量名或分片路径")
        groups.setdefault(shard, set()).add(name)
    root = args.index.resolve().parent
    errors, unknown, total = [], [], 0
    for name, names in sorted(groups.items()):
        path = (root / name).resolve()
        path.relative_to(root)
        if not path.is_file():
            errors.append(f"缺少分片 {name}")
            continue
        try:
            failures, skipped, size = inspect(path, names)
        except ValueError as exc:
            errors.append(f"{name}　{exc}")
            continue
        errors.extend(f"{name}　{e}" for e in failures)
        unknown.extend(f"{name}　{e}" for e in skipped)
        total += size
    meta = index.get("metadata", {})
    if not isinstance(meta, dict):
        raise ValueError("metadata 应为对象")
    if not errors and "total_size" in meta and integer(meta["total_size"], "total_size") != total:
        errors.append("索引 total_size 与分片数据区总字节数不符")
    return dict(summary=f"{len(groups)} 个分片，{len(mapping)} 个张量，{len(errors)} 项结构异常，"
                        f"{len(unknown)} 项未核实。未验证权重值。",
                issues=errors, unverified=unknown, details=errors + unknown, tensors=len(mapping), shards=len(groups))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("index", type=Path)
    parser.add_argument("--json", action="store_true", help="输出结构化结果")
    args = parser.parse_args()
    try:
        result = analyze(args)
        result["schema"] = "training-checkpoint-audit/v1"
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
