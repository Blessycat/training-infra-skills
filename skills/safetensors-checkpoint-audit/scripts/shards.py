"""权重分片与索引核对。Offline analysis, Python 3.9+."""
import argparse
import json
from pathlib import Path
import sys
import math
import re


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
    metadata = data.pop("__metadata__", {})
    if not isinstance(metadata, dict) or not all(isinstance(v, str) for v in metadata.values()):
        raise ValueError("__metadata__ 需要字符串映射")
    return data, size - 8 - n


def inspect(path, expected, parsed=None):
    tensors, length = parsed if parsed is not None else header(path)
    if not tensors:
        raise ValueError("没有张量")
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


def allowed(path, root, blob_dir):
    actual = path.resolve()
    if actual.is_relative_to(root):
        return actual
    if blob_dir and actual.parent == blob_dir.resolve() and blob_dir.is_dir():
        return actual
    raise ValueError("文件指向目录外。可信 HF 缓存可明确指定 --blob-dir")


def analyze_files(paths, root, blob_dir, directory):
    errors, unknown, total, keys = [], [], 0, {}
    sets = set()
    for path in paths:
        match = re.fullmatch(r"(.*)-(\d+)-of-(\d+)\.safetensors", path.name)
        if match:
            sets.add((match[1], int(match[3])))
        actual = allowed(path, root, blob_dir)
        try:
            parsed = header(actual)
            failures, skipped, size = inspect(actual, set(parsed[0]), parsed)
        except (OSError, ValueError) as exc:
            errors.append(f"{path.name}　{exc}")
            continue
        total += size
        for name in parsed[0]:
            if name in keys:
                errors.append(f"{name} 同时出现在 {keys[name]} 和 {path.name}")
            keys[name] = path.name
        errors.extend(f"{path.name}　{msg}" for msg in failures)
        unknown.extend(f"{path.name}　{msg}" for msg in skipped)
    if sets and directory:
        if len(sets) != 1 or any(not re.fullmatch(r".*-\d+-of-\d+\.safetensors", p.name) for p in paths):
            raise ValueError("存在多个模型或杂项文件，请指定权重索引或单文件")
        _, count = next(iter(sets))
        ids = {int(p.name.rsplit("-", 3)[1]) for p in paths}
        if len(paths) != count or len(ids) != count or min(ids) != 1 or max(ids) != count:
            errors.append("文件名标记的分片序号缺失或重复")
    if len(paths) > 1 or sets:
        unknown.append("未使用索引，无法确认全模型的权重清单")
    return dict(summary=f"已读 {len(paths)} 个文件头，{len(keys)} 个张量，{total} 数据字节，"
                        f"{len(errors)} 项结构异常。未验证权重值。",
                mode="headers", issues=errors, unverified=unknown, details=errors + unknown,
                tensors=len(keys), shards=len(paths), tensor_bytes=total)


def analyze(args):
    entry = args.index
    blobs = getattr(args, "blob_dir", None)
    directory = entry.is_dir()
    root = entry.resolve() if directory else entry.absolute().parent.resolve()
    if directory:
        indices = sorted(root.glob("*.safetensors.index.json"))
        if len(indices) > 1:
            raise ValueError("目录中存在多个 safetensors 索引，请指定目标文件")
        if not indices:
            paths = sorted(p for p in root.glob("*.safetensors") if p.is_file() or p.is_symlink())
            if not paths:
                raise ValueError("未找到 Safetensors 文件或索引")
            if len(paths) > 1 and not all(re.fullmatch(r".*-\d+-of-\d+\.safetensors", p.name) for p in paths):
                raise ValueError("多个独立权重文件，请指定目标文件")
            return analyze_files(paths, root, blobs, True)
        entry = indices[0]
    if entry.suffix == ".safetensors":
        return analyze_files([entry], root, blobs, False)
    index = read_object(allowed(entry, root, blobs))
    mapping = index.get("weight_map")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("索引没有 weight_map")
    groups = {}
    for name, shard in mapping.items():
        if (not name or not isinstance(shard, str) or not shard.endswith(".safetensors")
                or "\\" in shard or Path(shard).is_absolute() or ".." in Path(shard).parts):
            raise ValueError("不支持的张量名或分片路径")
        groups.setdefault(shard, set()).add(name)
    errors, unknown, total = [], [], 0
    for name, names in sorted(groups.items()):
        path = allowed(root / name, root, blobs)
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
                mode="index", issues=errors, unverified=unknown, details=errors + unknown,
                tensors=len(mapping), shards=len(groups), tensor_bytes=total)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("index", type=Path, help="模型目录、*.safetensors 或 *.safetensors.index.json")
    parser.add_argument("--blob-dir", type=Path, help="允许可信缓存解析到这个 blobs 目录的直接子文件")
    parser.add_argument("--json", action="store_true", help="输出结构化结果")
    args = parser.parse_args()
    try:
        result = analyze(args)
        result["schema"] = "safetensors-checkpoint-audit/v1"
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        else:
            print(result["summary"])
            for note in result.get("details", []):
                print(f"- {note}")
    except (ValueError, OSError, OverflowError, RuntimeError) as exc:
        print(f"输入无法使用　{exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
