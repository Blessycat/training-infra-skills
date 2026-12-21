"""Read the filesystem DCP index as data. Never import or construct a pickle target."""
from collections import defaultdict
from io import BytesIO
from pathlib import Path
import pickletools


class Record:
    def __init__(self, name, args):
        self.name = name
        self.args = args
        self.fields = {}


class Symbol:
    def __init__(self, module, name):
        self.module, self.name = module, name


def metadata(data):
    """A small stack reader for ordinary protocol 2-5 metadata, with inert class markers."""
    values, memo, marks = [], {}, []

    def take():
        offset = marks.pop()
        tail = values[offset:]
        del values[offset:]
        return tail

    def pairs(items):
        if len(items) % 2:
            raise ValueError("DCP metadata has an unpaired key")
        return zip(items[::2], items[1::2])

    for code, arg, pos in pickletools.genops(data):
        op = code.name
        if op in {"PROTO", "FRAME"}:
            continue
        if op == "MARK":
            marks.append(len(values))
        elif op in {"BINUNICODE", "SHORT_BINUNICODE", "BINUNICODE8", "SHORT_BINBYTES", "BINBYTES", "BININT",
                    "BININT1", "BININT2", "LONG1", "LONG4", "BINFLOAT", "NONE"}:
            values.append(arg)
        elif op in {"NEWTRUE", "NEWFALSE"}:
            values.append(op == "NEWTRUE")
        elif op == "EMPTY_DICT":
            values.append({})
        elif op == "EMPTY_LIST":
            values.append([])
        elif op == "EMPTY_TUPLE":
            values.append(())
        elif op == "TUPLE":
            values.append(tuple(take()))
        elif op in {"TUPLE1", "TUPLE2", "TUPLE3"}:
            n = int(op[-1])
            items = values[-n:]
            del values[-n:]
            values.append(tuple(items))
        elif op == "APPENDS":
            items = take()
            values[-1].extend(items)
        elif op == "APPEND":
            obj = values.pop()
            values[-1].append(obj)
        elif op == "SETITEM":
            value, key = values.pop(), values.pop()
            values[-1][key] = value
        elif op == "SETITEMS":
            items = take()
            values[-1].update(pairs(items))
        elif op == "MEMOIZE":
            memo[len(memo)] = values[-1]
        elif op in {"BINPUT", "LONG_BINPUT"}:
            memo[arg] = values[-1]
        elif op in {"BINGET", "LONG_BINGET"}:
            values.append(memo[arg])
        elif op == "GLOBAL":
            values.append(Symbol(*arg.split(" ", 1)))
        elif op == "STACK_GLOBAL":
            name, module = values.pop(), values.pop()
            values.append(Symbol(module, name))
        elif op in {"REDUCE", "NEWOBJ"}:
            args, cls = values.pop(), values.pop()
            if not isinstance(cls, Symbol) or not isinstance(args, tuple):
                raise ValueError("Unsupported DCP object marker")
            # This stores the name and arguments only. It never calls cls or resolves the symbol.
            values.append(Record(cls.name, args))
        elif op == "BUILD":
            fields = values.pop()
            if not isinstance(values[-1], Record):
                raise ValueError("Invalid DCP object fields")
            values[-1].fields = fields
        elif op == "STOP":
            if len(values) != 1 or marks or pos != len(data) - 1:
                raise ValueError("Invalid DCP metadata boundary")
            root = values[0]
            if not isinstance(root, Record) or root.name != "Metadata":
                raise ValueError("Expected a DCP Metadata index")
            return root.fields
        else:
            raise ValueError(f"Unsupported DCP metadata opcode {op}")
    raise ValueError("Missing DCP metadata")


def dimensions(value):
    if value is None:
        return None
    if isinstance(value, Record) and value.name == "Size":
        value = value.args[0]
    if not isinstance(value, (list, tuple)) or not all(type(v) is int and v >= 0 for v in value):
        raise ValueError("DCP chunk dimensions are invalid")
    return tuple(value)


def inventory(root):
    """Cross-check the planned chunks, offsets and actual shard lengths before reading any tensors."""
    root = Path(root).resolve()
    index = root / ".metadata"
    if index.is_symlink() or index.stat().st_size > 256 * 2**20:
        raise ValueError("DCP index must be a local file up to 256 MiB")
    try:
        tree = metadata(index.read_bytes())
        storage, state = tree["storage_data"], tree["state_dict_metadata"]
        if not storage or not state:
            raise ValueError("Empty DCP checkpoint")
        chunks, sizes, spans = {}, {}, defaultdict(list)
        for name, obj in state.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Invalid state key")
            if obj.name == "BytesStorageMetadata":
                sizes[name, None] = None
            elif obj.name == "TensorStorageMetadata":
                for region in obj.fields["chunks"]:
                    key = (name, dimensions(region.fields["offsets"]))
                    if key in sizes:
                        raise ValueError("Repeated tensor chunk")
                    sizes[key] = dimensions(region.fields["sizes"])
            else:
                raise ValueError("Unsupported DCP storage type")
        for tag, item in storage.items():
            name = tag.fields["fqn"]
            offset = dimensions(tag.fields.get("offset"))
            key = name, offset
            if key in chunks or key not in sizes:
                raise ValueError(f"Unexpected or duplicate chunk for {name}")
            info = item.fields
            path = Path(info["relative_path"])
            if path.is_absolute() or len(path.parts) != 1 or path.suffix != ".distcp" or "\\" in str(path):
                raise ValueError("DCP shard must be a direct .distcp file")
            source = root / path
            if not source.is_file() or source.is_symlink():
                raise ValueError(f"Missing or linked DCP shard {path.name}")
            if info.get("transform_descriptors"):
                raise ValueError("Transformed DCP requires its matching storage reader")
            start, length = info["offset"], info["length"]
            if (type(start) is not int or type(length) is not int or start < 0 or length <= 0
                    or start + length > source.stat().st_size):
                raise ValueError(f"Truncated or invalid DCP shard {path.name}")
            spans[source].append((start, start+length))
            chunks[key] = source, start, length, sizes[key]
        if chunks.keys() != sizes.keys():
            raise ValueError("Missing DCP tensor or metadata chunks")
        for intervals in spans.values():
            intervals.sort()
            if any(left[1] > right[0] for left, right in zip(intervals, intervals[1:])):
                raise ValueError("Overlapping DCP archive entries")
        return chunks
    except (AttributeError, KeyError, IndexError, TypeError) as exc:
        raise ValueError("Unsupported or incomplete DCP metadata") from exc


def read(root, load, limit):
    plan = inventory(root)
    for (name, offset), (source, start, length, shape) in plan.items():
        if length > limit:
            raise ValueError(f"{source.name} 单条记录超过读取上限，核实可用 CPU 内存后调整 --max-entry-mib")
        with source.open("rb") as stream:
            stream.seek(start)
            item = BytesIO(stream.read(length))
        value = load(item)
        if shape is not None and (not hasattr(value, "shape") or tuple(value.shape) != shape):
            raise ValueError(f"{name} 实际形状与 DCP 元数据不一致")
        yield name, offset, value
        del value, item
