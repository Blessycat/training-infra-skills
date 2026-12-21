"""Read ordinary Python data containers. Never dispatch a pickle object constructor."""
import gzip
from io import BytesIO
import json
import pickle
import pickletools
import struct


def unique(pairs):
    dest = {}
    for key, value in pairs:
        if key in dest:
            raise ValueError("JSON 中存在重复键")
        dest[key] = value
    return dest


class Plain(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError("不加载全局对象")

    def persistent_load(self, pid):
        raise ValueError("不加载外部引用")


ALLOWED = set("""
PROTO FRAME STOP MARK POP POP_MARK DUP NONE NEWTRUE NEWFALSE INT BININT BININT1 BININT2 LONG LONG1 LONG4
FLOAT BINFLOAT STRING BINSTRING SHORT_BINSTRING UNICODE BINUNICODE BINUNICODE8 SHORT_BINUNICODE
BINBYTES BINBYTES8 SHORT_BINBYTES BYTEARRAY8 EMPTY_LIST LIST APPEND APPENDS EMPTY_TUPLE TUPLE
TUPLE1 TUPLE2 TUPLE3 EMPTY_DICT DICT SETITEM SETITEMS EMPTY_SET ADDITEMS FROZENSET
GET BINGET LONG_BINGET PUT BINPUT LONG_BINPUT MEMOIZE
""".split())


def read(path, max_mib=1024):
    if not 1 <= max_mib <= 16384:
        raise ValueError("单文件读取上限需在 1 至 16384 MiB 内")
    limit = max_mib * 2**20
    with (gzip.open if path.suffix.lower() == ".gz" else open)(path, "rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"{path} 超过 {max_mib} MiB 解压后读取上限")
    if raw.lstrip(b"\xef\xbb\xbf \r\n\t").startswith((b"{", b"[")):
        return json.loads(raw.decode("utf-8-sig"), object_pairs_hook=unique)
    try:
        # Inspect the full opcode stream before decoding. Reject extension, global,
        # reduction, object construction, external buffer and persistent opcodes.
        last = -1
        for op, arg, last in pickletools.genops(raw):
            if op.name not in ALLOWED:
                raise ValueError(f"拒绝非纯数据 pickle 指令 {op.name}")
            if op.name in {"BINPUT", "LONG_BINPUT", "PUT"} and not 0 <= arg <= min(len(raw), 20_000_000):
                raise ValueError("pickle 索引超限")
        if last != len(raw) - 1:
            raise ValueError("只支持完整的单个纯数据对象")
        return Plain(BytesIO(raw)).load()
    except (pickle.UnpicklingError, EOFError, TypeError, IndexError, KeyError, struct.error) as exc:
        raise ValueError("无法读取纯数据快照") from exc
