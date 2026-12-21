"""Deterministic, typed digests for dense tensors and ordinary state dictionaries."""
import hashlib
import struct


def digest(value):
    h = hashlib.sha256()

    def feed(tag, data=b""):
        h.update(tag)
        h.update(len(data).to_bytes(8, "big"))
        h.update(data)

    def visit(x):
        if x is None:
            feed(b"N")
        elif type(x) is bool:
            feed(b"B", bytes([x]))
        elif type(x) is int:
            feed(b"I", str(x).encode())
        elif type(x) is float:
            feed(b"F", struct.pack("!d", x))
        elif isinstance(x, str):
            feed(b"S", x.encode("utf-8"))
        elif isinstance(x, (bytes, bytearray)):
            feed(b"Y", x)
        elif isinstance(x, (tuple, list)):
            feed(b"L" if isinstance(x, list) else b"T", str(len(x)).encode())
            for item in x:
                visit(item)
        elif isinstance(x, dict):
            if any(type(k) not in (int, str, float, bool, tuple) for k in x):
                raise ValueError("Unsupported dictionary key type")
            feed(b"D", str(len(x)).encode())
            for key in sorted(x, key=digest):
                visit(key)
                visit(x[key])
        else:
            import torch
            if isinstance(x, (torch.dtype, torch.device)):
                feed(b"A", str(x).encode())
                return
            if not isinstance(x, torch.Tensor) or x.layout != torch.strided or x.is_meta or x.is_quantized:
                raise ValueError(f"Unsupported state object {type(x).__name__}")
            if hasattr(x, "placements") or hasattr(x, "to_local"):
                raise ValueError("Compare explicitly materialized tensors or a single matching local shard")
            t = x.detach().resolve_conj().resolve_neg()
            feed(b"X", str(t.dtype).encode())
            visit(tuple(t.shape))
            # No float conversion: preserve negative zero, integer ids, BF16 bits and NaN payloads.
            raw = t.contiguous().reshape(-1).view(torch.uint8)
            h.update(raw.numel().to_bytes(8, "big"))
            for chunk in raw.split(16*1024*1024):
                h.update(memoryview(chunk.cpu().numpy()))
    visit(value)
    return h.hexdigest()
