"""Opt-in, bounded eager PyTorch hooks. Only write after a successful diagnostic region."""
from collections import Counter
from contextlib import contextmanager
import json
import math
from pathlib import Path

from state_digest import digest


def leaves(x, prefix="out"):
    import torch

    if isinstance(x, torch.Tensor):
        yield prefix, x
    elif isinstance(x, (tuple, list)):
        for i, item in enumerate(x):
            yield from leaves(item, f"{prefix}.{i}")
    elif isinstance(x, dict):
        for key in sorted(x, key=str):
            yield from leaves(x[key], f"{prefix}.{key}")


def sample(x, limit):
    import torch

    if not x.is_floating_point() or x.numel() == 0:
        return None
    if x.layout != torch.strided or x.is_meta or hasattr(x, "to_local"):
        raise ValueError("Select dense, materialized local tensors")
    flat = x.detach().reshape(-1)
    length = min(limit, flat.numel())
    # Equally spaced indices include both endpoints for length > 1.
    if length == flat.numel():
        values = flat
    else:
        idx = torch.arange(length, device=flat.device, dtype=torch.long)
        values = flat.index_select(0, idx * (flat.numel()-1) // max(1, length-1))
    return values.to(dtype=torch.float64, device="cpu").clone()


@contextmanager
def capture(model, batch, path, *, modules, step, rank=None, micro=0,
            max_values=32, max_records=2000, updates=True):
    """Wrap one forward/backward/optimizer step. A failed step produces no complete record."""
    import torch

    output = Path(path)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    if not 1 <= max_values <= 4096 or not 1 <= max_records <= 100000:
        raise ValueError("Select a bounded number of records and values")
    if rank is None:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            rank = torch.distributed.get_rank()
        else:
            rank = 0
    if any(type(v) is not int or v < 0 for v in (step, rank, micro)):
        raise ValueError("step, rank and micro must be non-negative integers")
    available = dict(model.named_modules())
    if isinstance(modules, str) or not modules or len(set(modules)) != len(modules):
        raise ValueError("Supply a list of distinct named modules")
    if any(not name or name not in available for name in modules):
        raise ValueError("Unknown module name")
    handles, rows, params, calls = [], [], {}, Counter()
    input_id = digest(batch)

    def emit(name, call, phase, slot, tensor, values):
        if len(rows) >= max_records:
            raise ValueError("Capture limit exceeded, narrow the module selection")
        data = [v if math.isfinite(v) else str(v) for v in values.tolist()]
        rows.append(dict(step=step, rank=rank, micro=micro, module=name, call=call, phase=phase,
                         slot=slot, input_id=input_id, dtype=str(tensor.dtype), shape=[len(data)],
                         tensor_shape=list(tensor.shape), sampling="uniform-flat-v1", values=data))

    def register(name):
        def hook(module, args, result):
            call = calls[name]
            calls[name] += 1
            for slot, tensor in leaves(result):
                values = sample(tensor, max_values)
                if values is None:
                    continue
                emit(name, call, "forward", slot, tensor, values)
                if tensor.requires_grad:
                    def save_gradient(grad, slot=slot, call=call):
                        emit(name, call, "backward", slot, grad, sample(grad, max_values))
                        # Returning None leaves autograd's gradient untouched.
                    handles.append(tensor.register_hook(save_gradient))
        return hook

    try:
        for name in modules:
            submodule = available[name]
            handles.append(submodule.register_forward_hook(register(name)))
            if updates:
                for key, param in submodule.named_parameters(recurse=False):
                    before = sample(param, max_values)
                    if before is not None:
                        if len(params) >= max_records:
                            raise ValueError("Too many sampled parameters")
                        params[name, key] = (param, before)
        yield
        if not rows:
            raise ValueError("No selected floating point outputs were observed")
        for (name, key), (param, before) in params.items():
            if calls[name]:
                emit(name, 0, "update", key + ".delta", param, sample(param, max_values) - before)
    finally:
        for handle in reversed(handles):
            handle.remove()
    with output.open("x", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, allow_nan=False) + "\n")
