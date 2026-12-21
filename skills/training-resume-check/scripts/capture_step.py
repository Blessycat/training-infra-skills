"""Opt-in fingerprints immediately before and after one optimizer update in a trusted eager job."""
from contextlib import contextmanager
import json
from pathlib import Path
import random

from state_digest import digest


def random_state(torch):
    values = {"host": random.getstate(), "torch": torch.random.get_rng_state()}
    if torch.cuda.is_initialized():
        values["cuda"] = torch.cuda.get_rng_state(torch.cuda.current_device())
    return digest(values)


@contextmanager
def record_step(path, model, optimizer, batch, *, boundary, resumed=False, microstep=0,
                scheduler=None, scaler=None, cursor=None, process_group=None):
    """Enter after a successful restore for a resumed trial, before forward on each side."""
    import torch

    target = Path(path)
    if target.suffix != ".json":
        raise ValueError("Choose a new .json output for each rank")
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    if type(boundary) is not int or boundary < 0 or type(microstep) is not int or microstep < 0:
        raise ValueError("Invalid boundary or microstep")
    if not optimizer.param_groups:
        raise ValueError("Optimizer has no parameter group")
    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    world = torch.distributed.get_world_size(process_group) if distributed else 1
    rank = torch.distributed.get_rank(process_group) if distributed else 0
    rates = [float(g["lr"]) for g in optimizer.param_groups]
    raw = optimizer.state_dict()
    dtypes = sorted({str(v.dtype) for s in raw.get("state", {}).values() if isinstance(s, dict)
                     for v in s.values() if isinstance(v, torch.Tensor)})
    row = dict(schema="training-resume-check/capture/v1", boundary=boundary, microstep=microstep,
               rank=rank, world_size=world, sample_digest=digest(batch), mode="resume" if resumed else "continuous",
               lr=rates[0], group_lrs=rates, optimizer_dtype=",".join(dtypes) or "no_tensor_state",
               optimizer_digest=digest(raw), weights_before=digest(model.state_dict()),
               scheduler_digest=digest(scheduler.state_dict()) if scheduler is not None else None,
               scaler_digest=digest(scaler.state_dict()) if scaler is not None else None,
               data_digest=digest(cursor) if cursor is not None else None, rng_digest=random_state(torch))
    if resumed:
        row["loaded"] = True  # caller attests that restore completed before entering the context
    del raw
    calls = []

    def posted(*args, **kwargs):
        calls.append(True)

    hook = optimizer.register_step_post_hook(posted)
    try:
        yield
    finally:
        hook.remove()
    if len(calls) != 1:
        raise ValueError("Expected exactly one optimizer.step call; check accumulation or skipped updates")
    row.update(next_update=boundary+1, weights_after=digest(model.state_dict()),
               optimizer_after=digest(optimizer.state_dict()), rng_after=random_state(torch),
               scheduler_after=digest(scheduler.state_dict()) if scheduler is not None else None,
               scaler_after=digest(scaler.state_dict()) if scaler is not None else None)
    with target.open("x", encoding="utf-8") as out:
        json.dump(row, out, allow_nan=False)
