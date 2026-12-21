"""Count one observed router decision matrix without gathering or writing token identities."""
from contextlib import contextmanager
import csv
from pathlib import Path


@contextmanager
def routing_log(path, *, owners):
    """owners[i] maps expert i to the actual group-local EP rank on this run."""
    import torch

    if not owners or any(type(rank) is not int or rank < 0 for rank in owners):
        raise ValueError("Supply nonnegative group-local expert owner ranks")
    experts, ep = len(owners), len(set(owners))
    if set(owners) != set(range(ep)):
        raise ValueError("Expected consecutive group-local EP ranks")
    observed = set()
    with Path(path).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "layer", "group", "expert", "ep_rank", "routed", "dropped", "experts", "ep"])

        def write(topk_indices, *, step, layer, group, accepted=None):
            if any(type(i) is not int or i < 0 for i in (step, layer)) or not str(group).strip():
                raise ValueError("Invalid step, layer or group")
            if (step, layer, str(group)) in observed:
                raise ValueError("Duplicate step/layer/group; pass the complete observation together")
            x = topk_indices.detach()
            if x.ndim != 2 or x.dtype not in (torch.int32, torch.int64) or not 1 <= x.shape[1] <= experts:
                raise ValueError("Expected integer expert indices [tokens, top_k]")
            if x.numel() and (int(x.min()) < 0 or int(x.max()) >= experts):
                raise ValueError("Expert index out of range")
            routed = torch.bincount(x.flatten().long(), minlength=experts).cpu().tolist()
            drops = [None] * experts
            if accepted is not None:
                if accepted.dtype != torch.bool or accepted.shape != x.shape:
                    raise ValueError("Expected a boolean accept mask aligned with the decisions")
                drops = torch.bincount(x[~accepted].long(), minlength=experts).cpu().tolist()
            observed.add((step, layer, str(group)))
            for i, owner in enumerate(owners):
                writer.writerow([step, layer, group, i, owner, routed[i], drops[i], experts, ep])
            stream.flush()

        yield write
