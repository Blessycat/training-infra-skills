"""A tiny CPU-only training project used by the integration suite, never by an analyzer."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import time
import tomllib

import torch
from torch import distributed as dist
from torch.distributed.checkpoint import save
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.elastic.multiprocessing.errors import record
from torch.distributed.fsdp import fully_shard
from torch.profiler import profile, ProfilerActivity, record_function


@record
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    with args.config.open("rb") as handle:
        config = tomllib.load(handle)
    torch.manual_seed(100)
    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    try:
        print(f"[rank{rank}] world_size={world} local_rank={os.environ['LOCAL_RANK']}", flush=True)
        mesh = init_device_mesh("cpu", (world,))
        model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.ReLU(), torch.nn.Linear(8, 4))
        fully_shard(model[0], mesh=mesh)
        fully_shard(model[2], mesh=mesh)
        fully_shard(model, mesh=mesh)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        samples = torch.randn(24, 8)
        sampler = torch.utils.data.DistributedSampler(samples, shuffle=False)
        loader = iter(torch.utils.data.DataLoader(samples, sampler=sampler,
                                                  batch_size=config["training"]["local_batch_size"]))
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            for step in range(1, 4):
                with record_function(f"ProfilerStep#{step}"), record_function(f"update/{step}"):
                    start = time.perf_counter()
                    optimizer.zero_grad(set_to_none=True)
                    with record_function("fetch_from_queue"):
                        batch = next(loader)
                    value = model(batch).square().mean()
                    value.backward()
                    optimizer.step()
                    elapsed = (time.perf_counter()-start)*1000
                    now = datetime.now(timezone.utc).isoformat()
                    print(f"[rank{rank}] {now} step: {step} loss: {value.item()} "
                          f"step_time: {elapsed:.5f}ms global_batch_size: {config['training']['global_batch_size']}",
                          flush=True)
                    # Same measurements, a second project-specific spelling and time unit.
                    print(f"node_slot={rank} update_id={step} objective={value.item()} "
                          f"wall={elapsed*1000:.2f} us", flush=True)
        target = Path("traces") / f"rank{rank}.pt.trace.json"
        prof.export_chrome_trace(str(target))
        save({"model": model.state_dict(), "step": step, "world_size": world}, checkpoint_id="saved")
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
