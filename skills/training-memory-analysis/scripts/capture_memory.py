"""Explicit, bounded allocator history for a short diagnostic region in a trusted CUDA job."""
from contextlib import contextmanager
from pathlib import Path
import pickle
import warnings


@contextmanager
def capture_memory(path, *, max_entries=50000):
    """Use one new file per rank. Do not run alongside another allocator-history recorder."""
    import torch

    target = Path(path)
    if not 1 <= max_entries <= 1_000_000:
        raise ValueError("max_entries must be in [1, 1000000]")
    if target.suffix not in {".pickle", ".pkl"}:
        raise ValueError("Use a new .pickle or .pkl file")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for allocator history")
    memory = torch.cuda.memory
    if getattr(memory, "_is_history_enabled", lambda: False)():
        raise RuntimeError("An allocator recorder is active")
    # Exclusive creation avoids truncating an earlier incident.
    with target.open("xb") as out:
        memory._record_memory_history(enabled="all", max_entries=max_entries)
        failed = False
        try:
            yield
        except BaseException:
            failed = True
            raise
        finally:
            try:
                pickle.dump(memory._snapshot(), out, protocol=4)
            except Exception as exc:
                if not failed:
                    raise
                warnings.warn(f"Snapshot incomplete: {type(exc).__name__}", RuntimeWarning)
            finally:
                memory._record_memory_history(enabled=None)
