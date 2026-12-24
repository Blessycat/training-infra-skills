"""Optional, verified facts for one rank/window. Keep private evidence out of reports."""

import sys
from pathlib import Path
from typing import Optional

from .ascend import load_json

_FLAGS = {
    "launch_blocking", "cpu_affinity", "cpu_contention", "queue_starved", "ops_cached",
    "oom", "memory_limited", "free_memory_ok", "ep_fragmented", "ep_gemm_heavy",
    "expert_imbalance", "compute_limited", "bounded_sort",
}
_FEATURES = {
    "flash_attention", "rmsnorm", "rope", "grouped_matmul", "model_fusion",
    "fused_dispatcher", "mc2", "recompute", "async_offload", "swap", "chunk_loss", "ep_fsdp",
}
_ENUMS = {
    "backend": {"mindspeed", "torchturbo", "other"},
    "host_probe": {"registration", "sync", "small_ops", "scheduling"},
    "host_cause": {"registration", "sync", "small_ops", "scheduling"},
    "memory_source": {"logits", "activation", "experts", "optimizer", "parameters"},
}
_TEXT = {"model", "stage", "op_verified", "host_verified_api", "op_path", "host_region"}
_PARALLEL = {"world_size", "sp", "ep", "cp"}
_COUNTS = _PARALLEL | {"forward_depth", "backward_depth", "task_queue"}
_NUMBERS = {
    "memory_peak_gib", "reserved_peak_gib", "capacity_gib", "stable_step_ms",
    "tokens_per_s", "mfu_pct",
}
_ID = {"rank", "step", "start_ns", "end_ns"}
_PRIVATE = {"provenance", "evidence"}
_FIELDS = (_FLAGS | _TEXT | _COUNTS | _NUMBERS | _ID | _PRIVATE | set(_ENUMS)
           | {"features", "business"})
_KINDS = {"gradient", "route", "ep", "cp", "fsdp", "other"}


def _check(ok, key):
    if not ok:
        raise ValueError("Invalid or mismatched --context field: " + key)


def _text(value, key):
    _check(isinstance(value, str) and value.strip() and value.isprintable(), key)


def _integer(value, key, lo=0, hi=2**63 - 1):
    _check(type(value) is int and lo <= value <= hi, key)


def _identity(data, report):
    window = report.get("window", {})
    start, end = window.get("start_ns"), window.get("end_ns")
    if start is None and end is None:
        _check(window.get("step") is not None, "window")
    else:
        _check(type(start) is int and type(end) is int and start < end, "window")
    for key in _ID:
        expected = report.get("rank") if key == "rank" else window.get(key)
        if expected is None and key != "rank":
            _check(key not in data, key)
            continue
        _integer(data.get(key), key)
        _check(str(data[key]) == str(expected), key)


def _business(rows, report):
    _check(isinstance(rows, list), "business")
    buckets = report.get("communication", {}).get("buckets", [])
    pairs = {(g["group"], op["name"]) for g in report.get("communication_groups", [])
             for op in g["operations"]}
    pairs.update((m["group"], m["op"]) for b in report.get("attribution", {}).get("buckets", [])
                 for m in b["members"])
    seen = {}
    for row in rows:
        _check(isinstance(row, dict) and row.keys() <= {
            "group", "op", "elements", "dtype", "label", "kind", "evidence"
        }, "business")
        for key in ("group", "op", "label", "kind", "evidence"):
            _text(row.get(key), "business." + key)
        _check(row["kind"] in _KINDS, "business.kind")
        if "elements" in row:
            _integer(row["elements"], "business.elements")
        if "dtype" in row:
            _text(row["dtype"], "business.dtype")
        pair = row["group"], row["op"]
        matching = [b for b in buckets if (b["group"], b["op"]) == pair]
        _check(pair in pairs or matching, "business.group/op")
        keys = {"elements", "dtype"} & row.keys()
        if matching and all(b.get(k) is not None for b in matching for k in keys):
            _check(any(all(b[k] == row[k] for k in keys) for b in matching),
                   "business.elements/dtype")
        # An omitted qualifier is a wildcard. Never let ordering decide the business label.
        for previous in seen.setdefault(pair, []):
            _check(any(row[k] != previous[k] for k in keys & previous.keys()),
                   "business overlapping selectors")
        seen[pair].append(row)
        del row["evidence"]


def load_context(path: Optional[Path], report: dict) -> dict:
    """Return only supplied, validated public fields. A missing option means unknown."""
    if path is None:
        return {}
    data = load_json(path)
    _check(isinstance(data, dict) and data.keys() <= _FIELDS, "root")
    _check(data.keys() & _PRIVATE, "provenance/evidence")
    for key in data.keys() & _PRIVATE:
        _text(data.pop(key), key)
    _identity(data, report)
    for key in _TEXT & data.keys():
        _text(data[key], key)
    for key in _ENUMS.keys() & data.keys():
        _check(isinstance(data[key], str) and data[key] in _ENUMS[key], key)
    if "op_path" in data:
        _check("op_verified" in data, "op_path")
    if {"host_region", "host_probe"} & data.keys():
        _check("host_verified_api" in data, "host_verified_api")
    for key in _FLAGS & data.keys():
        _check(type(data[key]) is bool, key)
    features = data.get("features", {})
    _check(isinstance(features, dict) and features.keys() <= _FEATURES
           and all(type(v) is bool for v in features.values()), "features")
    for key in _COUNTS & data.keys():
        _integer(data[key], key, lo=1 if key in _PARALLEL else 0)
    if "task_queue" in data:
        _check(data["task_queue"] <= 2, "task_queue")
    if "world_size" in data:
        _check(data["rank"] < data["world_size"], "world_size")
        for key in _PARALLEL & data.keys():
            _check(data[key] <= data["world_size"], key)
    for key in _NUMBERS & data.keys():
        n = data[key]
        _check(type(n) in (int, float) and 0 <= n <= sys.float_info.max, key)
        if key in ("capacity_gib", "stable_step_ms", "tokens_per_s"):
            _check(n > 0, key)
        if key == "mfu_pct":
            _check(n <= 100, key)
    memory = [data[k] for k in ("memory_peak_gib", "reserved_peak_gib", "capacity_gib") if k in data]
    _check(memory == sorted(memory), "memory peaks/capacity")
    if "business" in data:
        _business(data["business"], report)
    return data
