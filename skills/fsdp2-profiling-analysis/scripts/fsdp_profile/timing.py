"""Verify complete steps and compare ranks using aligned summary rows."""

import csv
import math
from statistics import median

from .timeline import KEYS, NS, TRACKS


def csv_seconds(row, key):
    v = float(row[key]) / 1e6
    if not math.isfinite(v) or v < 0:
        raise ValueError("Invalid step_trace_time.csv value: " + key)
    return v


def timing_row(rank, record):
    """Torch NPU Stage may exclude receive bubbles. Keep both quantities."""
    row = dict(
        rank=rank,
        step=record["Step"],
        **{
            field: csv_seconds(record, col)
            for field, col in zip(
                ("duration_s", *KEYS),
                ("Stage", "Computing", "Communication(Not Overlapped)", "Free"),
            )
        },
    )
    row["bubble_s"] = csv_seconds(record, "Bubble") if "Bubble" in record else None
    if "Communication" in record:
        total = csv_seconds(record, "Communication")
        overlap = total - row["uncovered_communication"]
        if overlap < -1e-6 or (
            "Overlapped" in record and abs(csv_seconds(record, "Overlapped") - overlap) > 2e-6
        ):
            raise ValueError("Inconsistent Communication / Overlapped in step_trace_time.csv")
    row["native_csv"] = True
    return row


def crosscheck(steps, start, end, tracks, records, partition, device):
    """Compare touched *whole* steps, never slice a summary to a partial window."""
    result = dict(status="unavailable", checked=[], missing=[], mismatches=[])
    if not records or not steps:
        return result
    for step in steps:
        lo, hi, i = step["start_ns"], step["end_ns"], str(step["id"])
        if lo >= end or hi <= start:
            continue
        matches = [
            r
            for r in records
            if str(r.get("Step", "")).strip() == i
            and str(r.get("Device_id", device)).strip() == str(device)
        ]
        if not matches:
            result["missing"].append(i)
            continue
        if len(matches) != 1:
            raise ValueError("Duplicate device/Step in step_trace_time.csv")
        row = matches[0]
        metrics, _ = partition(tracks, lo, hi)
        expected = {
            "Computing": metrics["compute"]["seconds"],
            "Communication(Not Overlapped)": metrics["uncovered_communication"]["seconds"],
            "Free": metrics["free"]["seconds"],
            "Communication": metrics["communication_union_seconds"],
            "Overlapped": metrics["overlap_seconds"],
        }
        # Some versions attribute an entire interval to the step where it starts.
        # Record that difference explicitly instead of silently changing our denominator.
        by_start = {
            k: sum(b - a for a, b in tracks.get(t, ()) if lo <= a < hi) / NS
            for k, t in zip(expected, (*TRACKS, "COMMUNICATION"))
        }
        by_start["Overlapped"] = (
            by_start["Communication"] - by_start["Communication(Not Overlapped)"]
        )
        fields = {k: csv_seconds(row, k) for k in expected if k in row}
        if not fields:
            raise ValueError("No recognized columns in step_trace_time.csv")

        def differs(ref, fields):
            return [k for k, v in fields.items() if abs(v - ref[k]) > 1.000001e-6]

        diff = differs(expected, fields)
        method = "clipped"
        if diff and not differs(by_start, fields):
            method = "by_event_start"
        elif diff:
            result["mismatches"].append(dict(step=i, fields=diff))
        result["checked"].append(dict(step=i, fields=list(fields), method=method))
    if result["mismatches"]:
        result["status"] = "mismatch"
    elif result["checked"]:
        result["status"] = (
            "partial"
            if result["missing"] or any(len(x["fields"]) < 5 for x in result["checked"])
            else "matched"
        )
    return result


def read_timing(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            yield {
                k: r[col]
                for k, col in zip(
                    ("rank", "step", "duration_s", *KEYS),
                    (
                        "rank",
                        "step",
                        "stage_s",
                        "computing_s",
                        "communication_not_overlapped_s",
                        "free_s",
                    ),
                )
            }


def compare_ranks(records, step):
    """Rank comparisons require a common profiler step; total and breakdown are distinct."""
    records = list(records)
    by_rank = {}
    for r in records:
        rank = int(r["rank"])
        if rank < 0:
            raise ValueError("Invalid rank ID")
        if rank not in by_rank:
            by_rank[rank] = None
        if str(r["step"]).strip() != str(step):
            continue
        if by_rank[rank] is not None:
            raise ValueError(f"Duplicate Rank {rank} for step {step}")
        row = {k: float(r[k]) for k in ("duration_s", *KEYS)}
        if not all(math.isfinite(v) and v >= 0 for v in row.values()) or not row["duration_s"]:
            raise ValueError("Invalid rank timing")
        row["bubble_s"] = float(r["bubble_s"]) if r.get("bubble_s") is not None else None
        if row["bubble_s"] is not None and (
            not math.isfinite(row["bubble_s"]) or row["bubble_s"] < 0
        ):
            raise ValueError("Invalid Bubble")
        tolerance = 0.000003 if r.get("native_csv") else min(0.002001, 0.01 * row["duration_s"])
        if abs(sum(row[k] for k in KEYS) - row["duration_s"] - (row["bubble_s"] or 0)) > tolerance:
            raise ValueError(f"Rank {rank} has inconsistent three-track times")
        by_rank[rank] = dict(rank=rank, **row)
    if len(by_rank) < 2 or None in by_rank.values():
        raise ValueError("Need at least two ranks with a shared step and no missing rows")
    rows = sorted(by_rank.values(), key=lambda r: (r["duration_s"], r["rank"]))
    med = {k: median(r[k] for r in rows) for k in ("duration_s", *KEYS)}
    mad = median(abs(r["duration_s"] - med["duration_s"]) for r in rows)
    threshold = max(3 * 1.4826 * mad if len(rows) >= 4 else 0, 0.05 * med["duration_s"], 0.002)
    for r in rows:
        delta = r["duration_s"] - med["duration_s"]
        r["delta_pct"] = 100 * delta / med["duration_s"]
        r["delta_s"] = {k: r[k] - med[k] for k in KEYS}
        r["status"] = (
            "slow_candidate"
            if delta > threshold
            else "fast_candidate"
            if delta < -threshold
            else "within_range"
        )
        r["largest_excess"] = (
            max(KEYS, key=r["delta_s"].get) if max(r["delta_s"].values()) > 0 else None
        )
    maxima = {}
    for k in KEYS:
        top = max(r[k] for r in rows)
        maxima[k] = sorted(r["rank"] for r in rows if r[k] == top)
    return dict(
        step=str(step),
        rows=rows,
        median_s=med,
        threshold_s=threshold,
        spread_s=rows[-1]["duration_s"] - rows[0]["duration_s"],
        component_range_s={k: max(r[k] for r in rows) - min(r[k] for r in rows) for k in KEYS},
        component_max={
            k: leaders[0] if len(leaders) == 1 else None for k, leaders in maxima.items()
        },
        component_max_ranks=maxima,
    )
