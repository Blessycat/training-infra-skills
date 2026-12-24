"""Observe timestamped counters without equating a component peak with global memory."""
import csv
import math
from decimal import Decimal, InvalidOperation

from .ascend_links import columns
from .timeline import NS


def collect(db, names, folder, device, lo, hi):
    peaks = {}
    warnings = []

    def add(source, group, unit, stamp, alloc, reserved):
        if not lo <= stamp < hi or not str(group or "").strip():
            return
        values = [alloc, reserved]
        try:
            values = [None if x in (None, "", "N/A") else float(x) for x in values]
        except (ValueError, TypeError, OverflowError):
            return
        if not any(v is not None for v in values) or any(
            v is not None and (v < 0 or not math.isfinite(v)) for v in values
        ):
            return
        if None not in values and values[0] > values[1]:
            return
        key = source, group, unit
        item = peaks.setdefault(key, dict(source=source, component=group, unit=unit,
                                          samples=0, allocated=None, reserved=None))
        item["samples"] += 1
        for k, val in zip(("allocated", "reserved"), values):
            if val is not None and (item[k] is None or item[k] < val):
                item[k] = val
                item[k + "_at_s"] = (stamp - lo) / NS

    path = folder / "memory_record.csv"
    if path.is_file():
        try:
            with path.open(encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                keys = [k.strip() for k in (reader.fieldnames or ())]
                reader.fieldnames = keys
                unit = next((u for u in ("MB", "MiB", "GB", "GiB", "B")
                             if f"Total Allocated({u})" in keys and f"Total Reserved({u})" in keys), None)
                if (not unit or len(keys) != len(set(keys)) or
                        not {"Timestamp(us)", "Device", "Component"} <= set(keys)):
                    warnings.append("memory_record.csv 缺少明确的时间、单位、设备或组件字段。")
                else:
                    for row in reader:
                        if (row["Device"] or "").strip().lower() not in (
                            str(device), f"npu:{device}", f"npu {device}"
                        ):
                            continue
                        try:
                            ns = int(Decimal(row["Timestamp(us)"].strip()) * 1000)
                        except (ValueError, AttributeError, InvalidOperation, OverflowError):
                            continue
                        add("memory_record.csv", row["Component"], unit, ns,
                            row[f"Total Allocated({unit})"], row[f"Total Reserved({unit})"])
        except (csv.Error, UnicodeError, OSError):
            peaks.clear()
            warnings.append("显存 CSV 无法读取，已忽略该文件。")
    if {"timestampNs", "component", "deviceId", "totalAllocate", "totalReserve"} <= columns(db, "NPU_OP_MEM"):
        for stamp, key, a, b in db.execute(
            "SELECT timestampNs,component,totalAllocate,totalReserve FROM NPU_OP_MEM WHERE deviceId=?",
            (device,),
        ):
            try:
                add("NPU_OP_MEM", names.get(key, str(key)), "B", int(stamp), a, b)
            except (ValueError, TypeError, OverflowError):
                continue
    return {"peaks": list(peaks.values()), "notes": warnings}

