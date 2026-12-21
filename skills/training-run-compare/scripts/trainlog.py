"""Read one stream without merging ranks, retries or duplicate updates."""
import json
import math
import re
from collections import defaultdict
from pathlib import Path


ANSI = re.compile(r"(?:\x1b|␛)\[[0-9;?]*[A-Za-z]")
# A comma separator inside a number must introduce a group of three digits.
NUMBER = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[+-]?(?:nan|inf(?:inity)?)"
FIELD = re.compile(
    r"(?<![\w.])(step|attempt|rank|loss|grad_norm|tps|memory|effective_tokens|effective_samples|"
    r"elapsed_time_per_step|seconds)\s*[:=]\s*"
    r"(" + NUMBER + r")\s*(GiB|ms|s)?(?=$|[\s,;|)()\]％%])(?!,\d)",
    re.I,
)
RANK = re.compile(r"\[\s*rank\s*[:=]?\s*(\d+)\s*\]", re.I)
STEP = re.compile(r"(?<!\w)step\s*[:=]", re.I)
METRIC = re.compile(r"\b(loss|grad_norm|tps|memory|effective_tokens|effective_samples|seconds|elapsed_time_per_step)\s*[:=]", re.I)
PHASE = re.compile(r"\bphase\s*[:=]\s*(\w+)", re.I)
KEYS = {"step", "rank", "attempt", "phase", "loss", "grad_norm", "memory_gib",
        "seconds", "effective_tokens", "effective_samples", "tps"}
PHASES = {"warmup", "steady", "checkpoint", "other"}


def distinct(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"重复字段 {key!r}")
        result[key] = value
    return result


def checked(row):
    if not isinstance(row, dict) or "step" not in row:
        raise ValueError("需要含 step 的对象")
    if set(row) - KEYS:
        raise ValueError(f"不支持的字段 {sorted(set(row) - KEYS)}")
    if "phase" in row and (not isinstance(row["phase"], str) or row["phase"] not in PHASES):
        raise ValueError("phase 必须为 warmup / steady / checkpoint / other")
    if not (set(row) - {"step", "phase", "rank", "attempt"}):
        raise ValueError("没有可识别的指标")
    bad = []
    for key, val in list(row.items()):
        if key == "phase":
            continue
        if key in {"rank", "step", "attempt", "effective_tokens", "effective_samples"}:
            if type(val) is not int or val < 0:
                raise ValueError(f"{key} 应为非负整数")
            continue
        if type(val) not in (int, float):
            raise ValueError(f"{key} 应为数值，未知时省略")
        if not math.isfinite(val):
            # Never emit NaN/Infinity in JSON, or silently impute them.
            bad.append(key)
            del row[key]
        elif (key == "seconds" and val <= 0) or (key in {"tps", "memory_gib"} and val < 0):
            raise ValueError(f"{key} 超出有效范围")
    row["nonfinite"] = bad
    return row


def text_fields(line):
    fields = {}
    for match in FIELD.finditer(line):
        key, value, unit = match.groups()
        key, unit = key.lower(), (unit or "").lower()
        value = value.replace(",", "")
        if key == "memory":
            if unit != "gib":
                raise ValueError("memory 需要 GiB 单位")
            key = "memory_gib"
        elif key in {"elapsed_time_per_step", "seconds"}:
            if unit == "gib" or (key == "elapsed_time_per_step" and not unit):
                raise ValueError("elapsed_time_per_step 需要 s 或 ms")
            key = "seconds"
        elif unit:
            raise ValueError(f"{key} 不接受单位 {unit}")
        if key in fields:
            raise ValueError(f"同一行重复字段 {key}")
        if key in {"step", "rank", "attempt", "effective_tokens", "effective_samples"}:
            fields[key] = int(value)
        else:
            fields[key] = float(value) / (1000 if unit == "ms" else 1)
    for label in RANK.findall(line):
        if fields.setdefault("rank", int(label)) != int(label):
            raise ValueError("同一行有冲突的 Rank")
    for name in ("rank", "attempt"):
        if re.search(r"\b" + name + r"\s*[:=]", line, re.I) and name not in fields:
            raise ValueError(f"无法解析 {name}")
    phase = PHASE.search(line)
    if phase:
        fields["phase"] = phase[1].lower()
    return fields


def parse_line(line):
    line = ANSI.sub("", line)
    names = {m.lower() for m in METRIC.findall(line)}
    if not names or re.search(r"\b(?:aux_loss|validate|validation|eval)\s+step\s*[:=]", line, re.I):
        return None
    if not STEP.search(line) and names != {"elapsed_time_per_step"}:
        return None
    fields = text_fields(line)
    for name in names:
        key = {"memory": "memory_gib", "elapsed_time_per_step": "seconds"}.get(name, name)
        if key not in fields:
            raise ValueError(f"无法解析 {name}")
    if STEP.search(line) and "step" not in fields:
        raise ValueError("无法解析 step")
    return fields


def read(path, rank=None, attempt=None):
    """Attempt numbers are zero-based per rank when not present in the log."""
    structured = Path(path).suffix.lower() in {".jsonl", ".ndjson"}
    streams = defaultdict(list)
    auto = defaultdict(int)
    explicit = {}
    previous = None
    ignored_elapsed = 0
    with open(path, encoding="utf-8-sig") as source:
        for number, raw in enumerate(source, 1):
            if not raw.strip():
                previous = None
                continue
            try:
                row = (json.loads(raw, object_pairs_hook=distinct) if structured else parse_line(raw))
                if row is None:
                    if structured:
                        raise ValueError("JSONL 每行需要一个对象")
                    previous = None
                    continue
                if not structured and "step" not in row:
                    # Unnumbered elapsed times only bind on the very next line
                    # with the same rank. Never jump across interleaved workers.
                    if (previous is not None and row.get("rank") == previous.get("rank")
                            and row.get("attempt", previous["attempt"]) == previous["attempt"]
                            and "seconds" not in previous and "seconds" not in previous["nonfinite"]):
                        extra = checked({"seconds": row["seconds"], "step": previous["step"]})
                        previous["nonfinite"].extend(extra["nonfinite"])
                        if "seconds" in extra:
                            previous["seconds"] = extra["seconds"]
                        previous["time_line"] = number
                    else:
                        ignored_elapsed += 1
                    previous = None
                    continue
                row = checked(row)
                worker = row.get("rank")
                tagged = "attempt" in row
                if explicit.setdefault(worker, tagged) != tagged:
                    raise ValueError("同一 Rank 混有标注和未标注的 attempt")
                index = row.get("attempt", auto[worker])
                segment = streams[worker, index]
                if segment and row["step"] <= segment[-1]["step"]:
                    if tagged:
                        raise ValueError("显式 attempt 内 step 重复或倒退，请核实重试边界")
                    index += 1
                    auto[worker] = index
                    segment = streams[worker, index]
                row.update(attempt=index, line=number)
                segment.append(row)
                previous = row
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"第 {number} 行，{exc}") from exc

    if not streams:
        raise ValueError("没有识别到训练更新，请核对格式或使用 .jsonl")
    if None in explicit and len(explicit) > 1:
        raise ValueError("混有带 Rank 和未标注 Rank 的记录，请按进程拆分")
    if rank is None and len(explicit) > 1:
        raise ValueError(f"含多个 Rank {sorted(explicit)}，请指定 --rank-a 或 --rank-b")
    worker = next(iter(explicit)) if rank is None else rank
    choices = sorted(i for r, i in streams if r == worker)
    if not choices:
        raise ValueError("没有指定 Rank 的记录。无 Rank 标记的单进程日志请省略 Rank 参数")
    if attempt is None and len(choices) > 1:
        raise ValueError(f"有多个区段 {choices}，请核实边界并指定 --attempt-a 或 --attempt-b")
    index = choices[0] if attempt is None else attempt
    if index not in choices:
        raise ValueError(f"没有指定区段，可选 {choices}")
    selected = streams[worker, index]
    return selected, {
        "rank": worker, "attempt": index, "attempt_explicit": explicit[worker],
        "segments": choices, "unbound_times_in_file": ignored_elapsed,
    }
