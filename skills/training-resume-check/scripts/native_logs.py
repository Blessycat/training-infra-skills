"""Read a run in place. Keep provenance and never evaluate training code or shell text."""
import argparse
import csv
import gzip
import json
import math
import os
from pathlib import Path
import re

SKIP = {".git", ".tox", ".venv", "__pycache__", "node_modules", "site-packages", "wandb"}
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
RANK = re.compile(r"(?<![\w])(?:global[_ -]?)?rank\s*[:=#]?\s*(\d+)\b", re.I)
LOCAL = re.compile(r"\[default(\d+)\]|local[_ -]rank\s*[:=]?\s*(\d+)", re.I)
FILE_RANK = re.compile(r"(?:^|[._-])(?:global[_-]?)?rank[._-]?(\d+)(?:$|[._-])", re.I)
ATTEMPT = re.compile(r"attempt[_-](\d+)$", re.I)
STAMP = re.compile(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:[.,]\d+)?(?:Z|[+-]\d\d:?\d\d)?")
STEP = re.compile(r"(?<![\w/])(?:global[_ ]step|step|iteration|iter)\s*(?:[:=#]\s*)?(\d[\d,]*)(?![\w.])", re.I)
NUM = r"[-+]?(?:nan|inf(?:inity)?|(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?(?:e[+-]?\d+)?|\.\d+(?:e[+-]?\d+)?)"
FIELDS = {
    "loss": r"(?<![\w/])(?:(?:lm|train|global_avg)[_ ]+)?loss",
    "grad_norm": r"(?:grad(?:ient)?[ _-]norm|gnorm)",
    "lr": r"(?:learning[_ ]rate|lr)",
    "loss_scale": r"loss[ _-]scale",
    "skipped": r"(?:number of )?skipped[ _-](?:iterations|updates|steps)",
    "clip": r"(?:clip[_ ](?:coef|grad|norm)|grad[_ ]clip)",
    "tps": r"(?:tps|tokens[/ ]s(?:ec)?(?:[/ ]gpu)?|throughput\(tps\))",
    "samples_per_second": r"(?:samples/s(?:ec)?|samples_per_second)",
    "mfu": r"mfu(?:\(%\))?",
    "tflops": r"(?:tflops|throughput per gpu \(tflop/s/gpu\))",
    "memory_gib": r"(?:memory|memory/max_reserved\(GiB\))",
    "tokens": r"tokens_per_step",
    "effective_tokens": r"effective_tokens",
    "effective_samples": r"effective_samples",
    "samples": r"(?:global[ _]batch[ _]size|samples_per_step)",
    "consumed_samples": r"consumed[ _]samples",
    "consumed_tokens": r"consumed[ _]tokens",
    "world_size": r"world[ _]size",
}
METRIC = re.compile(
    r"(?<![\w/])(?:" + "|".join(f"(?P<{k}>{v})" for k, v in FIELDS.items())
    + r""")['"]?\s*[:=]\s*(""" + NUM + r")(?![0-9.e])", re.I)
DURATION = re.compile(
    r"(?<![\w/])(?:elapsed[ _]time[ _]per[ _](?:iteration|step)|(?:step|iter(?:ation)?)[ _-]time|"
    r"time_metrics/end_to_end|time[ _]per[ _]step)(?:[ _]*[\[(]?(ms|us|s)[\])]?)?"
    r"""['"]?\s*[:=]\s*(""" + NUM + r")\s*(ms|us|s(?:ec(?:onds?)?)?)?\b", re.I)
KEYS = {"loss_metrics/global_avg_loss": "loss", "time_metrics/end_to_end(s)": "step_s",
        "elapsed_time_per_step": "step_s", "step_time_s": "step_s", "step_time_ms": "step_ms",
        "learning_rate": "lr", "global_batch_size": "samples", "seconds": "step_s",
        "train/loss": "loss", "train/grad_norm": "grad_norm", "train/learning_rate": "lr",
        "throughput(tps)": "tps", "memory/max_reserved(GiB)": "memory_gib", "mfu(%)": "mfu"}


IDENTITY = {"rank", "attempt", "local_rank", "step"}
SCALE = {"step_ms": ("step_s", 1000), "step_us": ("step_s", 1000000),
         "memory_mib": ("memory_gib", 1024), "memory_bytes": ("memory_gib", 2**30)}
TARGETS = set(FIELDS) | IDENTITY | set(SCALE) | {"step_s", "phase"}


def add_fields(parser, *, paired=False, targets=None):
    """Explicit projection of user-defined logger keys. No expressions or code."""
    names = sorted(TARGETS if targets is None else IDENTITY | set(targets))

    class Bind(argparse.Action):
        def __call__(self, parser, namespace, item, option_string=None):
            dest, sep, key = item.partition("=")
            current = dict(getattr(namespace, self.dest) or {})
            if not sep or dest not in names or not re.fullmatch(r"[\w./() %:+-]{1,128}", key) or key != key.strip():
                parser.error(f"{option_string} 需要 目标字段=原始键，支持 {', '.join(names)}")
            def target(k):
                return SCALE.get(k, (k, 1))[0]
            if key in current.values() or any(target(x) == target(dest) for x in current):
                parser.error("字段或单位重复，不能把同一来源或同一指标绑定多次")
            current[dest] = key
            setattr(namespace, self.dest, current)

    parser.add_argument("--field", action=Bind, metavar="DEST=KEY",
                        help="按原打印字段选取指标，可重复。支持 " + ", ".join(names))
    if paired:
        parser.add_argument("--field-b", action=Bind, metavar="DEST=KEY",
                            help="对照侧独立字段表，省略时沿用 --field")


def unique(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("日志中存在重复 JSON 键")
        obj[key] = value
    return obj


def lookup(obj, name):
    """Allow a literal key or an unambiguous dotted path through objects."""
    if "." not in name:
        return obj.get(name)
    node = obj
    for part in name.split("."):
        if not isinstance(node, dict) or part not in node:
            return obj.get(name)
        node = node[part]
    if name in obj:
        raise ValueError(f"日志里同时存在键和嵌套路径 {name}")
    return node


def extract(line, key, dest):
    pattern = (r"(?<![\w./-])" + re.escape(key) + r"(?:\s*[:=]\s*|\s+)"
               + (r"([a-zA-Z_]+)" if dest == "phase" else "(" + NUM + ")")
               + r"(?:[ \t]*(ms|us|µs|ns|s|sec(?:onds?)?|GiB|MiB|KiB|GB|MB|KB|B)\b(?!\s*[:=]))?(?![\w.])")
    matches = list(re.finditer(pattern, line))
    if len(matches) > 1:
        raise ValueError(f"日志行多次出现 {key}，不能确定对应值")
    if not matches:
        return None
    hit = matches[0]
    unit = {"step_s": "s", "step_ms": "ms", "step_us": "us", "memory_gib": "GiB",
            "memory_mib": "MiB", "memory_bytes": "B"}.get(dest)
    printed = {"sec": "s", "second": "s", "seconds": "s", "µs": "us"}.get(hit[2], hit[2])
    if printed and printed != unit:
        raise ValueError(f"{key} 原始单位与 {dest} 不一致")
    return hit[1]


def project(mapping, meta, obj, line=""):
    """Use only the named measurements. Keep source identity and step/phase context."""
    result = {}
    if not isinstance(obj, dict):
        obj = None
    if obj is not None:
        for name in ("rank", "local_rank", "attempt", "phase"):
            if name in obj:
                result[name] = obj[name]
        result["step"] = next((obj[k] for k in ("step", "global_step", "iteration", "train/global_step")
                               if k in obj), None)
    else:
        step = STEP.search(line)
        result["step"] = int(step[1].replace(",", "")) if step else None
        phase = re.search(r"\bphase\s*[:=]\s*(\w+)", line, re.I)
        if phase:
            result["phase"] = phase[1].lower()
        elif re.search(r"\b(?:validation|evaluation|eval_loss|eval loss)\b", line, re.I):
            result["phase"] = "eval"
    for dest, source in mapping.items():
        value = lookup(obj, source) if obj is not None else extract(line, source, dest)
        if value is None or value == "":
            if dest == "step":
                result.pop("step", None)
            continue
        name, scale = SCALE.get(dest, (dest, 1))
        if dest in IDENTITY:
            value = integer(value, dest)
            if dest != "step" and result.get(dest) is not None and integer(result[dest], dest) != value:
                raise ValueError(f"{where(meta)} 的 {dest} 与已有标识冲突")
        elif dest != "phase":
            if isinstance(value, (dict, list)):
                raise ValueError(f"{where(meta)} 的 {source} 不是标量")
            try:
                value = scalar(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{where(meta)} 的 {source} 不是数值") from exc
            if finite(value) and scale != 1:
                value /= scale
        result[name] = value
    return result


def phase_name(value):
    if value is None:
        return None
    name = str(value).strip().lower()
    if name in {"eval", "val", "validation", "evaluation", "test"}:
        return "eval"
    if name in {"", "train", "training"}:
        return None  # A training row alone does not establish steady state.
    return name if name in {"warmup", "steady", "checkpoint"} else "other"


def source_rows(src, path, mapping):
    if mapping and path.name.lower().removesuffix(".gz").endswith((".csv", ".tsv")):
        delimiter = "\t" if path.name.lower().removesuffix(".gz").endswith(".tsv") else ","
        reader = csv.reader(src, delimiter=delimiter, strict=True)
        try:
            fields = next(reader, [])
            if not fields or len(set(fields)) != len(fields):
                raise ValueError(f"{path} 表头为空或有重复列")
            for values in reader:
                if not values:
                    continue
                if len(values) != len(fields):
                    raise ValueError(f"{path}:{reader.line_num} 列数与表头不符")
                yield reader.line_num, json.dumps(dict(zip(fields, values)), ensure_ascii=False)
        except csv.Error as exc:
            raise ValueError(f"{path} 表格格式不完整") from exc
        return
    yield from enumerate(src, 1)


def projected(line, meta, mapping):
    obj = None
    if line.startswith("{"):
        try:
            obj = json.loads(line, object_pairs_hook=unique)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{where(meta)} JSON 行格式不完整") from exc
    return project(mapping, meta, obj, line)


def files(path, match):
    """An explicit file wins. Directory discovery is sorted and never follows symlinks."""
    path = Path(path)
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise ValueError(f"路径不存在或不是普通文件 {path}")
    found = []

    def fail(err):
        raise err

    for folder, dirs, names in os.walk(path, onerror=fail):
        root = Path(folder)
        dirs[:] = sorted(d for d in dirs if d not in SKIP and not d.startswith(".")
                         and not (root / d).is_symlink())
        for name in sorted(names):
            candidate = root / name
            if not name.startswith(".") and not candidate.is_symlink() and candidate.is_file() and match(candidate):
                found.append(candidate)
    return found


def log_files(path):
    def match(p):
        name = p.name.lower().removesuffix(".gz")
        return (name.endswith((".log", ".txt", ".out", ".err", ".jsonl", ".ndjson"))
                or name in {"error.json", "trainer_state.json", "stdout", "stderr"}
                or re.search(r"\.(?:log|err|out)\.\d+$", name))

    selected = files(path, match)
    if not selected:
        raise ValueError(f"未发现日志 {path}")
    return selected


def opener(path):
    return (gzip.open if path.suffix.lower() == ".gz" else open)(path, "rt", encoding="utf-8-sig",
                                                                errors="replace")


def origin(path):
    attempt, local, rank = None, None, None
    for part in reversed(path.parts):
        match = ATTEMPT.fullmatch(part)
        if match and attempt is None:
            attempt = int(match[1])
        if rank is None and "local" not in part.lower():
            m = FILE_RANK.search(part)
            if m:
                rank = int(m[1])
            elif part == path.name and re.fullmatch(r"r\d+\.(?:log|txt|err|out)(?:\.gz)?", part):
                rank = int(part.split(".")[0][1:])
    if path.parent.name.isdigit() and ATTEMPT.fullmatch(path.parent.parent.name):
        local = int(path.parent.name)
    return attempt, local, rank


def lines(path, mapping=None):
    attempt, local, file_rank = origin(path)
    with opener(path) as src:
        for n, raw in source_rows(src, path, mapping):
            line = ANSI.sub("", raw).strip()
            if not line:
                continue
            context = "" if line.startswith("{") else line[:200]
            context = re.sub(r"\b(?:local[ _-]|(?:peer|remote|source|target|from|for|to) +)rank", "localrank",
                             context, flags=re.I)
            label = RANK.search(context)
            loc = LOCAL.search(line[:200]) if not line.startswith("{") else None
            rank = int(label[1]) if label else file_rank
            time = STAMP.search(line[:150])
            number = re.search(r"\battempt\s*[:=]\s*(\d+)", line, re.I)
            row_attempt = int(number[1]) if number else attempt
            if attempt is not None and row_attempt != attempt:
                raise ValueError(f"{path}:{n} 尝试编号与目录不一致")
            if label and file_rank is not None and rank != file_rank:
                raise ValueError(f"{path}:{n} 进程标记与文件名不一致")
            meta = dict(file=str(path), line=n, attempt=row_attempt, rank=rank,
                        local_rank=int(loc[1] or loc[2]) if loc else local,
                        time=time[0] if time else None)
            if mapping:
                values = projected(line, meta, mapping)
                meta["projection"] = values
            elif line.startswith("{"):
                try:
                    doc = json.loads(line)
                except ValueError:
                    doc = None
                values = doc if isinstance(doc, dict) else {}
            else:
                values = {}
            for field in ("rank", "local_rank", "attempt"):
                if values.get(field) is not None:
                    actual = integer(values[field], field)
                    if meta[field] is not None and meta[field] != actual:
                        raise ValueError(f"{path}:{n} 的 {field} 与文件或日志冲突")
                    meta[field] = actual
            yield meta, line


def scalar(value):
    if isinstance(value, bool):
        raise ValueError("数值不能用布尔值表示")
    number = float(str(value).replace(",", ""))
    if math.isfinite(number):
        return number
    return "nan" if math.isnan(number) else ("-inf" if number < 0 else "inf")


def finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def integer(value, what):
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str) and value.isdecimal():
        return int(value)
    raise ValueError(f"{what} 需要非负整数")


def structured(obj, meta):
    if not isinstance(obj, dict):
        return None
    step = obj.get("step", obj.get("global_step", obj.get("iteration", obj.get("train/global_step"))))
    if step is None:
        return None
    row = dict(meta, step=integer(step, "step"))
    for k in ("rank", "local_rank", "attempt"):
        if obj.get(k) is not None:
            value = integer(obj[k], k)
            if row.get(k) is not None and row[k] != value:
                raise ValueError(f"{meta['file']} 的 {k} 与目录冲突")
            row[k] = value
    for k, value in obj.items():
        key = KEYS.get(k, k)
        if key in FIELDS or key in {"step_ms", "step_s"}:
            if value is None:
                continue
            field = "step_s" if key == "step_ms" else key
            if field in row:
                raise ValueError(f"{meta['file']} 的 {field} 对应多个值")
            num = scalar(value)
            row[field] = num / 1000 if key == "step_ms" and finite(num) else num
    phase = phase_name(obj.get("phase"))
    if phase:
        row["phase"] = phase
    return row if (set(FIELDS) | {"step_s"}) & row.keys() else None


def metric_line(meta, line):
    if "projection" in meta:
        context = dict(meta)
        return structured(context.pop("projection"), context)
    if line.startswith("{"):
        try:
            obj = json.loads(line)
        except ValueError:
            obj = None
        if isinstance(obj, dict):
            return structured(obj, meta)
    step = STEP.search(line)
    if not step or re.search(r"\b(?:validation|evaluation|eval_loss|eval loss)\b", line, re.I):
        return None
    row = dict(meta, step=int(step[1].replace(",", "")))
    for found in METRIC.finditer(line):
        key = found.lastgroup or next(k for k in FIELDS if found[k] is not None)
        if key == "memory_gib" and "gib" not in (found[0] + line[found.end():found.end()+4]).lower():
            continue
        if key == "loss" and re.search(r"(?:aux|router|balancing|z|moe|validation|eval)[ _-]+$", line[:found.start()], re.I):
            continue
        if key in row:
            raise ValueError(f"{meta['file']}:{meta['line']} 指标 {key} 重复，无法消除歧义")
        row[key] = scalar(found.groups()[-1])
    match = DURATION.search(line)
    if match and (match[1] or match[3]):
        units, number = (match[1] or match[3]).lower(), scalar(match[2])
        row["step_s"] = number / {"ms": 1e3, "us": 1e6}.get(units, 1) if finite(number) else number
    seconds = re.search(r"\bseconds\s*[:=]\s*(" + NUM + r")\b", line, re.I)
    if seconds and "step_s" not in row:
        row["step_s"] = scalar(seconds[1])
    phase = re.search(r"\bphase\s*[:=]\s*(\w+)", line, re.I)
    if phase and phase_name(phase[1]):
        row["phase"] = phase_name(phase[1])
    return row if (set(FIELDS) | {"step_s"}) & row.keys() else None


def records(path, mapping=None):
    if path.name.lower().removesuffix(".gz") == "trainer_state.json":
        with opener(path) as src:
            data = json.load(src)
        if not isinstance(data, dict) or not isinstance(data.get("log_history"), list):
            raise ValueError(f"{path} 缺少 Trainer log_history")
        attempt, local, rank = origin(path)
        for n, item in enumerate(data["log_history"]):
            meta = dict(file=str(path), line=None, history_index=n, time=None, attempt=attempt,
                        rank=rank, local_rank=local)
            if mapping:
                item = project(mapping, meta, item)
            row = structured(item, meta)
            if row and row.get("phase") not in ("eval", "validation"):
                yield row
        return
    for meta, line in lines(path, mapping):
        row = metric_line(meta, line)
        if row and row.get("phase") not in ("eval", "validation"):
            yield row


def streams(path, *, rank=None, attempt=None, fields=(), start=None, end=None, mapping=None):
    """A retried step, another file or a different rank never silently overwrites a row."""
    streams_by_id = {}
    for source in log_files(path):
        for row in records(source, mapping):
            if rank is not None and row["rank"] != rank:
                continue
            if attempt is not None and row["attempt"] != attempt:
                continue
            if fields and not set(fields).intersection(row):
                continue
            if start is not None and row["step"] < start or end is not None and row["step"] > end:
                continue
            key = (row["file"], row["attempt"], row["rank"], row["local_rank"])
            streams_by_id.setdefault(key, []).append(row)
    return list(streams_by_id.values())


def one(path, **options):
    candidates = streams(path, **options)
    if len(candidates) != 1:
        choices = [f"{s[0]['file']} rank={s[0]['rank']} attempt={s[0]['attempt']}" for s in candidates[:12]]
        raise ValueError(f"{path} 匹配到 {len(candidates)} 条指标流，请指定文件及 rank / attempt。{choices}")
    rows = candidates[0]
    for prev, row in zip(rows, rows[1:]):
        if row["step"] <= prev["step"]:
            raise ValueError(f"{row['file']} step {row['step']} 重复或回退，请选择单次运行")
    return rows


def report(obj, structured_output):
    if structured_output:
        print(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2))
    else:
        print(obj["summary"])
        for line in obj.get("details", []):
            print(f"- {line}")
        for line in obj.get("warnings", []):
            print(f"注意　{line}")


def where(row):
    suffix = f":{row['line']}" if row.get("line") is not None else f" log_history[{row['history_index']}]"
    return str(row["file"]) + suffix
