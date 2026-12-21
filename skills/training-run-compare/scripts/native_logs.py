"""Read a run in place. Keep provenance and never evaluate training code or shell text."""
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
            if not name.startswith(".") and match(candidate) and not candidate.is_symlink() and candidate.is_file():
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


def lines(path):
    attempt, local, file_rank = origin(path)
    with opener(path) as src:
        for n, raw in enumerate(src, 1):
            line = ANSI.sub("", raw).strip()
            if not line:
                continue
            label = RANK.search(re.sub(r"\blocal[ _-]rank", "localrank", line[:200], flags=re.I))
            loc = LOCAL.search(line[:200])
            rank = int(label[1]) if label else file_rank
            time = STAMP.search(line[:150])
            number = re.search(r"\battempt\s*[:=]\s*(\d+)", line, re.I)
            row_attempt = int(number[1]) if number else attempt
            if attempt is not None and row_attempt != attempt:
                raise ValueError(f"{path}:{n} 尝试编号与目录不一致")
            if label and file_rank is not None and rank != file_rank:
                raise ValueError(f"{path}:{n} 进程标记与文件名不一致")
            yield dict(file=str(path), line=n, attempt=row_attempt, rank=rank,
                       local_rank=int(loc[1] or loc[2]) if loc else local,
                       time=time[0] if time else None), line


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
    if obj.get("phase") in ("warmup", "steady", "eval", "validation"):
        row["phase"] = obj["phase"]
    return row if (set(FIELDS) | {"step_s"}) & row.keys() else None


def metric_line(meta, line):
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
    phase = re.search(r"phase\s*[:=]\s*(\w+)", line)
    if phase:
        row["phase"] = phase[1].lower()
    return row if (set(FIELDS) | {"step_s"}) & row.keys() else None


def records(path):
    if path.name.lower().removesuffix(".gz") == "trainer_state.json":
        with opener(path) as src:
            data = json.load(src)
        if not isinstance(data, dict) or not isinstance(data.get("log_history"), list):
            raise ValueError(f"{path} 缺少 Trainer log_history")
        attempt, local, rank = origin(path)
        for n, item in enumerate(data["log_history"]):
            meta = dict(file=str(path), line=None, history_index=n, time=None, attempt=attempt,
                        rank=rank, local_rank=local)
            row = structured(item, meta)
            if row:
                yield row
        return
    for meta, line in lines(path):
        row = metric_line(meta, line)
        if row and row.get("phase") not in ("eval", "validation"):
            yield row


def streams(path, *, rank=None, attempt=None, fields=(), start=None, end=None):
    """A retried step, another file or a different rank never silently overwrites a row."""
    streams_by_id = {}
    for source in log_files(path):
        for row in records(source):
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
