"""断点续训核验。Offline analysis, Python 3.9+."""
import argparse
import json
from pathlib import Path
import sys


def unique(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"字段重复 {key!r}")
        data[key] = value
    return data


def read_object(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)
    if not isinstance(data, dict):
        raise ValueError("需要 JSON 对象")
    return data


def integer(value, field, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} 必须是大于等于 {minimum} 的整数")
    return value


PROGRESS = ("boundary", "next_update", "sample_digest", "microstep", "lr")
UPDATE = ("weights_before", "optimizer_dtype", "optimizer_digest", "rng_digest", "weights_after")


def validate(row):
    for key in ("world_size", "boundary", "next_update", "microstep"):
        if key in row:
            integer(row[key], key, int(key == "world_size"))
    if "loaded" in row and type(row["loaded"]) is not bool:
        raise ValueError("loaded 必须是布尔值")
    for key in (*UPDATE, "sample_digest", "mode"):
        if key in row and (not isinstance(row[key], str) or not row[key].strip()):
            raise ValueError(f"{key} 应为非空字符串")
    if "lr" in row and (type(row["lr"]) not in (int, float) or not 0 <= row["lr"] < float("inf")):
        raise ValueError("无效学习率")


def analyze(args):
    a, b = read_object(args.continuous), read_object(args.resumed)
    for item in (a, b):
        validate(item)
    progress_fields, update_fields = PROGRESS, UPDATE
    if "schema" in a or "schema" in b:
        if a.get("schema") != "training-resume-check/capture/v1" or a.get("schema") != b.get("schema"):
            raise ValueError("采集协议不一致")
        if a.get("mode") != "continuous":
            raise ValueError("第一份记录需来自连续对照")
        progress_fields += ("rank", "group_lrs", "data_digest", "scheduler_digest", "scaler_digest")
        update_fields += ("optimizer_after", "rng_after", "scheduler_after", "scaler_after")
    keys = ("world_size", *progress_fields, *update_fields)
    missing = [k for k in keys if k not in a or k not in b]
    differences = [k for k in keys if k not in missing and a[k] != b[k]]
    for k in ("loaded", "mode"):
        if k not in b:
            missing.append(k)
    incompatible = ("world_size" in differences or b.get("mode", "resume") != "resume")
    for row in (a, b):
        if "boundary" in row and "next_update" in row and row["next_update"] != row["boundary"] + 1:
            if "next_update" not in differences:
                differences.append("next_update")
    loaded = "unknown" if "loaded" not in b else "ok" if b["loaded"] else "failed"

    def judge(fields):
        if incompatible:
            return "different_contract"
        if loaded == "failed" or any(k in differences for k in fields):
            return "different"
        if loaded != "ok" or any(k in missing for k in ("world_size", "mode", *fields)):
            return "unknown"
        return "match"

    progress = judge(progress_fields)
    update = judge((*progress_fields, *update_fields))
    words = {"ok": "已确认", "failed": "失败", "match": "记录一致", "different": "不一致",
             "unknown": "缺证据", "different_contract": "不适用严格对照"}
    details = []
    if differences:
        details.append("差异字段　" + "、".join(differences))
    if missing:
        details.append("缺失字段　" + "、".join(missing))
    if incompatible:
        details.append("核实恢复模式与并行规模，不能机械配对同号 Rank。")
    if any("weights_before" in item and item["weights_before"] == item.get("weights_after") for item in (a, b)):
        details.append("至少一侧的权重摘要前后相同，调用优化器不能证明参数实际改变")
    return dict(loaded=loaded, progress=progress, update=update, missing=missing, differences=differences,
                details=details, summary=f"加载 {words[loaded]}，进度 {words[progress]}，下一次更新 {words[update]}。")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("continuous", type=Path)
    parser.add_argument("resumed", type=Path)
    parser.add_argument("--json", action="store_true", help="输出结构化结果")
    args = parser.parse_args()
    try:
        result = analyze(args)
        result["schema"] = "training-resume-check/v1"
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        else:
            print(result["summary"])
            for note in result.get("details", []):
                print(f"- {note}")
    except (ValueError, OSError, OverflowError, RecursionError) as exc:
        print(f"输入无法使用　{exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
