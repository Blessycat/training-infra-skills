"""训练改动与验证证据评审。Offline analysis, Python 3.9+."""
import argparse
import json
from pathlib import Path
import sys
import re


def unique(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"字段重复 {key!r}")
        data[key] = value
    return data


RULES = [
    ("data", r"sample|dataset|dataloader|packing|loss_mask|attention_mask|collate|tokenizer", ["sample_conservation", "mask"]),
    ("parallel", r"fsdp|shard|all_?to_?all|reduce_?scatter|dist\.|parallel|process_group|device_mesh",
     ["multi_rank", "device_path", "update"]),
    ("checkpoint", r"checkpoint|state_dict|optim(?:izer)?\.state|resume|rng_state|load_state",
     ["resume_next_update"]),
    ("compute", r"kernel|fused|triton|\.cu\b|backward|\.grad\b|optimizer|forward|autocast|float16|bf16",
     ["forward", "backward", "update", "device_path", "fallback"]),
]


def risks(text):
    results, checks, path, hunk = {}, set(), None, False
    files = set()
    old = new = 0
    for num, line in enumerate(text.splitlines(), 1):
        if hunk and old == new == 0:
            hunk = False
        if (old or new) and line.startswith(("diff --git ", "@@ ")):
            raise ValueError(f"第 {num} 行前的变更块不完整")
        if line.startswith("diff --git "):
            path, hunk = None, False
        elif line.startswith("--- ") and not hunk:
            path = line[4:].split("\t")[0].removeprefix("a/")
        elif line.startswith("+++ ") and not hunk:
            after = line[4:].split("\t")[0].removeprefix("b/")
            if after != "/dev/null":
                path = after
        elif line.startswith("@@ "):
            header = re.match(r"@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@", line)
            if not header or not path:
                raise ValueError(f"第 {num} 行补丁头不完整")
            old, new = (int(n or 1) for n in header.groups())
            hunk = True
        elif hunk and path and line[:1] in {"+", "-", " "}:
            old -= int(line[0] != "+")
            new -= int(line[0] != "-")
            if min(old, new) < 0:
                raise ValueError(f"第 {num} 行超出声明的变更范围")
            if line[0] == " ":
                continue
            files.add(path)
            if path.endswith((".md", ".rst")):
                continue
            checks.add("unit")
            for rule, expression, required in RULES:
                if re.search(expression, path + " " + line[1:], re.I):
                    checks.update(required)
                    results.setdefault((rule, path), num)
    if old or new:
        raise ValueError("补丁在变更块中途截断")
    if not files:
        raise ValueError("需要包含文件头和实际变更行的统一补丁。二进制或纯重命名请人工评审")
    return sorted(files), checks, [dict(risk=r, path=p, diff_line=n) for (r, p), n in results.items()]


def analyze(args):
    files, checks, hits = risks(args.diff.read_text(encoding="utf-8"))
    if args.claim_speed:
        checks.update(("device_path", "controlled_run", "peak_memory", "numerics"))
    provided, stale = {}, []
    if args.evidence:
        if not args.revision:
            raise ValueError("使用证据清单时必须指定 --revision")
        records = json.loads(args.evidence.read_text(encoding="utf-8"), object_pairs_hook=unique)
        if not isinstance(records, list):
            raise ValueError("证据应为数组")
        for e in records:
            if not isinstance(e, dict) or any(not isinstance(e.get(k), str) or not e[k].strip()
                                              for k in ("check", "status", "source", "revision")):
                raise ValueError("核对证据字段")
            if e["status"] not in ("pass", "fail", "unknown"):
                raise ValueError("无效的测试状态")
            if e["revision"] != args.revision:
                stale.append(e["check"])
                continue
            provided.setdefault(e["check"], []).append(e)
    missing, failures = [], []
    for name in sorted(checks):
        states = [e["status"] for e in provided.get(name, [])]
        if "fail" in states:
            failures.append(name)
        elif not states or "unknown" in states:
            missing.append(name)
    details = [f"{r['path']!r} 补丁第 {r['diff_line']} 行　{r['risk']}" for r in hits]
    details.extend([f"待核实 {missing}", f"已有失败 {failures}", f"其他版本 {stale}"])
    return dict(summary=f"检查 {len(files)} 个文件，建议核实 {len(checks)} 项。请人工检查未命中的风险。",
                details=details, files=files, hits=hits, required=sorted(checks), missing=missing, failed=failures,
                wrong_revision=stale, submitted=provided)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("diff", type=Path)
    parser.add_argument("--claim-speed", action="store_true")
    parser.add_argument("--revision")
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--json", action="store_true", help="输出结构化结果")
    args = parser.parse_args()
    try:
        result = analyze(args)
        result["schema"] = "training-change-review/v1"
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
