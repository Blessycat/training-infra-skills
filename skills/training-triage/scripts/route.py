"""按现象和材料选择工具。Offline analysis, Python 3.9+."""
import argparse
import json
from pathlib import Path
import sys
import re


ROOT = Path(__file__).resolve().parents[1]
INDEX = json.loads((ROOT / "references/routes.json").read_text(encoding="utf-8"))
NATIVE, EXTERNAL = INDEX["skills"], INDEX["external"]
ORIGIN = "https://github.com/Ascend/msagent/blob/" + INDEX["msagent_revision"] + "/"


def normalize(s):
    return re.sub(r"\s+", "", s.casefold())


def detect(path, preferred=None):
    """Look at a small prefix of a regular file. Never parse a dump or print the header."""
    if path.is_symlink() or not path.is_file():
        raise ValueError("--artifact 只接受普通文件")
    with path.open("rb") as stream:
        data = stream.read(65536)
    if data.startswith(b"SQLite format 3\0"):
        if re.fullmatch(r"(ascend_pytorch_profiler|msprof)_.*\.db", path.name):
            return "ascend-db"
        return None
    if b"\0" in data:
        return None
    prefix = data.decode("utf-8-sig", "ignore")
    first = (prefix.strip().splitlines() or [""])[0]
    if prefix.startswith("diff --git ") or (first.startswith("--- ") and "\n+++ " in prefix):
        return "diff"
    if re.search(r"^#SBATCH\s", prefix, re.M):
        return "sbatch"
    header = {v.strip().strip('"').casefold() for v in re.split("[,|]", first)}
    for kind, columns in (
        ("step-csv", ("step", "computing", "communication(not overlapped)", "free")),
        ("sacct", ("jobidraw", "submit", "start")),
        ("experts", ("expert", "ep_rank", "routed", "dropped")),
        ("scaling", ("devices", "trial", "units", "controls")),
        ("ledger", ("start_s", "end_s", "devices", "kind", "tokens")),
        ("ledger", ("start_s", "end_s", "devices", "kind", "samples")),
    ):
        if set(columns) <= header:
            return kind
    if header & {"step", "update"} and header & {"grad_norm", "loss", "value"}:
        return "metrics"
    if prefix.lstrip().startswith(("[", "{")):
        keys = set(re.findall(r'"([A-Za-z0-9_]+)"\s*:', prefix))
        for kind, required in (
            ("flight-recorder", ("pg_config", "entries")), ("safetensors", ("weight_map",)),
            ("trace", ("traceEvents",)),
            ("cuda-memory", ("blocks", "total_size")), ("resume", ("next_update", "boundary")),
            ("rollouts", ("event", "id", "policy")),
            ("tensors", ("input_id", "values", "slot")), ("nccl-tests", ("nccl_version", "results")),
        ):
            if set(required) <= keys:
                return kind
        if "training-run-compare/v1" in prefix and "pairs" in keys:
            return "metrics"
        # A single record may support several checks. Do not merge unrelated rows.
        try:
            row = json.loads(first)
        except (ValueError, RecursionError):
            try:
                row = json.loads(prefix)
            except (ValueError, RecursionError):
                return None
        if not isinstance(row, dict):
            return None
        fields = set(row)
        possible = set()
        if "update" in fields and fields & {"ids", "count"}:
            possible.add("samples")
        if fields & {"features", "input_ids"} and "labels" in fields:
            possible.add("batch")
        if {"input_ids", "labels", "cu_seqlens"} <= fields:
            possible.add("packs")
        if fields & {"step", "Step", "update"} and fields & {"grad_norm", "loss", "Value"}:
            possible.add("metrics")
        if preferred in possible:
            return preferred
        if "packs" in possible:
            possible.discard("batch")
        if possible:
            return next(iter(possible)) if len(possible) == 1 else None
    if re.search(r"watchdog caught|collective operation timeout|out of memory|nccl watchdog", prefix, re.I):
        return "rank-logs"
    return None


def presence(skill, base):
    if base is None:
        return "unchecked"
    root = base.resolve()
    rel = Path(skill["path"])
    for candidate in (root / rel, root / Path(*rel.parts[1:]), root / skill["name"] / "SKILL.md"):
        if not candidate.is_file() or not candidate.resolve().is_relative_to(root):
            continue
        with candidate.open("rb") as stream:
            header = stream.read(16384).decode("utf-8-sig", "replace").replace("\r\n", "\n")
        if header.startswith("---\n") and "\n---\n" in header:
            body = header[4:].split("\n---\n", 1)[0]
            names = re.findall(r"^name:[ \t]*(.+)$", body, re.M)
            if len(names) == 1 and names[0].strip().strip("'\"") == skill["name"]:
                return "metadata_found"
        return "mismatched"
    return "not_found"


def applicable(skill, query, kind, named):
    """Keep implementation-specific checks behind explicit evidence of their scope."""
    if named:
        return True
    if skill["name"] == "training-packing-check":
        markers = r"(?:packing|packedsequence|序列打包|打包|拼接|cu_seqlens)"
        if re.search(r"(?:没有|没|无需|不|未|关闭|禁用|无|without|no)(?:开启|启用|使用|用|做|涉及|支持|开)?" + markers, query):
            return False
        boundary_check = re.search(
            r"序列边界|打包边界|文档边界|跨文档|独立文档|文档隔离|串样|位置重置|标签移位|最后一个token|跨样本预测",
            query)
        return bool(boundary_check and (kind == "packs" or re.search(markers, query)))
    if skill["name"] == "fsdp2-profile-analysis":
        if re.search(r"(?:没有|没|未|不|非|无|without|no)(?:启用|使用|用|涉及)?fsdp", query):
            return False
        if "fsdp" not in query or re.search(r"fsdpv?1", query):
            return False
        return bool(re.search(
            r"通信|预取|性能|采集|参数聚合|梯度同步|重叠|all.?gather|reduce.?scatter|profil|trace|步时|耗时",
            query))
    return True


def dispatch(question, kind=None, base=None, domain=None):
    query = normalize(question)
    choices = []
    known = []
    for skill in NATIVE + EXTERNAL:
        if domain and domain != skill["domain"]:
            continue
        ext = "path" in skill
        named = skill["name"] in question.casefold()
        if kind and kind not in [skill["kind"], *skill.get("kinds", [])]:
            continue
        if ext and not kind and not named:
            continue
        if not applicable(skill, query, kind, named):
            continue
        known.append(skill)
        hits = [term for term in skill["terms"] if normalize(term) in query]
        if not named and not hits:
            continue
        longest = max((len(normalize(x)) for x in hits), default=0)
        score = (named, longest, len(hits))
        choices.append((score, skill, hits))
    if not choices and len(known) == 1 and kind and "path" not in known[0]:
        choices = [((False, 0, 0), known[0], [])]
    choices.sort(key=lambda v: v[0], reverse=True)
    if not choices or len(choices) > 1 and choices[0][0] == choices[1][0]:
        possible = ([item[1] for item in choices if item[0] == choices[0][0]] if choices
                    else known if kind else [])
        if kind == "packs" and not possible:
            return dict(summary="已识别序列字段，尚未确定检查目标。",
                        details=["核对样本消费需要更新编号和样本 ID 或数量。检查普通批次需要字段和批量轴。",
                                 "检查跨文档预测还需确认独立文档约束和标签移位方式。"],
                        kind=kind, recommended=None, candidates=[])
        return dict(summary="还不能选定工具。请补充一个现象和已有材料的类型。",
                    details=[s["name"] + "　" + s["needs"] for s in possible] or
                            ["请说明要核对的指标、现有文件和实际使用的训练框架或数据处理方式。"],
                    kind=kind, recommended=None, candidates=[s["name"] for s in possible])
    _, skill, hits = choices[0]
    name, ext = skill["name"], "path" in skill
    reason = "、".join(hits) if hits else name if name in query else "材料格式"
    status = presence(skill, base) if ext else "bundled"
    notes = ["匹配依据　" + reason + ("　" + kind if kind else ""), "需要　" + skill["needs"]]
    if ext:
        notes.extend(["上游元数据　" + status + "，依赖、版本、运行权限需另查", ORIGIN + skill["path"]])
    else:
        notes.append("核验　" + skill["action"])
    return dict(summary=("[msagent 可选] " if ext else "[本仓] ") + name + "　" + skill["title"],
                details=notes, recommended=name, kind=kind, reason=reason, needs=skill["needs"],
                provider="msagent" if ext else "native", availability=status, next=None, action=skill.get("action"),
                source=ORIGIN + skill["path"] if ext else None,
                alternatives=[s["name"] for _, s, _ in choices[1:4]])


def analyze(args):
    if args.msagent_root is not None and not args.msagent_root.is_dir():
        raise ValueError("--msagent-root 应指向现有目录")
    if args.catalog:
        records, lines = [], []
        for s in ([INDEX["router"]] + NATIVE if args.catalog == "native" else EXTERNAL):
            if args.domain and s["domain"] != args.domain:
                continue
            status = presence(s, args.msagent_root) if "path" in s else "bundled"
            records.append(dict(name=s["name"], kind=s.get("kind"), title=s["title"], availability=status))
            lines.append(f"{s['name']}　{s['title']}　{s.get('kind', '')}　{status}")
        return dict(summary=f"{args.catalog} 共 {len(records)} 项", details=lines, records=records)
    kind = args.kind
    if args.artifact:
        preferred = kind
        if preferred is None and args.question:
            intent = dispatch(args.question, domain=args.domain)["recommended"]
            preferred = next((s["kind"] for s in NATIVE if s["name"] == intent), None)
        detected = detect(args.artifact, preferred)
        if kind and detected and kind != detected:
            raise ValueError(f"声明的材料类型与文件特征 {detected} 不符，请核对")
        kind = kind or detected
    if not args.question and not args.artifact and not kind:
        raise ValueError("请提供问题或 --kind 或 --artifact，查看目录可用 --catalog native")
    result = dispatch(args.question or "", kind, args.msagent_root, args.domain)
    if args.artifact and not kind:
        result["details"].append("未识别文件格式，只依据描述筛选。请另行核对输入。")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("question", nargs="?")
    parser.add_argument("--kind", choices=sorted({s["kind"] for s in NATIVE + EXTERNAL}))
    parser.add_argument("--domain", choices=INDEX["domains"])
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--msagent-root", type=Path)
    parser.add_argument("--catalog", choices=("native", "msagent"))
    parser.add_argument("--json", action="store_true", help="输出结构化结果")
    args = parser.parse_args()
    try:
        result = analyze(args)
        result["schema"] = "training-triage/v1"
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
