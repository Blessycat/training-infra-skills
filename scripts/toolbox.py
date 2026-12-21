"""List, try, and install independent training Skills from this repository."""
import argparse
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / "skills"
INDEX = json.loads((ROOT / "catalog/index.json").read_text(encoding="utf-8"))
NATIVE = {s["name"]: s for s in INDEX["skills"]}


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


def show_catalog(args):
    external = args.command == "msagent"
    if external and args.msagent_root is not None and not args.msagent_root.is_dir():
        raise ValueError("--msagent-root 应指向现有目录")
    entries = INDEX["external"] if external else INDEX["skills"]
    records = []
    for item in entries:
        if args.domain and args.domain != item["domain"]:
            continue
        status = presence(item, args.msagent_root) if external else "bundled"
        records.append(dict(name=item["name"], title=item["title"], domain=item["domain"],
                            kind=item["kind"], availability=status))
        if not external:
            records[-1]["entry"] = item["entry"]
    label = "msagent" if external else "native"
    summary = f"{label} 共 {len(records)} 项"
    details = [f"{s['name']}　{s['title']}　{s['kind']}　{s['availability']}" if external else
               f"{s['domain']}　{s['name']}　{s['title']}　{s['kind']}" for s in records]
    if args.json:
        print(json.dumps(dict(schema="training-infra-skills/catalog/v1", summary=summary,
                              details=details, records=records), ensure_ascii=False, indent=2))
    else:
        print(summary)
        for line in details:
            print(f"- {line}")


def demo_command(skill, folder):
    """Use an argument vector, including for paths with whitespace. Never evaluate shell text."""
    demo = skill["demo"]
    entry = (folder / demo["path"]).resolve()
    if (not entry.is_relative_to(folder.resolve()) or entry.suffix != ".py"
            or not entry.is_file() or entry.parent.name not in {"examples", "scripts"}):
        raise ValueError("示例入口无效")
    args = [arg.replace("$S", str(folder)) for arg in shlex.split(demo["args"])]
    return [sys.executable, "-B", str(entry), *args]


def analysis_command(name, args):
    """Dispatch an explicit, catalogued skill. File arguments stay relative to the caller."""
    folder = (SKILLS / name / "scripts").resolve()
    entry = (SKILLS / name / NATIVE[name]["entry"]).resolve()
    if entry.parent != folder or entry.suffix != ".py" or not entry.is_file() or not folder.is_relative_to(SKILLS):
        raise ValueError("分析入口无效")
    return [sys.executable, "-B", str(entry), *args]


def plan(args):
    if sum([bool(args.names), bool(args.domain), args.all]) != 1:
        raise ValueError("请指定一个或多个名称、--domain 或 --all，三选一")
    names = args.names or [name for name, s in NATIVE.items() if args.all or s["domain"] == args.domain]
    if len(set(names)) != len(names) or not set(names) <= set(NATIVE):
        raise ValueError("仅可安装本仓 Skill，名称不能重复。可先运行 list")
    root = args.dest.expanduser().resolve()
    if root.is_relative_to(SKILLS) or (root.exists() and not root.is_dir()):
        raise ValueError("目标必须是源码 skills 树之外的目录")
    jobs = []
    for name in names:
        group = NATIVE[name]["domain"]
        if not all(re.fullmatch("[a-z0-9-]+", x) for x in [name, group]):
            raise ValueError("名称或领域不合法")
        source = SKILLS / name
        if (not (source / "SKILL.md").is_file() or source.is_symlink()
                or any(p.is_symlink() or not (p.is_dir() or p.is_file()) for p in source.rglob("*"))):
            raise ValueError(f"源目录 {name} 不完整或含符号链接、特殊文件")
        parent = root / group if args.grouped else root
        if parent.is_symlink() or (parent.exists() and not parent.is_dir()):
            raise ValueError(f"无法使用目标分组 {parent}")
        dest = parent / name
        if dest.exists() or dest.is_symlink():
            raise ValueError(f"目标已存在，未覆盖 {dest}")
        jobs.append((source, dest))
    return jobs


def install(args):
    jobs = plan(args)
    for src, dst in jobs:
        if args.apply:
            shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"))
        print(("已安装" if args.apply else "预览") + f"　{src.name} → {dst}")
    if not args.apply:
        print("没有写入文件。确认目标后加 --apply 安装。")


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, label in (("list", "列出本仓 Skill"), ("msagent", "列出可选的上游 Skill")):
        command = sub.add_parser(name, help=label, allow_abbrev=False)
        command.add_argument("--domain", choices=INDEX["domains"])
        command.add_argument("--json", action="store_true", help="输出结构化目录")
        if name == "msagent":
            command.add_argument("--msagent-root", type=Path, help="核对现有上游目录的 Skill 名称")
    run = sub.add_parser("run", help="用指定 Skill 分析现有训练材料", allow_abbrev=False)
    run.add_argument("name", choices=NATIVE)
    run.add_argument("args", nargs=argparse.REMAINDER, help="传给分析脚本的文件和选项")
    trial = sub.add_parser("demo", help="使用合成输入运行一个示例", allow_abbrev=False)
    trial.add_argument("name", choices=NATIVE)
    copy = sub.add_parser("install", help="预览安装计划，增加 --apply 才写入", allow_abbrev=False)
    copy.add_argument("names", nargs="*")
    copy.add_argument("--domain", choices=INDEX["domains"])
    copy.add_argument("--all", action="store_true")
    copy.add_argument("--dest", required=True, type=Path)
    copy.add_argument("--grouped", action="store_true", help="在目标下按领域再分一层")
    copy.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command in ("list", "msagent"):
            show_catalog(args)
            return 0
        if args.command == "run":
            return subprocess.run(analysis_command(args.name, args.args)).returncode
        if args.command == "demo":
            return subprocess.run(demo_command(NATIVE[args.name], SKILLS / args.name)).returncode
        install(args)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
