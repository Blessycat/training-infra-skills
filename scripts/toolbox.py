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
ROUTER = SKILLS / "training-triage"
INDEX = json.loads((ROUTER / "references/routes.json").read_text(encoding="utf-8"))
NATIVE = {s["name"]: s for s in [INDEX["router"], *INDEX["skills"]]}


def demo_command(skill, folder):
    """Use an argument vector, including for paths with whitespace. Never evaluate shell text."""
    demo = skill["demo"]
    entry = (folder / demo["path"]).resolve()
    if (not entry.is_relative_to(folder.resolve()) or entry.suffix != ".py"
            or not entry.is_file() or entry.parent.name not in {"examples", "scripts"}):
        raise ValueError("示例入口无效")
    args = [arg.replace("$S", str(folder)) for arg in shlex.split(demo["args"])]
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
    # Keep the router independently installable and its option parser in one place.
    if argv and argv[0] in ("list", "route", "msagent"):
        cmd = [sys.executable, "-B", str(ROUTER / "scripts/route.py")]
        if argv[0] != "route":
            cmd.extend(["--catalog", "native" if argv[0] == "list" else "msagent"])
        return subprocess.run(cmd + argv[1:]).returncode
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="列出本仓 Skill，支持 --domain")
    sub.add_parser("route", help="按问题、--kind 和 --artifact 选工具")
    sub.add_parser("msagent", help="列出上游可选工具，支持 --msagent-root")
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
        if args.command == "demo":
            return subprocess.run(demo_command(NATIVE[args.name], SKILLS / args.name)).returncode
        install(args)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
