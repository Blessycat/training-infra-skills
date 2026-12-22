"""Find places worth reading in unfamiliar training code. Never import, execute or print source."""
import ast
from pathlib import Path
import os
import re

from native_logs import SKIP


# A call name is a navigation aid, never proof that a path ran or a backend was used.
KINDS = {
    "entry": {"main", "train", "fit", "training_function", "train_step", "run_training"},
    "config": {"parse_args", "parse_known_args", "get_config", "load_config", "getenv",
               "from_pretrained", "read_config", "safe_load", "exec"},
    "distributed": {"init_process_group", "new_group", "init_device_mesh", "init_distributed",
                    "set_device", "fully_shard", "DistributedDataParallel", "Accelerator", "prepare"},
    "data": {"DataLoader", "DistributedSampler", "get_batch", "load_dataset", "get_dataloaders"},
    "update": {"backward", "step", "optimizer_step", "apply_gradients", "zero_grad", "clip_grad_norm_"},
    "schedule": set(),
    "state": {"load_state_dict", "save_checkpoint", "load_checkpoint", "save", "load", "restore", "save_state"},
    "report": {"log_metrics", "add_scalar", "record_function", "log", "print", "info"},
}
LOOKUP = {item: kind for kind, items in KINDS.items() for item in items}
MANIFESTS = {"environment.yml", "requirements.txt", "pyproject.toml", "uv.lock", "setup.py", "Dockerfile"}
LIMIT_FILES, LIMIT_BYTES, LIMIT_SITES = 96, 6 * 2**20, 160


def site(node):
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return ("entry", node.name) if node.name in KINDS["entry"] else None
    if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
        test = node.test
        if (isinstance(test.left, ast.Name) and test.left.id == "__name__"
                and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)
                and isinstance(test.comparators[0], ast.Constant) and test.comparators[0].value == "__main__"):
            return "entry", "__main__"
    if isinstance(node, ast.Call):
        func = node.func
        leaf = getattr(func, "attr", getattr(func, "id", ""))
        if leaf in LOOKUP:
            # Do not unparse arguments, which can contain confidential data.
            owner = getattr(getattr(func, "value", None), "id", "")
            if not owner:
                owner = getattr(getattr(func, "value", None), "attr", "")
            kind = "schedule" if leaf == "step" and "schedul" in owner.lower() else LOOKUP[leaf]
            return kind, (owner + "." if owner else "") + leaf
    return None


def paths(root):
    # Stop directory enumeration too, including projects with many generated files.
    scanned = 0
    for folder, dirs, files in os.walk(root):
        parent = Path(folder)
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in SKIP
                         and d not in {"build", "dist", "vendor"} and not (parent / d).is_symlink())
        for name in sorted(files):
            scanned += 1
            if scanned > 4096:
                yield None
                return
            if name.startswith("."):
                continue
            path = parent / name
            if not path.is_symlink() and path.is_file():
                yield path


def review(project, entry=None):
    """Return paths, line numbers and symbols only. Source matches are not runtime observations."""
    root = project if project.is_dir() else project.parent
    if entry:
        chosen = entry.resolve()
        if not chosen.is_relative_to(root) or not chosen.is_file() or chosen.suffix != ".py":
            raise ValueError("--entry 需要工程内可读取的 Python 入口文件")
        candidates = (chosen,)
    else:
        candidates = paths(root) if project.is_dir() else (project,)
    manifest, sources, launchers, skipped = [], [], [], []
    limited = False
    for p in candidates:
        if p is None:
            limited = True
            break
        if p.name in MANIFESTS or p.name.startswith("requirements") and p.suffix == ".txt":
            manifest.append(str(p))
        elif p.suffix == ".py":
            sources.append(p)
        elif p.suffix in {".sh", ".bash", ".slurm", ".sbatch"}:
            launchers.append(str(p))
    sites = []
    total = read = 0
    sources.sort(key=lambda p: (not re.search("train|main|runner|engine|launch", p.name, re.I),
                                len(p.parts), str(p)))
    for path in sources[:LIMIT_FILES]:
        if len(sites) >= LIMIT_SITES:
            limited = True
            break
        try:
            size = path.stat().st_size
            if size > 2**20 or total + size > LIMIT_BYTES:
                skipped.append(dict(file=str(path), reason="size"))
                continue
            total += size
            tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        except (OSError, SyntaxError, ValueError, RecursionError) as exc:
            skipped.append(dict(file=str(path), reason=type(exc).__name__))
            continue
        read += 1
        local = []
        for node in ast.walk(tree):
            hit = site(node)
            if hit:
                local.append(dict(file=str(path), line=node.lineno, kind=hit[0], symbol=hit[1]))
        local.sort(key=lambda x: x["line"])
        available = LIMIT_SITES - len(sites)
        limited |= len(local) > available
        sites.extend(local[:available])
    limited |= len(sources) > LIMIT_FILES or len(manifest) > 24 or len(launchers) > 24
    return dict(files_read=read, python_candidates=len(sources), sites=sites,
                manifests=manifest[:24], launchers=launchers[:24], skipped=skipped[:12],
                partial=bool(skipped) or limited)


def describe(inventory):
    details = []
    for label, key in (("环境清单", "manifests"), ("启动候选", "launchers")):
        for name in inventory[key][:3]:
            details.append(f"{label}　{name}")
    for key, label in zip(KINDS, ("入口", "配置", "分布式", "数据", "更新", "调度器", "状态", "记录")):
        matches = [p for p in inventory["sites"] if p["kind"] == key]
        for p in matches[:2]:
            details.append(f"源码候选 {label}　{p['file']}:{p['line']}　{p['symbol']}")
    return details
