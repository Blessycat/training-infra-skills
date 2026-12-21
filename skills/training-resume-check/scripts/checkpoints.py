"""Offline state readers for PyTorch, filesystem DCP and Hugging Face Trainer."""
import json
from pathlib import Path
import pickle
import re

import dcp
from state_digest import digest


ALIASES = {
    "model": ("model", "model_state_dict", "model_state", "state_dict", "module", "weights"),
    "optimizer": ("optimizer", "optimizer_state", "optimizer_state_dict", "optim", "optimizers"),
    "scheduler": ("scheduler", "lr_scheduler", "lr_schedulers", "schedulers", "scheduler_state_dict"),
    "scaler": ("scaler", "grad_scaler", "loss_scaler", "amp_scaler"),
    "rng": ("rng", "rng_state", "rng_states", "torch_rng_state", "cuda_rng_state", "random_state"),
    "data": ("data", "cursor", "dataloader", "data_loader", "dataloader_state_dict", "sampler",
             "sampler_state", "data_state", "consumed_samples", "consumed_tokens"),
    "progress": ("progress", "train_state", "training_state", "trainer_state", "step", "iteration", "global_step",
                 "world_size", "microstep"),
}
SECTION = {v: k for k, values in ALIASES.items() for v in values}
STEP_KEYS = {"step", "global_step", "iteration", "train_state.step", "training_state.step",
             "trainer_state.global_step", "progress.step"}


def load(source):
    import torch
    version = re.match(r"(\d+)\.(\d+)", torch.__version__)
    if not version or tuple(map(int, version.groups())) < (2, 6):
        raise ValueError("使用受维护且支持 weights_only 的 PyTorch 2.6+ 环境")
    options = dict(map_location="cpu", weights_only=True)
    if isinstance(source, Path):
        with source.open("rb") as stream:
            if stream.read(4) == b"PK\x03\x04":
                options["mmap"] = True
    try:
        return torch.load(source, **options)
    except (pickle.UnpicklingError, RuntimeError, EOFError, TypeError, AttributeError) as exc:
        raise ValueError("无法以 weights_only 读取该状态，请在原训练环境使用采集器") from exc


def numeric(value):
    if hasattr(value, "numel") and value.numel() == 1:
        value = value.item()
    return value if type(value) is int and value >= 0 else None


def safe_child(path, root):
    if not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"缺少文件或引用到目录外 {path.name}")
    return path


def tensor_files(path):
    """Read one Safetensors tensor at a time. Do not compare file serialization bytes."""
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as f:
        for name in f.keys():
            yield name, f.get_tensor(name)


class State:
    def __init__(self, path):
        self.source = str(path)
        self.format = None
        self.step = None
        self.world = None
        self.values = {}
        self.notes = []
        self.layout = {}
        self.files = []

    def add(self, name, value, offset=None, section=None):
        root = name.split(".", 1)[0]
        group = section or SECTION.get(root, "other")
        key = name if offset is None else name + "@" + str(offset)
        if name in STEP_KEYS and numeric(value) is not None:
            if self.step is not None and self.step != numeric(value):
                raise ValueError("同一检查点中有冲突的步号")
            self.step = numeric(value)
        if name in {"world_size", "train_state.world_size"}:
            self.world = numeric(value)
        sink = self.values.setdefault(group, {})
        if key in sink:
            raise ValueError(f"重复状态键 {name}")
        sink[key] = digest(value)
        if offset is not None:
            self.layout.setdefault(name, []).append((offset, tuple(value.shape)))

    def state_dict(self, obj, section=None):
        if not isinstance(obj, dict) or not obj:
            if section:
                self.add(section, obj, section=section)
                return
            raise ValueError("需要非空 PyTorch 状态字典")
        if section is None and all(hasattr(v, "dtype") and hasattr(v, "shape") for v in obj.values()) and not (
                set(obj) & STEP_KEYS):
            section = "model"
        for key, value in obj.items():
            if not isinstance(key, str):
                if section is None:
                    raise ValueError("状态字典顶层键需要字符串")
                key = str(key)
            if section:
                self.add(section + "." + key, value, section=section)
            elif isinstance(value, dict) and key in SECTION and value:
                group = SECTION[key]
                prefix = group if group in {"model", "optimizer", "scheduler", "scaler"} else key
                for item, part in value.items():
                    self.add(f"{prefix}.{item}", part, section=group)
            else:
                self.add(key, value)

    def read_hf(self, folder):
        state = folder / "trainer_state.json"
        self.format = "trainer"
        if state.is_file():
            doc = json.loads(safe_child(state, folder).read_text(encoding="utf-8"))
            if not isinstance(doc, dict) or numeric(doc.get("global_step")) is None:
                raise ValueError("trainer_state.json 缺少有效 global_step")
            self.add("global_step", doc["global_step"])
            self.files.append(state.name)
        index = folder / "model.safetensors.index.json"
        files = {}
        if index.is_file():
            doc = json.loads(safe_child(index, folder).read_text(encoding="utf-8"))
            mapping = doc.get("weight_map") if isinstance(doc, dict) else None
            if not isinstance(mapping, dict) or not mapping:
                raise ValueError("Safetensors 索引缺少 weight_map")
            for name, relative in mapping.items():
                if not isinstance(relative, str) or not relative.endswith(".safetensors"):
                    raise ValueError("Safetensors 分片名无效")
                files.setdefault(safe_child(folder / relative, folder), set()).add(name)
            self.files.append(index.name)
        elif (folder / "model.safetensors").exists():
            files[safe_child(folder / "model.safetensors", folder)] = None
        if files and (folder / "pytorch_model.bin").exists():
            raise ValueError("同时含多套权重，请分别传入具体文件")
        for path, expected in files.items():
            self.files.append(path.name)
            observed = set()
            for name, tensor in tensor_files(path):
                self.add("model." + name, tensor)
                observed.add(name)
            if expected is not None and expected != observed:
                raise ValueError(f"{path.name} 与 weight_map 不符")
        for name, group in (("pytorch_model.bin", "model"), ("optimizer.pt", "optimizer"),
                            ("scheduler.pt", "scheduler"), ("scaler.pt", "scaler")):
            file = folder / name
            if file.is_file():
                self.state_dict(load(safe_child(file, folder)), group)
                self.files.append(name)
        for file in sorted(folder.glob("rng_state*.pth")):
            try:
                value = load(safe_child(file, folder))
                self.add(file.stem, value, section="rng")
                self.files.append(file.name)
            except ValueError:
                self.notes.append(f"{file.name} 含无法安全读取的状态，未验证 RNG")
        if not self.values:
            raise ValueError("目录没有可读取的 Trainer 状态")

    def report(self):
        return dict(path=self.source, format=self.format, step=self.step, world_size=self.world, files=self.files,
                    warnings=self.notes, sections={k: len(v) for k, v in self.values.items()})


def read(path, max_entry_mib):
    result = State(path)
    if not 1 <= max_entry_mib <= 65536:
        raise ValueError("--max-entry-mib 超出范围")
    if not path.exists():
        raise ValueError(f"输入路径不存在 {path}")
    if path.name == ".metadata" or path.suffix == ".distcp":
        path = path.parent
    if path.name == "trainer_state.json":
        path = path.parent
    if path.is_dir():
        if (path / ".metadata").is_file():
            result.format = "dcp"
            result.files = [".metadata", *sorted(p.name for p in path.glob("*.distcp"))]
            for name, offset, value in dcp.read(path, load, max_entry_mib * 2**20):
                result.add(name, value, offset)
            for key in result.layout:
                result.layout[key].sort()
            return result
        if any((path / file).is_file() for file in ("trainer_state.json", "model.safetensors",
                                                    "model.safetensors.index.json", "pytorch_model.bin")):
            result.read_hf(path)
            return result
        candidates = sorted(p for p in path.iterdir() if p.suffix in {".pt", ".pth", ".ckpt", ".safetensors"}
                            and p.is_file() and not p.is_symlink())
        if len(candidates) != 1:
            raise ValueError("请选择单个已完成的 Checkpoint 文件或含 .metadata 或 Trainer 状态的目录")
        path = candidates[0]
    if path.suffix == ".safetensors":
        result.format = "safetensors"
        for name, value in tensor_files(path):
            result.add("model." + name, value)
    elif path.suffix in {".pt", ".pth", ".ckpt", ".bin"}:
        result.format = "torch"
        result.state_dict(load(path))
    else:
        raise ValueError("不支持的检查点格式")
    result.files = [path.name]
    if not result.values:
        raise ValueError("状态为空")
    return result
