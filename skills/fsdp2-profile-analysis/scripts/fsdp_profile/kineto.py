"""Report direct Kineto launch correlations, independently from official Ascend exposure."""
from bisect import bisect_left
from collections import Counter, defaultdict
import re

from . import fsdp

OP = {"allgather": "all_gather", "reducescatter": "post_backward_reduce"}
COLL = re.compile(r"(?:nccl|rccl).*?(all_?gather|reduce_?scatter)", re.I)


def key_of(attrs):
    if not isinstance(attrs, dict):
        return None
    pair = attrs.get("correlation"), attrs.get("External id")
    if not all(type(v) is int and v > 0 for v in pair):
        return None
    return pair


def step_pattern(prefix):
    if not prefix.strip() or prefix.startswith("FSDP::"):
        raise ValueError("需要独立的非空训练步前缀")
    return re.compile(re.escape(prefix) + r"(\d+)")


def inventory(events, prefix="ProfilerStep#"):
    pattern = step_pattern(prefix)
    processes = defaultdict(lambda: {"steps": [], "fsdp_markers": 0, "unsupported_markers": 0})
    kernels = 0
    for event in events:
        name = event.get("name")
        if event.get("ph") != "X" or not isinstance(name, str):
            continue
        if event.get("cat") == "kernel":
            kernels += 1
            continue
        if name.startswith("FSDP::"):
            supported = fsdp.marker(0, 1, None, name)
            key = "fsdp_markers" if supported else "unsupported_markers"
            processes[str(event.get("pid"))][key] += 1
        elif (step := pattern.fullmatch(name)):
            processes[str(event.get("pid"))]["steps"].append(int(step[1]))
    return dict(source_kind="chrome_trace", host_processes=processes, kernel_records=kernels,
                step_prefix=prefix, recognized_host_scopes=any(p["fsdp_markers"] for p in processes.values()),
                note="标记名只用于筛选。设备通信和模块归属需要窗口内的发射关联")


class LaunchLinks:
    """Only accept a single runtime launch, a single enclosing FSDP call and a matching device op."""
    def __init__(self):
        self.launches = defaultdict(list)
        self.kernels = []

    def observe(self, index, event, interval):
        name, cat = event["name"], event.get("cat")
        fields = event.get("args", {})
        if cat == "cuda_runtime" and name.startswith(("cudaLaunchKernel", "cudaLaunchCooperativeKernel")):
            key = key_of(fields)
            if key and "pid" in event and "tid" in event:
                self.launches[key].append((index, str(event["pid"]), event["tid"], *interval(event)))
        elif cat == "kernel":
            match = COLL.search(name)
            if not match:
                return
            op = OP[match[1].lower().replace("_", "")]
            device = fields.get("device") if isinstance(fields, dict) else None
            self.kernels.append((index, op, device, key_of(fields), *interval(event)))

    def report(self, pid, markers, start, end):
        pending, dropped = defaultdict(list), Counter()
        uses = Counter(item[3] for item in self.kernels)
        for index, op, device, key, a, b in self.kernels:
            if b <= start or a >= end or a >= b:
                continue
            if not key or type(device) is not int or device < 0:
                dropped["missing_device_or_key"] += 1
                continue
            if uses[key] != 1 or len(self.launches.get(key, ())) != 1:
                dropped["missing_or_ambiguous_launch"] += 1
                continue
            launch, host, thread, begin, stop = self.launches[key][0]
            if pid != host or a < begin or stop <= begin:
                dropped["process_or_time_mismatch"] += 1
                continue
            pending[thread].append((begin, stop, index, launch, key, op, device, a, b))
        linked = []
        for thread, items in pending.items():
            items.sort()
            times = [r[0] for r in items]
            scopes, prefetch = defaultdict(list), defaultdict(list)
            for m in markers:
                if m.thread != thread or m.kind not in (
                        "all_gather", "post_backward_reduce", "forward_prefetch", "backward_prefetch"):
                    continue
                pos = bisect_left(times, m.start)
                while pos < len(items) and times[pos] < m.end:
                    if items[pos][1] <= m.end:
                        if m.kind == items[pos][5]:
                            scopes[pos].append(m)
                        elif m.kind.endswith("_prefetch"):
                            prefetch[pos].append(m)
                    pos += 1
            for pos, (begin, stop, index, launch, key, op, device, a, b) in enumerate(items):
                if len(scopes[pos]) != 1 or not scopes[pos][0].module:
                    dropped["missing_or_ambiguous_module"] += 1
                    continue
                scope = scopes[pos][0]
                hints = [m for m in prefetch[pos] if m.module == scope.module
                         and m.start <= scope.start and m.end >= scope.end and op == "all_gather"]
                linked.append(dict(module=scope.module, operation=op, device=device,
                                   prefetch_marker=hints[0].kind if len(hints) == 1 else None,
                                   launch_event=launch, kernel_event=index, correlation=key[0], external_id=key[1],
                                   start_ns=a, end_ns=b, in_window_ns=min(b, end)-max(a, start)))
        linked.sort(key=lambda r: (r["start_ns"], r["kernel_event"]))
        return dict(linked=linked, unresolved=dict(dropped), window_candidates=len(linked)+sum(dropped.values()))
