import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SKILL = Path(__file__).resolve().parents[1]


def event(name, a, d, cat="user_annotation", **args):
    return dict(ph="X", name=name, ts=a, dur=d, pid=301, tid=19, cat=cat, args=args)


class NativeTrace(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name) / "worker.pt.trace.json.gz"
        pair = {"correlation": 137, "External id": 92}
        self.events = [event("ProfilerStep#3", 2, 80),
                       event("FSDP::forward_prefetch for layers.1", 3, 63),
                       event("FSDP::all_gather (layers.1)", 6, 52),
                       event("cudaLaunchKernel", 22, 1, cat="cuda_runtime", **pair),
                       event("ncclDevKernel_AllGather_RING", 48, 70, cat="kernel", device=0, **pair)]

    def cli(self, *args, code=0):
        with gzip.open(self.file, "wt") as out:
            json.dump({"traceEvents": self.events}, out)
        p = subprocess.run([sys.executable, "-B", str(SKILL / "scripts/analyze_profile.py"),
                            str(self.file), *args, "--json"], text=True, capture_output=True)
        self.assertEqual(p.returncode, code, p.stderr)
        return json.loads(p.stdout) if not code else None

    def test_inventory_and_direct_join(self):
        self.assertEqual(self.cli("--inspect")["host_processes"]["301"]["steps"], [3])
        r = self.cli("--step", "3")
        link, = r["fsdp2"]["kineto_links"]["linked"]
        self.assertEqual((link["launch_event"], link["kernel_event"]), (3, 4))
        self.assertEqual(link["in_window_ns"], 34000)
        self.assertEqual(link["prefetch_marker"], "forward_prefetch")
        self.assertNotIn("metrics", r)

    def test_no_nearest_neighbor_fallback(self):
        self.events[-1]["args"]["External id"] += 1
        links = self.cli("--step", "3")["fsdp2"]["kineto_links"]
        self.assertFalse(links["linked"])
        self.assertEqual(links["unresolved"]["missing_or_ambiguous_launch"], 1)
        self.events[-1]["args"]["External id"] -= 1
        self.events.append(self.events[2])
        self.assertFalse(self.cli()["fsdp2"]["kineto_links"]["linked"])
        self.cli("--rank", "0", code=2)

    def test_custom_step_does_not_imply_backend_or_module(self):
        self.events[0]["name"] = "work[3"
        self.assertEqual(self.cli("--inspect", "--step-prefix", "work[")["host_processes"]["301"]["steps"], [3])
        report = self.cli("--step-prefix", "work[", "--step", "3")
        self.assertEqual(report["fsdp2"]["evidence"]["level"], "module_links")
        self.assertEqual(report["fsdp2"]["evidence"]["named"], 1)
        self.events = [self.events[0], self.events[-1], event("FSDP::custom", 10, 20)]
        inv = self.cli("--inspect", "--step-prefix", "work[")
        self.assertFalse(inv["recognized_host_scopes"])
        self.assertEqual(inv["host_processes"]["301"]["unsupported_markers"], 1)
        self.cli("--step-prefix", "work[", "--step", "3", code=2)
        self.events.append(event("FSDP::all_gather (block)", 12, 30))
        ev = self.cli("--step-prefix", "work[", "--step", "3")["fsdp2"]["evidence"]
        self.assertEqual((ev["level"], ev["named"], ev["without_module"]), ("host_only", 0, 1))
