import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/analyze.py"


def event(name, start, duration, cat="user_annotation", device=None):
    return dict(name=name, ts=start, dur=duration, pid=123, tid=4, ph="X", cat=cat,
                args={} if device is None else {"device": device})


class Windows(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.trace = self.root / "worker.pt.trace.json.gz"
        self.events = [event("ProfilerStep#3", 0, 100), event("ProfilerStep#4", 100, 100),
                       event("enumerate(DataLoader)#_SingleProcessDataLoaderIter.__next__", 10, 70, "cpu_op"),
                       event("gemm", 0, 40, "kernel", 0), event("ncclDevKernel", 30, 20, "kernel", 0),
                       event("Memcpy", 60, 10, "gpu_memcpy", 0), event("gemm", 90, 20, "kernel", 0)]

    def run_script(self, *args, code=0):
        with gzip.open(self.trace, "wt") as source:
            json.dump({"traceEvents": self.events}, source)
        p = subprocess.run([sys.executable, "-B", str(SCRIPT), str(self.root), *args, "--json"],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, code, p.stderr)
        self.assertNotIn("Traceback", p.stderr)
        return json.loads(p.stdout)["windows"] if not code else None

    def test_overlap_with_loader_and_boundary(self):
        first, second = self.run_script()
        self.assertEqual(first["host_next_without_device_us"], 20)
        self.assertEqual(first["device"]["comm_other_overlap_us"], 10)
        self.assertEqual(first["device"]["comm_without_other_kernel_us"], 10)
        self.assertEqual(first["device"]["covered_us"], 70)
        self.assertEqual(first["device"]["hot"][0]["exclusive_us"], 40)
        self.assertEqual(second["device"]["covered_us"], 10)
        self.assertIsNone(second["host_next_us"])

    def test_partial_and_multi(self):
        self.events.append(event("gemm2", 15, 5, "kernel", 1))
        self.run_script(code=2)
        self.assertEqual(self.run_script("--device", "1", "--step", "3")[0]["device"]["covered_us"], 5)
        self.events = self.events[:3]
        result = self.run_script("--step", "3")[0]
        self.assertIsNone(result["device"])
        self.assertIsNone(result["host_next_without_device_us"])
        self.events.append(self.events[0])
        self.run_script(code=2)

    def test_kernel_only(self):
        self.events = self.events[3:]
        result, = self.run_script()
        self.assertIsNone(result["step"])
        self.assertEqual(result["device"]["covered_us"], 80)
        self.run_script("--step", "3", code=2)

    def test_application_markers_are_literal(self):
        self.events = [event("update.[3", 10, 100), event("enqueue", 5, 15),
                       event("enqueue", 30, 30), event("exchange[v2]", 50, 50, "kernel", 1),
                       event("other", 70, 20, "kernel", 1)]
        args = ["--step-prefix", "update.[", "--input-marker", "enqueue", "--comm-kernel", "exchange[v2]"]
        w, = self.run_script(*args, "--step", "3")
        self.assertEqual(w["host_next_us"], 40)
        self.assertEqual(w["device"]["communication_us"], 50)
        self.assertEqual(w["device"]["comm_other_overlap_us"], 20)
        self.assertEqual(w["host_next_without_device_us"], 30)
        self.run_script("--step-prefix", "update.*", code=2)
        self.run_script("--step-prefix", "", code=2)
        self.run_script("--inspect", "--device", "1", code=2)
