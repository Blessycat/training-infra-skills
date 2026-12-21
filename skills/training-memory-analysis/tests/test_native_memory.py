import gzip
import json
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL / "scripts"))
import plain_data


class Allocator(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "dump_snapshot.pickle"
        self.example = json.loads((SKILL / "examples/memory.json").read_text())
        self.example["segments"][0]["address"] = 1024
        blocks = self.example["segments"][0]["blocks"]
        blocks[0]["frames"] = [{"filename": "/tmp/job/model.py", "name": "forward", "line": 19}]
        self.example["device_traces"] = [[
            {"action": "free_completed", "addr": 9999, "size": 256},
            {"action": "oom", "size": 4096, "device_free": 37},
            {"action": "snapshot"}]]
        self.source.write_bytes(pickle.dumps(self.example))

    def cli(self, *args, code=0):
        p = subprocess.run([sys.executable, "-B", str(SKILL / "scripts/inspect_memory.py"),
                            *map(str, args), "--json"], capture_output=True, text=True, cwd=self.root)
        self.assertEqual(p.returncode, code, p.stderr)
        self.assertNotIn("Traceback", p.stderr)
        return json.loads(p.stdout) if not code else p.stderr

    def test_snapshot_and_rolling_peak(self):
        data = self.cli(self.root)
        self.assertEqual(data["before"]["history"]["retained_window_active_peak"]["bytes"], 896)
        self.assertEqual(data["before"]["history"]["oom"][0]["device_free_bytes"], 37)
        self.assertEqual(data["before"]["active_sites"][0]["frames"], ["model.py:19:forward"])
        self.assertEqual(data["before"]["active_bytes_without_frames"], 128)
        after = self.root / "second.pickle.gz"
        self.example["device_traces"][0][0] = {"action": "alloc", "addr": 128, "size": 32}
        with gzip.open(after, "wb") as out:
            pickle.dump(self.example, out)
        r = self.cli(self.source, "--after", after)
        self.assertFalse(any(r["delta"].values()))
        self.assertIsNone(r["after"]["history"]["retained_window_active_peak"])
        self.cli(self.root, code=2)

    def test_deny_object_and_truncated_stream(self):
        for data in (pickle.dumps(range(7)), pickle.dumps([]) + b"garbage", b"\x80\x04"):
            self.source.write_bytes(data)
            self.cli(self.source, code=2)
        self.source.write_bytes(b" " * (1024*1024+1))
        with self.assertRaises(ValueError):
            plain_data.read(self.source, 1)

    def test_cuda_message(self):
        path = self.root / "stderr.log"
        path.write_text("[rank7] CUDA out of memory. Tried to allocate 1.50 GiB. GPU 2 has a "
                        "total capacity of 20.00 GiB of which 9.00 MiB is free.\n")
        event, = self.cli(path)["oom_logs"]
        self.assertEqual((event["rank"], event["device"]), (7, 2))
        self.assertEqual(event["requested_bytes"], 1536*2**20)
        self.assertEqual(event["free_bytes"], 9*2**20)
        self.cli(path, "--device", 1, code=2)

    def test_history_survives_missing_segment_list(self):
        self.example["segments"] = []
        self.source.write_bytes(pickle.dumps(self.example))
        before = self.cli(self.source)["before"]
        self.assertIsNone(before["totals"])
        self.assertIsNone(before["history"]["retained_window_active_peak"])
        self.assertEqual(before["history"]["oom"][0]["requested_bytes"], 4096)
