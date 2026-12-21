import gzip
import json
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest

SKILL = Path(__file__).resolve().parents[1]


class Incident(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def cli(self, *args, code=0):
        p = subprocess.run([sys.executable, "-B", str(SKILL / "scripts/incident.py"), *map(str, args), "--json"],
                           cwd=self.root, capture_output=True, text=True)
        self.assertEqual(p.returncode, code, p.stderr)
        self.assertNotIn("Traceback", p.stderr)
        return json.loads(p.stdout) if code == 0 else p.stderr

    def test_merged_log_gz(self):
        with gzip.open(self.root / "slurm-123.out.gz", "wt") as out:
            out.write("[rank0]: 2026-10-01T01:02:07Z NCCL watchdog timeout SeqNum=1124\n"
                      "[rank1]: 2026-10-01T01:02:01Z step: 24 loss: 1.2\n"
                      "[rank1]: 2026-10-01T01:02:02Z CUDA out of memory. Tried to allocate 40 MiB\n")
        self.assertIsNone(self.cli(self.root)["logs"]["first_observed"])
        result = self.cli(self.root, "--world-size", 2, "--clocks-aligned")["logs"]
        self.assertEqual(result["first_observed"]["kind"], "oom")
        self.assertEqual(result["first_observed"]["last_step"], 24)
        self.assertEqual(result["events"][-1]["seq"], 1124)
        partial = self.cli(self.root, "--world-size", 3, "--clocks-aligned")["logs"]
        self.assertEqual(partial["missing"], [2])
        self.assertIsNone(partial["first_observed"])

    def test_elastic(self):
        for i in (0, 1):
            path = self.root / f"job/attempt_{i}/2/error.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"message": {"message": "RuntimeError: failed",
                                                    "extraInfo": {"timestamp": "1729307771",
                                                                  "py_callstack": "FileNotFoundError: x"}}}))
        self.cli(self.root, code=2)
        event, = self.cli(self.root, "--attempt", 1)["logs"]["events"]
        self.assertEqual((event["rank"], event["local_rank"], event["kind"]), (None, 2, "input"))
        self.assertTrue(event["utc"])

    def test_flight_binary(self):
        for rank in (0, 1):
            data = json.loads((SKILL / f"examples/r{rank}.json").read_text())
            for item in data["entries"]:
                item["process_group"] = tuple(item["process_group"])
            (self.root / f"nccl_trace_rank_{rank}").write_bytes(pickle.dumps(data, protocol=2))
        fr = self.cli("--flight", self.root)["flight"]
        self.assertEqual(fr["differences"][0]["seq"], 33)
        self.assertEqual(fr["last_completed"]["0"], 32)
        self.assertEqual(self.cli("--flight", SKILL / "examples")["flight"]["checked"], 2)
        (self.root / "nccl_trace_rank_1").write_bytes(pickle.dumps(range(3)))
        self.cli("--flight", self.root, code=2)
