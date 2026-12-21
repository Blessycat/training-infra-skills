import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/triage.py"
EXAMPLE = ROOT / "examples"
sys.path.insert(0, str(ROOT / "scripts"))
import triage as target


class FailureTriageTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.tmp = Path(work.name)

    def invoke(self, *args, code=0):
        cmd = [sys.executable, "-B", str(SCRIPT), *map(str, args), "--json"]
        p = subprocess.run(cmd, text=True, capture_output=True, cwd=self.tmp)
        self.assertEqual(p.returncode, code, p.stderr)
        if code:
            self.assertFalse(p.stdout)
            self.assertNotIn("Traceback", p.stderr)
            return p.stderr
        data = json.loads(p.stdout)
        self.assertEqual(data["schema"], "training-failure-triage/v1")
        return data

    def test_cascade(self):
        r = self.invoke("0=" + str(EXAMPLE / "rank0.txt"), "1=" + str(EXAMPLE / "rank1.txt"),
                        "--world-size", 2, "--clocks-aligned")
        self.assertEqual(r["first_observed"]["kind"], "oom")
        self.assertEqual(r["first_observed"]["rank"], 1)

    def test_missing_and_unknown_clock(self):
        f = "0=" + str(EXAMPLE / "rank0.txt")
        r = self.invoke(f, "--world-size", 2, "--clocks-aligned")
        self.assertEqual(r["missing_ranks"], [1])
        self.assertIsNone(r["first_observed"])
        self.assertIsNone(self.invoke(f, "--world-size", 1)["first_observed"])
        self.invoke(f, f, "--world-size", 2, code=2)

    def test_lineage(self):
        path = self.tmp / "mixed"
        path.write_text("[rank3] HCCL timeout")
        self.invoke(f"0={path}", "--world-size", 1, code=2)
        path.write_text("2025-01-01T01:00:00Z HCCL timeout\n2025-01-01T00:00:01Z loss: NaN")
        self.assertIsNone(self.invoke(f"0={path}", "--world-size", 1, "--clocks-aligned")["first_observed"])
