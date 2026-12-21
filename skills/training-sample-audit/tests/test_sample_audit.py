import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/samples.py"
EXAMPLE = ROOT / "examples"
sys.path.insert(0, str(ROOT / "scripts"))
import samples as target


class SampleAuditTests(unittest.TestCase):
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
        self.assertEqual(data["schema"], "training-sample-audit/v1")
        return data

    def test_redistribute(self):
        r = self.invoke(EXAMPLE / "a.jsonl", EXAMPLE / "b.jsonl", "--dp-a", 2, "--dp-b", 2)
        self.assertEqual(r["updates"][0]["status"], "redistributed")
        self.assertEqual(r["first_changed"], 21)
        self.assertEqual(r["updates"][1]["extra"], 1)

    def test_duplicate_and_gaps(self):
        x = self.tmp / "a"
        line = '{"update":0, "dp":0, "ids":["x","x"]}\n'
        x.write_text(line)
        r = self.invoke(x, x, "--dp-a", 1, "--dp-b", 2)
        self.assertEqual(r["incomplete"], [0])
        x.write_text(line * 2)
        self.invoke(x, x, "--dp-a", 1, "--dp-b", 1, code=2)

    def test_missing_tail_on_both_sides(self):
        sample = EXAMPLE / "a.jsonl"
        pair = [sample, sample, "--dp-a", 2, "--dp-b", 2]
        self.assertFalse(self.invoke(*pair, "--micro-a", 1, "--micro-b", 1)["incomplete"])
        got = self.invoke(*pair, "--micro-a", 2, "--micro-b", 2)
        self.assertEqual(got["incomplete"], [20, 21])
        self.assertIsNone(got["first_changed"])
        self.invoke(*pair, "--micro-a", 0, code=2)
