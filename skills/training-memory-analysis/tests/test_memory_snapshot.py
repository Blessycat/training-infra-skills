import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/memory.py"
EXAMPLE = ROOT / "examples"
sys.path.insert(0, str(ROOT / "scripts"))
import memory as target


class MemorySnapshotTests(unittest.TestCase):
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
        self.assertEqual(data["schema"], "training-memory-analysis/v1")
        return data

    def test_partition(self):
        p = EXAMPLE / "memory.json"
        r = self.invoke(p, "--device", 0, "--after", p)
        self.assertEqual(r["before"]["inactive_whole"], 256)
        self.assertEqual(r["before"]["inactive_mixed"], 384)
        self.assertEqual(r["before"]["active_awaiting_free"], 128)
        self.assertFalse(any(r["delta"].values()))

    def test_truncated(self):
        p = EXAMPLE / "memory.json"
        data = json.loads(p.read_text())
        data["segments"][0]["total_size"] += 1
        out = self.tmp / "bad"
        out.write_text(json.dumps(data))
        self.invoke(out, "--device", 0, code=2)
        self.invoke(p, "--device", 1, code=2)
