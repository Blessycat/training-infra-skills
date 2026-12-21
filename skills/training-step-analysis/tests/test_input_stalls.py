import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/loader.py"
EXAMPLE = ROOT / "examples"
sys.path.insert(0, str(ROOT / "scripts"))
import loader as target


class InputStallsTests(unittest.TestCase):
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
        self.assertEqual(data["schema"], "training-step-analysis/loader/v1")
        return data

    def test_clipping(self):
        r = self.invoke(EXAMPLE / "input.json")
        self.assertEqual([s["host_next_us"] for s in r["steps"]], [400, 100])
        self.assertEqual(r["longest"]["step"], 7)

    def test_missing_and_multi_thread(self):
        rows = json.loads((EXAMPLE / "input.json").read_text())["traceEvents"][:2]
        p = self.tmp / "trace"
        p.write_text(json.dumps(rows))
        self.assertIsNone(self.invoke(p)["longest"])
        rows[1]["tid"] = 2
        p.write_text(json.dumps(rows))
        self.invoke(p, code=2)

    def test_streamed_gzip_fractional_timestamps_and_truncation(self):
        import gzip
        p = self.tmp / "chunked.json.gz"
        payload = json.loads((EXAMPLE / "input.json").read_text())
        for record in payload["traceEvents"]:
            record["ts"] += 0.125
        payload["traceEvents"].insert(0, {"name": "context", "args": {"padding": "x" * 310000}})
        raw = json.dumps(payload).encode()
        p.write_bytes(gzip.compress(raw))
        result = self.invoke(p)
        self.assertEqual(result["longest"]["host_next_us"], 400)
        p.write_bytes(gzip.compress(raw[:-1]))
        self.invoke(p, code=2)
        p.write_bytes(gzip.compress(raw)[:-6])
        self.invoke(p, code=2)
