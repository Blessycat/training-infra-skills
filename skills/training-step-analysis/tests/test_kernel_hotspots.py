import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/kernels.py"
EXAMPLE = ROOT / "examples"
sys.path.insert(0, str(ROOT / "scripts"))
import kernels as target


class KernelHotspotsTests(unittest.TestCase):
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
        self.assertEqual(data["schema"], "training-step-analysis/kernels/v1")
        return data

    def test_conservation(self):
        r = self.invoke(EXAMPLE / "kernels.json", "--device", 0)
        self.assertEqual(r["shared_us"], 40)
        self.assertEqual(r["covered_us"], 130)
        self.assertEqual(r["kernels"][0]["sum_us"], 120)
        self.assertEqual(r["kernels"][0]["union_us"], 100)
        self.assertEqual(r["kernels"][0]["exclusive_us"], 60)

    def test_window(self):
        path = EXAMPLE / "kernels.json"
        self.assertEqual(self.invoke(path, "--device", 0, "--window-us", 70, 90)["shared_us"], 20)
        self.invoke(path, "--device", 1, code=2)

    def test_streamed_gzip_fractional_timestamps_and_truncation(self):
        import gzip
        p = self.tmp / "chunked.json.gz"
        payload = json.loads((EXAMPLE / "kernels.json").read_text())
        for record in payload["traceEvents"]:
            record["ts"] += 0.125
        payload["traceEvents"].insert(0, {"name": "context", "args": {"padding": "x" * 310000}})
        raw = json.dumps(payload).encode()
        p.write_bytes(gzip.compress(raw))
        result = self.invoke(p, "--device", 0)
        self.assertEqual(result["covered_us"], 130)
        p.write_bytes(gzip.compress(raw[:-1]))
        self.invoke(p, "--device", 0, code=2)
        p.write_bytes(gzip.compress(raw)[:-6])
        self.invoke(p, "--device", 0, code=2)
