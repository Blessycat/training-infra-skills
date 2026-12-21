import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/numeric.py"
EXAMPLE = ROOT / "examples"
sys.path.insert(0, str(ROOT / "scripts"))
import numeric as target


class NumericsDiffTests(unittest.TestCase):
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
        self.assertEqual(data["schema"], "training-numerics-debug/tensors/v1")
        return data

    def test_backward(self):
        r = self.invoke(EXAMPLE / "ref.jsonl", EXAMPLE / "new.jsonl", "--atol", 0, "--rtol", 0.001)
        self.assertEqual(r["matched"], 1)
        self.assertEqual(r["first_issue"]["key"][4], "backward")
        self.assertEqual(r["first_issue"]["element"], 1)

    def test_do_not_repair_misalignment(self):
        path = EXAMPLE / "ref.jsonl"
        other = self.tmp / "trace"
        for field, value in [("phase", "backward"), ("input_id", "other"), ("dtype", "bf16")]:
            row = json.loads(path.read_text().splitlines()[0])
            row[field] = value
            other.write_text(json.dumps(row))
            r = self.invoke(path, other, "--atol", 0, "--rtol", 0)
            self.assertEqual(r["first_issue"]["kind"], "alignment")

    def test_thresholds(self):
        p = EXAMPLE / "ref.jsonl"
        self.assertEqual(self.invoke(p, p, "--atol", 0, "--rtol", 0)["matched"], 3)
        self.invoke(p, p, "--atol", "nan", "--rtol", 0, code=2)
