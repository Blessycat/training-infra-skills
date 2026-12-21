import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/batch.py"
EXAMPLE = ROOT / "examples"
sys.path.insert(0, str(ROOT / "scripts"))
import batch as target


class BatchCheckTests(unittest.TestCase):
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
        self.assertEqual(data["schema"], "training-batch-check/v1")
        return data

    def file(self, *batches):
        f = self.tmp / "data"
        f.write_text("".join(json.dumps(b) + "\n" for b in batches))
        return f

    def test_explicit_mask_and_no_assumed_values(self):
        p = EXAMPLE / "batches.jsonl"
        raw = self.invoke(p, "--field", "features", "--target", "labels")
        self.assertFalse(raw["affected"])
        checked = self.invoke(p, "--field", "features", "--target", "labels", "--mask", "valid")
        self.assertEqual([i["active_targets"] for i in checked["batches"]], [2, 0])
        self.assertEqual(checked["batches"][1]["issues"][0]["reason"], "no_active_targets")
        p = self.file(dict(x=["PRIVATE_SAMPLE"], y=[-100]))
        result = self.invoke(p, "--field", "x", "--target", "y")
        self.assertEqual(result["batches"][0]["active_targets"], 1)
        self.assertNotIn("PRIVATE_SAMPLE", json.dumps(result))
        self.assertEqual(self.invoke(p, "--field", "x", "--target", "y",
                                     "--ignore-index", -100)["batches"][0]["active_targets"], 0)

    def test_batch_axis_and_missing_values(self):
        p = self.file(dict(x=[[0, float("nan")], [None, 0]], aux=[42]))
        row = self.invoke(p, "--field", "x", "--field", "aux", "--field", "z")["batches"][0]
        self.assertEqual(row["shapes"]["x"], [2, 2])
        self.assertIsNone(row["active_targets"])
        self.assertEqual({x["reason"] for x in row["issues"]},
                         {"missing_or_not_array", "batch_axis", "null", "nonfinite"})

    def test_mask_layout_never_broadcast(self):
        fields = ["--field", "x", "--target", "y", "--mask", "m", "--allow-ragged"]
        y = [[1, 2], [3]]
        for mask in ([[1], [0, 1]], [[1, 2], [0]]):
            p = self.file(dict(x=[2, 4], y=y, m=mask))
            row = self.invoke(p, *fields)["batches"][0]
            self.assertIsNone(row["active_targets"])
            self.assertTrue(row["issues"])
        self.invoke(p, "--field", "x", "--mask", "m", code=2)

    def test_variable_size_and_tail_only_when_allowed(self):
        p = self.file(dict(x=[[1]]), dict(x=[[2, 3], [4]]), dict(x=[[5, 6]]))
        result = self.invoke(p, "--field", "x", "--batch-size", 2, "--allow-short-last", "--allow-ragged")
        self.assertEqual(result["affected"], 1)
        self.assertEqual(result["batches"][0]["issues"][0]["reason"], "unexpected_batch_size")
        self.assertEqual(self.invoke(p, "--field", "x", "--batch-size", 2)["affected"], 3)
