import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/spikes.py"
EXAMPLE = ROOT / "examples"
sys.path.insert(0, str(ROOT / "scripts"))
import spikes as target


class LossSpikeTests(unittest.TestCase):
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
        self.assertEqual(data["schema"], "training-numerics-debug/spikes/v1")
        return data

    def test_causal(self):
        r = self.invoke(EXAMPLE / "metrics.csv", "--metric", "grad_norm", "--history", 3, "--factor", 4)
        self.assertEqual(r["events"][0]["baseline"], 1)
        self.assertEqual(r["events"][1]["kind"], "nonfinite")
        self.assertEqual(r["events"][0]["step"], 23)

    def test_tensorboard(self):
        path = self.tmp / "test.csv"
        path.write_text("Wall time,Step,Value\n100,1,0\n110,2,5\n")
        params = [path, "--metric", "Value", "--history", 1, "--factor", 3]
        self.assertFalse(self.invoke(*params)["events"])
        self.assertEqual(self.invoke(*params, "--absolute", 3)["events"][0]["kind"], "absolute")
        path.write_text("Step,Value\n1,5\n1,6\n")
        self.invoke(*params, code=2)

    def test_ambiguous_header_and_truncated_row(self):
        path = self.tmp / "bad.csv"
        for sample in ["step,loss,loss\n1,2,3\n", "step,loss,norm\n1,2\n", 'step,loss\n1,"3\n']:
            path.write_text(sample)
            self.invoke(path, "--metric", "loss", "--history", 1, "--factor", 2, code=2)

    def test_nonfinite_scan_has_no_implicit_threshold(self):
        p = self.tmp / "metrics.jsonl"
        rows = [{"update": k, "score": v} for k, v in enumerate((0, 100, "NaN", 0, "-inf"))]
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        args = [p, "--metric", "score", "--step-field", "update"]
        r = self.invoke(*args)
        self.assertEqual([e["step"] for e in r["events"]], [2, 4])
        self.assertEqual(r["relative_checked"], 0)
        self.assertEqual(self.invoke(*args, "--absolute", 99)["events"][0]["step"], 1)
        self.invoke(*args, "--factor", 3, code=2)
        self.invoke(*args, "--history", 2, code=2)

    def test_independent_streams_and_reset(self):
        p = self.tmp / "metrics.csv"
        p.write_text("trial,rank,step,loss\nA,0,1,1\nA,1,1,100\nA,0,2,NaN\nA,1,2,400\n"
                     "A,0,3,1000\nB,1,1,2000\nB,1,2,2500\n")
        args = [p, "--metric", "loss", "--history", 1, "--factor", 3]
        self.invoke(*args, code=2)
        r = self.invoke(*args, "--group-by", "trial", "--group-by", "rank")
        self.assertEqual(r["series"], 3)
        self.assertEqual([e["line"] for e in r["events"]], [4, 5])
        self.assertEqual(r["events"][1]["group"], {"trial": "A", "rank": "1"})
        self.assertEqual(r["events"][1]["previous"]["line"], 3)
        self.assertEqual(r["events"][1]["baseline"], 100)
        self.assertEqual(r["relative_checked"], 2)

    def test_ambiguous_keys(self):
        path = self.tmp / "points.ndjson"
        path.write_text('{"step": 1, "loss": 2, "loss": 3}\n')
        self.invoke(path, "--metric", "loss", code=2)
        path.write_text('{"step": 2, "Step": 4, "loss": 3}\n')
        self.invoke(path, "--metric", "loss", code=2)
        self.assertEqual(self.invoke(path, "--metric", "loss", "--step-field", "Step")["points"], 1)
