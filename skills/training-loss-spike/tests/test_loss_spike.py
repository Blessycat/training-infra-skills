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
        self.assertEqual(data["schema"], "training-loss-spike/v1")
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
