import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/sweep.py"
EXAMPLE = ROOT / "examples"
sys.path.insert(0, str(ROOT / "scripts"))
import sweep as target


class NcclSweepTests(unittest.TestCase):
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
        self.assertEqual(data["schema"], "training-nccl-sweep/v1")
        return data

    def test_modes_and_missing(self):
        r = self.invoke(EXAMPLE / "before.json", EXAMPLE / "after.json")
        self.assertEqual(len(r["pairs"]), 6)
        self.assertEqual([round(x["bus_change_pct"]) for x in r["pairs"] if x["bus_change_pct"] is not None],
                         [0, -25])

    def test_unsafe_data_and_failures(self):
        p = self.tmp / "a.json"
        a = json.loads((EXAMPLE / "after.json").read_text())
        a["env"] = ["SYNTHETIC_VALUE"]
        a["results"][0]["out_of_place"]["nwrong"] = 1
        a["results"][0]["in_place"]["nwrong"] = None
        p.write_text(json.dumps(a))
        r = self.invoke(EXAMPLE / "before.json", p)
        self.assertNotIn("SYNTHETIC_VALUE", json.dumps(r))
        self.assertTrue(all(row["bus_change_pct"] is None for row in r["pairs"]))
        self.assertEqual(r["pairs"][1]["after"]["status"], "incorrect")
        a["args"] = ["all_gather_perf"]
        p.write_text(json.dumps(a))
        self.invoke(EXAMPLE / "before.json", p, code=2)
