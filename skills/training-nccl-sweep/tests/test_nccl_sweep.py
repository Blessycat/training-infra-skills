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

    def test_stdout(self):
        log = self.tmp / "measure.log"
        log.write_text("# Collective test starting: ./build/all_reduce_perf\n"
                       "# nThread 1 nGpus 8 warmup iters: 5 iters: 20 agg iters: 1 validation: 1 graph: 0\n"
                       "# size count type redop root time algbw busbw #wrong time algbw busbw #wrong\n"
                       "# (B) (elements) (us) (GB/s) (GB/s) (us) (GB/s) (GB/s)\n"
                       "4096 1024 float sum -1 15.0 0.3 0.5 0 13.0 0.4 0.55 N/A\n"
                       "# Out of bounds values : 0 OK\n")
        data = self.invoke(log)
        self.assertEqual(len(data["rows"]), 2)
        self.assertEqual(data["config"]["iterations"], 20)
        self.assertEqual({row["status"] for row in data["rows"]}, {"unchecked", "valid"})
        other = self.tmp / "after.log"
        other.write_text(log.read_text().replace("0.5 0", "0.25 0"))
        pairs = self.invoke(log, other)["pairs"]
        self.assertEqual(pairs[1]["bus_change_pct"], -50)
        self.assertIsNone(pairs[0]["bus_change_pct"])
        other.write_text(log.read_text().replace("validation: 1", "validation: 0"))
        self.assertTrue(all(r["bus_change_pct"] is None for r in self.invoke(log, other)["pairs"]))

    def test_legacy_stdout(self):
        log = self.tmp / "test.out"
        log.write_text("# size count type redop root time algbw busbw #wrong i_min i_max i_p99 i_cv% "
                       "time algbw busbw #wrong i_min i_max i_p99 i_cv%\n"
                       "4096 1024 float sum -1 15 4 5 1 10 14 14 2 13 5 6 0 10 14 14 2\n")
        self.invoke(log, log, code=2)
        report = self.invoke(log, log, "--program", "all_gather_perf")
        self.assertEqual(report["pairs"][0]["before"]["us"], 13)
        self.assertIsNone(report["pairs"][1]["bus_change_pct"])
        log.write_text(log.read_text().replace("time", "cputime"))
        self.invoke(log, code=2)
