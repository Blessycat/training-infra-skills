import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

SKILL = Path(__file__).resolve().parents[1]


class AllRanks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def cli(self, *args, code=0):
        p = subprocess.run([sys.executable, "-B", str(SKILL / "scripts/ranks.py"), *map(str, args), "--json"],
                           cwd=self.root, capture_output=True, text=True)
        self.assertEqual(p.returncode, code, p.stderr)
        self.assertNotIn("Traceback", p.stderr)
        return json.loads(p.stdout) if not code else p.stderr

    def test_ascend_tree(self):
        for rank in range(3):
            folder = self.root / f"worker{rank}_ascend_pt/ASCEND_PROFILER_OUTPUT"
            folder.mkdir(parents=True)
            (folder.parent / f"profiler_info_{rank}.json").write_text("{}")
            shutil.copyfile(SKILL / f"examples/r{rank}.csv", folder / "step_trace_time.csv")
        timing = self.cli(self.root)["timing"]
        self.assertEqual(timing["repeated"][0]["rank"], 2)
        self.assertEqual(timing["complete"], [10, 11, 12])
        self.assertFalse(self.cli(self.root, "--ranks", "0,1,2,3")["timing"]["complete"])
        (folder / "ascend_pytorch_profiler_12.db").touch()
        self.cli(self.root, code=2)

    def test_logs_and_mapping(self):
        path = self.root / "combined.log"
        path.write_text("".join(f"[rank{r}] step={step} step_time={20 if r == 8 else 10}ms\n"
                                for step in (4, 5) for r in (0, 2, 8)))
        experts = ["--expert-log", SKILL / "examples/router.csv", "--ep", 2, "--experts", 4]
        report = self.cli(self.root, *experts)
        self.assertFalse(report["aligned"])
        self.assertEqual(report["timing"]["repeated"][0]["rank"], 8)
        report = self.cli(self.root, *experts, "--ep-ranks", "8,2", "--aligned-steps")
        self.assertEqual([l["accepted"] for l in report["aligned"]], [100, 130])
        self.cli(self.root, *experts, "--ep-ranks", "8,2", code=2)
        self.assertTrue(self.cli(path, "--ranks", "0,2,8,9")["timing"]["skipped"])

    def test_kineto_metadata(self):
        for rank in (2, 4, 6):
            data = dict(distributedInfo=dict(rank=rank), traceEvents=[
                dict(ph="X", name=f"ProfilerStep#{i}", ts=i*20000, dur=1000*rank, pid=123, tid=4)
                for i in (3, 4)])
            (self.root / f"worker{rank}.pt.trace.json").write_text(json.dumps(data))
        result = self.cli(self.root, "--min-extra-us", 2000)
        self.assertEqual(result["timing"]["repeated"][0]["rank"], 6)
        self.assertEqual(result["timing"]["mode"], "trace")

    def test_local_rank_does_not_identify_worker(self):
        for i in (0, 1):
            folder = self.root / f"attempt_0/{i}"
            folder.mkdir(parents=True)
            (folder / "stdout.log").write_text("step=1 step_time=22ms\n")
        self.cli(self.root, code=2)

    def test_custom_windows(self):
        for rank in (1, 2):
            raw = dict(distributedInfo=dict(rank=rank), traceEvents=[
                dict(ph="X", name=f"update.{i}", ts=i*20000, dur=1000*rank, pid=123, tid=4)
                for i in (10, 11)])
            (self.root / f"node-{rank}.trace.json").write_text(json.dumps(raw))
        table = self.cli(self.root, "--step-prefix", "update.")["timing"]
        self.assertEqual(table["complete"], [10, 11])
        self.assertEqual(table["repeated"][0]["signal"], "pair_delta")
        self.cli(self.root, "--step-prefix", "update.*", code=2)
        self.cli(self.root, "--step-prefix", "update.", "--field", "step_s=duration", code=2)
