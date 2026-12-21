import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SKILL = Path(__file__).resolve().parents[1]


class Experiment(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.a = self.root / "a/log.out"
        self.b = self.root / "b/log.out"
        self.a.parent.mkdir()
        self.b.parent.mkdir()

    def cli(self, *args, code=0, mode="--json"):
        p = subprocess.run([sys.executable, "-B", str(SKILL / "scripts/experiment.py"),
                            *map(str, args), *([mode] if mode else [])], cwd=self.root, text=True, capture_output=True)
        self.assertEqual(p.returncode, code, p.stderr + p.stdout)
        self.assertNotIn("Traceback", p.stderr)
        return json.loads(p.stdout) if not code and mode == "--json" else p.stderr or p.stdout

    def megatron(self, path, elapsed, batch):
        path.write_text("".join(f"iteration {i:6}/ 80000 | elapsed time per iteration (ms): {elapsed} | "
                                f"global batch size: {batch} | lm loss: 1.8 | number of skipped iterations: 0\n"
                                for i in (10, 20, 30, 40)))

    def test_effective_logs_without_facts(self):
        a = SKILL / "examples/base.txt"
        b = SKILL / "examples/controlled.txt"
        r = self.cli(a, b)
        self.assertEqual(r["observed_throughput_change_pct"], 25)
        self.assertEqual(r["comparability"]["state"], "insufficient")
        self.assertEqual(r["a"]["seconds"]["p95"], 10)
        self.assertEqual(r["window"]["common"], [2, 3])
        self.assertIn("+25.00%", self.cli(a, b, mode="--html"))

    def test_torchtitan_raw_report(self):
        self.a.write_text("step: 1 loss: 2 tps: 1,000\nstep: 3 loss: 1.2 tps: 2,000\n")
        with gzip.open(str(self.b)+".gz", "wt") as out:
            out.write("step: 1 loss: 2 tps: 1,200\nstep: 3 loss: 1.3 tps: 2,400\n")
        r = self.cli(self.a.parent, self.b.parent, "--loss-atol", 0.01)
        self.assertAlmostEqual(r["logged_tps_change_pct"], 20)
        self.assertIsNone(r["observed_throughput_change_pct"])
        self.assertIsNone(r["median_time_change_pct"])
        self.assertEqual(r["loss"]["state"], "fail")
        self.assertIn("TPS", self.cli(self.a.parent, self.b.parent, mode=None))
        self.assertIn("complete_interval", r["comparability"]["missing"])

    def test_megatron_strong_and_weak_scaling(self):
        self.megatron(self.a, 100, 128)
        self.megatron(self.b, 60, 128)
        report = self.cli(self.a, self.b, "--skip-first", 1)
        self.assertAlmostEqual(report["median_time_change_pct"], -40)
        self.assertEqual(report["a"]["nominal_samples_per_second"], 1280)
        self.assertIsNone(report["observed_throughput_change_pct"])
        args = ["--run", f"8={self.a}", "--run", f"16={self.b}", "--mode"]
        scale = self.cli(*args, "strong")
        self.assertAlmostEqual(scale["sizes"][1]["efficiency"], 5/6)
        self.cli(*args, "weak", code=2)
        self.megatron(self.b, 110, 256)
        self.cli(*args, "strong", code=2)
        scale = self.cli(*args, "weak")
        self.assertAlmostEqual(scale["sizes"][1]["efficiency"], 100/110)

    def test_tps_scope_and_duplicate_file(self):
        self.a.write_text("step: 10 tps: 1,200\n")
        self.b.write_text("step: 10 tps: 1,100\n")
        args = ["--run", f"8={self.a}", "--run", f"16={self.b}", "--mode", "weak",
                "--units-per-device", 64, "--work-unit", "tokens"]
        self.cli(*args, code=2)
        scale = self.cli(*args, "--tps-scope", "per-device")
        self.assertAlmostEqual(scale["sizes"][1]["efficiency"], 11/12)
        self.cli(*args, "--tps-scope", "global", "--run", f"16={self.b.parent}", code=2)

    def test_directory_ambiguity_and_rank_filter(self):
        self.a.write_text("[rank0] step: 1 tps: 2\n[rank1] step: 1 tps: 5\n")
        self.b.write_text("[rank1] step: 1 tps: 4\n")
        self.cli(self.a, self.b, code=2)
        r = self.cli(self.a, self.b, "--rank-a", 1)
        self.assertAlmostEqual(r["logged_tps_change_pct"], -20)
        self.assertEqual(r["pairs"][0]["a"]["line"], 2)
