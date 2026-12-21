"""All fixtures are synthetic. No remote paths, devices or training libraries."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from compare import compare, validate_facts
from trainlog import read


def facts():
    return json.loads((ROOT / "examples/controlled.json").read_text())


def run(*args):
    return subprocess.run([sys.executable, "-B", str(ROOT / "scripts/compare.py"), *args],
                          capture_output=True, text=True, cwd=ROOT / "examples")


def series(*steps):
    return [{"step": n, "line": i + 1, "seconds": 10, "loss": 1.0, "grad_norm": 0.5,
             "phase": "steady", "effective_tokens": 10000, "nonfinite": []}
            for i, n in enumerate(steps)]


class TestLogs(unittest.TestCase):
    def load(self, data, suffix=".txt", **kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / ("input" + suffix)
            path.write_text(data, encoding="utf-8")
            return read(path, **kwargs)

    def test_native(self):
        data = ("\x1b[32m[rank0]: step: 2 loss: 1.5e-3 grad_norm: .4 "
                "memory: 12.5GiB(20%) tps: 12,345\x1b[0m\n[rank0] elapsed_time_per_step: 250ms\n")
        rows, meta = self.load(data)
        self.assertEqual(meta["rank"], 0)
        self.assertEqual(rows[0]["time_line"], 2)
        self.assertEqual(rows[0]["seconds"], 0.25)
        self.assertEqual(rows[0]["loss"], 0.0015)
        self.assertEqual(rows[0]["grad_norm"], 0.4)
        self.assertEqual(rows[0]["tps"], 12345)
        self.assertEqual(rows[0]["memory_gib"], 12.5)

    def test_aux_loss_is_not_main_loss(self):
        rows, _ = self.load("aux_loss step: 10 indexer loss: 100\nstep: 10 loss: 1\n")
        self.assertEqual(rows[0]["line"], 2)

    def test_validation_is_not_an_update(self):
        log = ("[rank0] step: 10 loss: 1.5 grad_norm: 0.25 memory: 20.02GiB(44.0%) "
               "tps: 1,234 tflops: 700.72 mfu: 67.25%\n"
               "[rank0] \x1b[33mvalidate step: 10  \x1b[32mloss: 1.7  memory: 18GiB(20%)  tps: 250\n")
        rows, meta = self.load(log)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["loss"], 1.5)
        self.assertEqual(meta["segments"], [0])

    def test_retry_or_duplicate_never_overwrites(self):
        data = "step: 30 loss: 1\nstep: 30 loss: 2\n"
        with self.assertRaisesRegex(ValueError, "attempt"):
            self.load(data)
        self.assertEqual(self.load(data, attempt=0)[0][0]["loss"], 1)
        self.assertEqual(self.load(data, attempt=1)[0][0]["loss"], 2)

    def test_explicit_duplicate(self):
        with self.assertRaisesRegex(ValueError, "重复"):
            self.load("attempt: 7 step: 1 loss: 1\n" * 2)

    def test_multiple_workers(self):
        lines = "[rank0] step: 1 loss: 1\n[rank1] step: 1 loss: 2\n"
        with self.assertRaisesRegex(ValueError, "Rank"):
            self.load(lines)
        self.assertEqual(self.load(lines, rank=1)[0][0]["loss"], 2)
        with self.assertRaises(ValueError):
            self.load(lines + "step: 2 loss: 2\n", rank=1)
        with self.assertRaises(ValueError):
            self.load(lines, rank=3)

    def test_orphan_time_is_not_attached(self):
        for sep in ["[rank1] ", "note\n[rank0] ", ""]:
            rows, meta = self.load("[rank0] step: 2 loss: 1\n" + sep + "elapsed_time_per_step: 3s\n")
            self.assertNotIn("seconds", rows[0])
            self.assertEqual(meta["unbound_times_in_file"], 1)

    def test_invalid_numbers(self):
        for value in ["seconds: 0", "loss: xxx", "tps: 123,4", "step: 3", "seconds: -1",
                      "memory: 12MB", "attempt: bad", "elapsed_time_per_step: 9"]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.load("step: 1 grad_norm: 1 " + value + "\n")

    def test_jsonl(self):
        rows, meta = self.load('{"rank":4,"step":5,"attempt":2,"seconds":2,"loss":1}\n', ".jsonl")
        self.assertEqual(meta["attempt"], 2)
        self.assertTrue(meta["attempt_explicit"])
        self.assertEqual(rows[0]["step"], 5)
        for raw in ['{"step":1,"step":2,"loss":1}', '{"step":true,"loss":2}', 'null',
                    '{"step":1,"tps":"many"}', '{"step":1,"unknown":1}', '[]']:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                self.load(raw, ".jsonl")

    def test_nonfinite_is_visible_in_strict_json(self):
        left, _ = self.load("step: 1 loss: 1\n")
        right, _ = self.load("step: 1 loss: NaN grad_norm: +inf\n")
        result = compare(left, right, facts())
        self.assertEqual(result["loss"]["state"], "fail")
        self.assertTrue(result["grad_norm"]["first_violation"]["nonfinite"])
        self.assertIn("nonfinite", result["comparability"]["conflicts"])
        json.dumps(result, allow_nan=False)


class TestComparison(unittest.TestCase):
    def test_misleading_gain(self):
        proc = run("base.txt", "candidate.txt", "--facts", "facts.json", "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        r = json.loads(proc.stdout)
        self.assertEqual(r["window"]["common"], [2, 3])
        self.assertEqual(r["window"]["excluded_a"], {"warmup": 1})
        self.assertEqual(r["median_time_change_pct"], -20)
        self.assertEqual(r["observed_throughput_change_pct"], -10)
        self.assertEqual(r["throughput"]["state"], "not_comparable")
        self.assertIn("effective_tokens", r["comparability"]["conflicts"])
        self.assertEqual(r["loss"]["first_violation"]["a_line"], 3)
        self.assertEqual(r["loss"]["state"], "fail")

    def test_positive_control(self):
        proc = run("base.txt", "controlled.txt", "--facts", "controlled.json", "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        r = json.loads(proc.stdout)
        self.assertEqual(r["observed_throughput_change_pct"], 25)
        self.assertAlmostEqual(r["a"]["device_hours_per_million_tokens"], 8e6 / 3600000)
        for key in ("throughput", "loss", "grad_norm", "memory"):
            self.assertEqual(r[key]["state"], "pass")

    def test_text_and_errors(self):
        proc = run("base.txt", "candidate.txt", "--facts", "facts.json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        for field in ("-10.00%", "不可比", "更新 3", "A 第 3 行"):
            self.assertIn(field, proc.stdout)
        for opts in [("--steps", "5", "4"), ("--steps", "6", "9"), ("--rank-a", "3")]:
            proc = run("base.txt", "candidate.txt", *opts)
            self.assertEqual((proc.returncode, proc.stdout), (2, ""))
            self.assertNotIn("Traceback", proc.stderr)

    def test_tps_not_global_tokens(self):
        a, b = series(2), series(2)
        for row in (a[0], b[0]):
            del row["effective_tokens"]
            row["tps"] = 100000
        r = compare(a, b, {})
        self.assertIsNone(r["a"]["tokens_per_second"])
        self.assertEqual(r["throughput"]["state"], "insufficient")
        self.assertEqual(r["loss"]["state"], "insufficient")

    def test_known_tokens_and_mixed_durations(self):
        a, b = series(1, 2), series(1, 2)
        b[0]["seconds"] = 2
        config = facts()
        for side, rows in (("a", a), ("b", b)):
            config[side]["tokens_per_update"] = 10000
            for row in rows:
                del row["effective_tokens"]
        result = compare(a, b, config)
        self.assertAlmostEqual(result["b"]["tokens_per_second"], 20000 / 12)
        b[0]["effective_tokens"] = 7
        with self.assertRaisesRegex(ValueError, "冲突"):
            compare(a, b, config)

    def test_discarded_warmup_does_not_hide_instability(self):
        a, b = series(1, 2), series(1, 2)
        a[0]["phase"] = b[0]["phase"] = "warmup"
        b[0]["nonfinite"] = ["loss"]
        del b[0]["loss"]
        r = compare(a, b, facts())
        self.assertEqual(r["window"]["common"], [2])
        self.assertEqual(r["loss"]["state"], "pass")
        self.assertEqual(r["stream_health"]["b"]["outside_comparison"], 1)
        self.assertEqual(r["stream_health"]["b"]["first_outside"]["step"], 1)
        self.assertEqual(r["stream_health"]["a"]["nonfinite_count"], 0)

    def test_scoped_and_nonoverlapping(self):
        a, b = series(1, 2, 3), series(2, 3, 4)
        result = compare(a, b, facts())
        self.assertEqual(result["window"]["only_a"], [1])
        self.assertEqual(result["window"]["only_b"], [4])
        self.assertEqual(result["throughput"]["state"], "not_comparable")
        self.assertEqual(compare(a, b, facts(), [2, 3])["comparability"]["state"], "comparable")
        with self.assertRaisesRegex(ValueError, "共同"):
            compare(a[:1], b, facts())

    def test_sparse_or_incomplete(self):
        r = compare(series(1, 3), series(1, 3), facts())
        self.assertIn("complete_interval", r["comparability"]["missing"])
        a, b = series(1, 2), series(1, 2)
        del a[0]["seconds"], b[1]["grad_norm"]
        r = compare(a, b, facts())
        self.assertIsNone(r["median_time_change_pct"])
        self.assertIsNone(r["observed_throughput_change_pct"])
        self.assertEqual(r["grad_norm"]["state"], "insufficient")
        self.assertEqual(r["memory"]["state"], "insufficient")

    def test_rank_view_is_not_assumed(self):
        a, b = series(1), series(1)
        a[0]["rank"], b[0]["rank"] = 0, 1
        self.assertIn("rank_view", compare(a, b, facts())["comparability"]["missing"])
        del a[0]["rank"]
        self.assertEqual(compare(a, b, facts())["throughput"]["state"], "insufficient")

    def test_guards(self):
        for key, value in [("path_verified", False), ("precision", "fp32"), ("devices", 4),
                           ("hardware", "other"), ("workload", "unmatched"), ("controls", "changed")]:
            config = facts()
            config["b"][key] = value
            self.assertEqual(compare(series(1), series(1), config)["throughput"]["state"], "not_comparable")
        config = facts()
        del config["a"]["path_verified"]
        self.assertEqual(compare(series(1), series(1), config)["throughput"]["state"], "insufficient")

    def test_reject_bad_control_types(self):
        for item in [{"loss_atol": -1}, {"bad": 1}, {"a": {"controls": ""}},
                     {"a": {"devices": True}}, {"b": {"path_verified": "yes"}},
                     {"a": {"tokens_per_update": 3.5}}, {"memory_limit_gib": float("inf")}]:
            with self.assertRaises(ValueError):
                validate_facts(item)

    def test_never_infer_steady(self):
        a, b = series(1, 2), series(1, 2)
        del a[0]["phase"]
        self.assertIn("steady_window", compare(a, b, facts())["comparability"]["missing"])
        self.assertEqual(compare(a, b, facts(), [1, 2])["comparability"]["state"], "comparable")
        b[1]["phase"] = "checkpoint"
        self.assertEqual(compare(a, b, facts())["window"]["excluded_b"], {"checkpoint": 1})


class TestWorkUnits(unittest.TestCase):
    def test_samples_across_text_json_and_html(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a.txt", Path(tmp) / "b.jsonl"
            a.write_text("step: 1 seconds: 4 effective_samples: 200 phase: steady\n")
            b.write_text('{"step":1,"seconds":2,"effective_samples":200,"phase":"steady"}\n')
            params = [str(a), str(b), "--facts", "controlled.json"]
            result = run(*params, "--json")
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertEqual(report["work_unit"], "samples")
            self.assertEqual(report["b"]["samples_per_second"], 100)
            self.assertIsNone(report["b"]["tokens_per_second"])
            self.assertEqual(report["observed_throughput_change_pct"], 100)
            self.assertAlmostEqual(report["b"]["device_hours_per_million_samples"],
                                   facts()["b"]["devices"] * 1e6 / 360000)
            self.assertIn("全局有效样本/s", run(*params).stdout)
            html = run(*params, "--html")
            self.assertEqual(html.returncode, 0, html.stderr)
            self.assertIn("每百万有效样本卡时", html.stdout)
            self.assertNotIn("每百万有效 token 卡时", html.stdout)

    def test_explicit_choice_does_not_hide_other_differences(self):
        a, b = series(1), series(1)
        a[0]["effective_samples"] = 10
        b[0]["effective_samples"] = 8
        with self.assertRaises(ValueError):
            compare(a, b, facts())
        result = compare(a, b, facts(), work_unit="tokens")
        self.assertEqual(result["comparability"]["state"], "not_comparable")
        self.assertIn("effective_samples", result["comparability"]["conflicts"])
        del b[0]["effective_tokens"]
        del a[0]["effective_samples"]
        with self.assertRaises(ValueError):
            compare(a, b, facts())
        self.assertIsNone(compare(a, b, facts(), work_unit="samples")["observed_throughput_change_pct"])

    def test_missing_quantity_and_fixed_sample_count(self):
        a, b = series(1), series(1)
        for rows in (a, b):
            del rows[0]["effective_tokens"]
        r = compare(a, b, facts())
        self.assertIsNone(r["work_unit"])
        self.assertIn("work_amount", r["comparability"]["missing"])
        config = facts()
        for side in ("a", "b"):
            config[side]["samples_per_update"] = 80
        self.assertEqual(compare(a, b, config)["a"]["samples_per_second"], 8)
        b[0]["effective_samples"] = 100
        with self.assertRaises(ValueError):
            compare(a, b, config)


if __name__ == "__main__":
    unittest.main()
