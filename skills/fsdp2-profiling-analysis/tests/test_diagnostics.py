"""Regression coverage for marker, attribution, archive and cross-rank diagnostics."""

import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_profile as analysis
import render_report as renderer
import replay_stages
import test_analysis as fixtures
from fsdp_profile import windows as d
from fsdp_profile.timing import compare_ranks


class DiagnosticTests(unittest.TestCase):
    def test_sqlite_two_cycles_and_recompute(self):
        fx = fixtures.ExportTests()
        fx.setUp()
        self.addCleanup(fx.doCleanups)
        db = sqlite3.connect(fx.folder / "ascend_pytorch_profiler_0.db")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE STRING_IDS(id INTEGER,value TEXT)")
        db.executemany(
            "INSERT INTO STRING_IDS VALUES(?,?)",
            [
                (1, "CheckpointFunction"),
                (2, "autograd::engine::evaluate_function: Test"),
                (3, "Optimizer.step#Adam"),
                (4, "Forward#1"),
                (5, "hcom_allGather__123"),
                (6, "<io>"),
            ],
        )
        db.execute("CREATE TABLE PYTORCH_API(startNs INTEGER,endNs INTEGER,name INTEGER)")
        for a, b, k in [(0, 1, 1), (1, 4, 2), (2, 3, 1), (5, 7, 4), (7, 9, 2), (9, 10, 3)]:
            db.execute(
                "INSERT INTO PYTORCH_API VALUES(?,?,?)",
                (fx.origin + a * d.NS, fx.origin + b * d.NS, k),
            )
        db.execute(
            "CREATE TABLE COMMUNICATION_OP(startNs INTEGER,endNs INTEGER,groupName INTEGER,opName INTEGER)"
        )
        db.execute(
            "INSERT INTO COMMUNICATION_OP VALUES(?,?,6,5)",
            (fx.origin + 4 * d.NS, fx.origin + 8 * d.NS),
        )
        db.commit()
        result = fx.report()
        a, b = result["micro_steps"]
        self.assertEqual([a["duration_s"], b["start_s"], b["end_s"]], [4, 4, 9])
        self.assertEqual([b[k]["uncovered_communication"] for k in ("forward", "backward")], [1, 1])
        self.assertEqual(result["micro_summary"]["max_uncovered_index"], 2)
        self.assertEqual(b["buckets"][0]["seconds"], 2)
        self.assertEqual(result["attribution"]["outside_micro_s"], 0)
        self.assertEqual(fx.report("1", "8")["micro_steps"], [])
        html = renderer.render(result)
        self.assertIn("&lt;io&gt;", html)
        self.assertNotIn("<io>", html)
        self.assertIn("微步拆解", html)

    def test_no_comm_table_or_markers(self):
        fx = fixtures.ExportTests()
        fx.setUp()
        self.addCleanup(fx.doCleanups)
        r = fx.report()
        self.assertEqual(r["attribution"]["unassigned_s"], 2)
        self.assertIsNone(r["attribution"]["outside_micro_s"])
        self.assertEqual(r["micro_summary"], {})

    def test_step_boundaries_and_optimizer(self):
        steps = [dict(id=i, start_ns=i * 10, end_ns=i * 10 + 10) for i in range(2)]
        markers = [
            (0, 2, "F"),
            (2, 4, "B"),
            (4, 6, "O"),
            (7, 8, "F"),
            (8, 9, "B"),
            (10, 11, "F"),
            (12, 18, "B"),
            (18, 20, "F"),
        ]
        self.assertEqual(d.marker_cycles(markers, steps, 1, 20), [(0, 6, 8, 9), (1, 10, 12, 18)])

    def test_exclusive_concurrent_unmatched_and_duplicate(self):
        ops = [(0, 7, "a", "g"), (1, 6, "a", "g"), (4, 9, "b", "r"), (9, 9, "x", "z")]
        attr, parts = d.attribute([(1, 10), (2, 5)], ops, [(3, 0, 2, 5), (3, 5, 8, 10)], {})
        self.assertEqual(round(attr["concurrent_s"] * d.NS), 3)
        self.assertEqual(round(attr["unassigned_s"] * d.NS), 1)
        self.assertEqual(round(attr["total_s"] * d.NS), 9)
        self.assertEqual([round(sum(v["seconds"] for v in p) * d.NS) for p in parts], [4, 5])

    def test_replay_conservation_and_bad_archive(self):
        tracks = dict(zip(d.TRACKS, [0, 1, 0]))
        row = dict(
            index=1,
            start_s=0,
            backward_start_s=1,
            end_s=2,
            duration_s=2,
            forward_metrics=tracks,
            backward_metrics=tracks,
        )
        c = dict(
            cycles=[dict(index=1, partition={"a/g": 2})],
            partition={"a/g": 2},
            window_end_s=2,
            official_uncovered_s=2,
        )
        self.assertIn("历史分段回放", renderer.render(replay_stages.replay([row], c)))
        c["cycles"][0]["partition"]["a/g"] = 1
        with self.assertRaises(ValueError):
            replay_stages.replay([row], c)

    def test_zero_median(self):
        r = d.measure([(1, 0, 1, 2)], {"COMPUTE": [(0, 2)]}, 0)
        self.assertIsNone(d.cycle_summary(r)["max_to_median"])


def timing(i, free=1):
    return dict(
        rank=i, step="30", duration_s=free + 2, compute=1, free=free, uncovered_communication=1
    )


class RankTests(unittest.TestCase):
    def test_outlier_and_mix(self):
        r = compare_ranks([timing(i) for i in range(4)] + [timing(8, 3)], 30)
        self.assertEqual(r["rows"][-1]["status"], "slow_candidate")
        self.assertEqual(r["rows"][-1]["largest_excess"], "free")
        self.assertEqual(r["component_range_s"]["free"], 2)
        self.assertIn("偏慢候选 Rank 8", renderer.render({"rank_comparison": r}))
        r = compare_ranks([timing(0), dict(timing(1), compute=2, free=0)], 30)
        self.assertTrue(all(x["status"] == "within_range" for x in r["rows"]))

    def test_invalid_rank_sets(self):
        for other in (
            timing(0),
            dict(timing(1), step="31"),
            timing(1, float("nan")),
            timing(1, -1),
            dict(timing(1), duration_s=4),
        ):
            with self.subTest(row=other), self.assertRaises(ValueError):
                compare_ranks([timing(0), other], 30)
        with self.assertRaises(ValueError):
            compare_ranks([timing(0)], 30)

    def test_scan_native_csv(self):
        with tempfile.TemporaryDirectory() as root:
            for i in range(2):
                p = Path(root) / f"rank_{i}" / "ASCEND_PROFILER_OUTPUT"
                p.mkdir(parents=True)
                (p / "step_trace_time.csv").write_text(
                    "Step,Stage,Computing,Communication(Not Overlapped),Free\n"
                    "30,3000000,1000000,1000000,1000000\n"
                )
            result = analysis.rank_summary(Path(root), None, 30)
            self.assertEqual(result["median_s"]["duration_s"], 3)
            self.assertEqual(result["spread_s"], 0)
