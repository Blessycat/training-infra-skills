"""FSDP2 behavior, including negative cases where attribution must be withheld."""

import json
import random
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import analyze_profile as analysis
import make_demo
import render_report
import step_summary
from fsdp_profile import exposure, fsdp
from fsdp_profile import timing as diagnostics

MS = make_demo.MS


class Fixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "fixture"
        make_demo.build(self.root)
        self.folder = self.root / "A/rank_0/ASCEND_PROFILER_OUTPUT"
        self.db = self.folder / "ascend_pytorch_profiler_0.db"
        self.csv = self.folder / "step_trace_time.csv"
        self.mapping = analysis.load_json(self.root / "layers-step7.json")

    def analyze(self, mapping=None, step=7, start=None, end=None):
        return analysis.analyze(
            self.folder, start, end, "capture", "", layer_map=mapping, step=step
        )

    def update(self, sql):
        db = sqlite3.connect(self.db)
        try:
            db.executescript(sql)
        finally:
            db.close()


class Backend(Fixture):
    def test_native_auto_link_and_conservation(self):
        before = self.db.read_bytes()
        r = self.analyze()
        self.assertEqual(before, self.db.read_bytes())
        self.assertEqual(r["validation"]["status"], "matched")
        self.assertEqual(r["metrics"]["compute"]["percent"], 76)
        self.assertEqual(r["metrics"]["overlap_seconds"], 0.022)
        self.assertEqual(r["top_device_tasks"], [])
        self.assertEqual(len(r["micro_steps"]), 2)
        self.assertEqual(r["micro_summary"]["max_uncovered_index"], 2)
        fs = r["fsdp2"]
        self.assertEqual(
            fs["exposure"],
            dict(linked_ns=9 * MS, other_or_unlinked_ns=9 * MS, shared_ns=2 * MS, unmatched_ns=MS),
        )
        self.assertEqual(fs["linked_events"], 2)
        self.assertEqual(fs["events"][0]["prefetch"], "forward")
        self.assertEqual(fs["events"][0]["phase"], "forward")
        self.assertEqual(fs["events"][-1]["phase"], "backward")
        self.assertIsNone(fs["events"][1]["module"])
        self.assertNotIn("ag_end_minus_need_ns", fs["events"][0])
        self.assertNotIn("rs_exclusive_tail_ns", fs["events"][-1])
        self.assertTrue(all(g["label"] == "未确认用途" for g in r["communication_groups"]))
        self.assertIn("unlinked", [x["code"] for x in r["checks"]])

    def test_verified_mapping_and_device_boundaries(self):
        fs = self.analyze(self.mapping)["fsdp2"]
        self.assertEqual(fs["linked_events"], 3)
        self.assertEqual(fs["exposure"]["linked_ns"], 13 * MS)
        self.assertEqual(
            [(r["ag_ns"], r["rs_ns"]) for r in fs["micro_exposure"]],
            [(3 * MS, 0), (4 * MS, 3 * MS)],
        )
        self.assertEqual(fs["events"][0]["ag_end_minus_need_ns"], 3 * MS)
        self.assertEqual(fs["events"][-1]["rs_exclusive_tail_ns"], 6 * MS)
        self.mapping["events"][0]["need_ns"] += 5 * MS
        self.mapping["events"][-1]["backward_compute_end_ns"] += 4 * MS
        fs = self.analyze(self.mapping)["fsdp2"]
        self.assertEqual(fs["events"][0]["ag_end_minus_need_ns"], -2 * MS)
        self.assertEqual(fs["events"][-1]["rs_exclusive_tail_ns"], 2 * MS)

    def test_ambiguous_connection_or_scope_stays_unknown(self):
        for sql in (
            "INSERT INTO CANN_API SELECT * FROM CANN_API WHERE connectionId=71",
            "UPDATE CANN_API SET globalTid=6 WHERE connectionId=71",
            "UPDATE COMMUNICATION_OP SET connectionId=71 WHERE connectionId=81",
            "INSERT INTO PYTORCH_API SELECT * FROM PYTORCH_API WHERE name IN (SELECT id FROM STRING_IDS WHERE value LIKE 'FSDP::all_gather (%)%')",
            "UPDATE COMMUNICATION_OP SET connectionId=NULL WHERE connectionId=71",
            "UPDATE CANN_API SET startNs=startNs-5000000 WHERE connectionId=71",
        ):
            with self.subTest(sql=sql):
                before = self.db.read_bytes()
                self.update(sql)
                self.assertEqual(self.analyze()["fsdp2"]["linked_events"], 1)
                self.db.write_bytes(before)

    def test_no_cross_join_pytorch_connection_id(self):
        self.update(
            "DROP TABLE CANN_API; DROP TABLE CONNECTION_IDS; UPDATE PYTORCH_API SET connectionId=71"
        )
        r = self.analyze()
        self.assertEqual(r["fsdp2"]["linked_events"], 0)
        self.assertTrue(r["fsdp2"]["host_markers"])
        self.assertEqual(r["metrics"]["uncovered_communication"]["percent"], 21)

    def test_device_mismatch(self):
        self.update("UPDATE COMMUNICATION_OP SET deviceId=8")
        with self.assertRaisesRegex(ValueError, "device"):
            self.analyze()

    def test_duplicate_identity_or_reused_map(self):
        for mapping in (
            dict(self.mapping, rank=1),
            dict(self.mapping, origin_ns=3),
            dict(self.mapping, events=self.mapping["events"] * 2),
        ):
            with self.assertRaises(ValueError):
                self.analyze(mapping)
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.analyze(self.mapping, step=8)
        self.update(
            "INSERT INTO COMMUNICATION_OP SELECT * FROM COMMUNICATION_OP WHERE connectionId=73"
        )
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.analyze(self.mapping)

    def test_bad_evidence_and_conflicts(self):
        for change in (
            dict(module="wrong"),
            dict(phase="backward"),
            dict(evidence=" "),
            dict(start_ns=1.25),
            dict(need_ns=True),
            dict(backward_compute_end_ns=3),
        ):
            row = dict(self.mapping["events"][0], **change)
            with self.subTest(row=row), self.assertRaises(ValueError):
                self.analyze(dict(self.mapping, events=[row]))

    def test_partial_window_no_claim_of_need_gap(self):
        short_map = dict(self.mapping, events=self.mapping["events"][:1])
        r = self.analyze(short_map, None, ".019", ".022")
        self.assertEqual(r["validation"]["status"], "matched")
        x = r["fsdp2"]["events"][0]
        self.assertTrue(x["clipped"])
        self.assertEqual(x["exclusive_ns"], MS)
        self.assertNotIn("ag_end_minus_need_ns", x)
        self.assertEqual(r["fsdp2"]["exposure"]["shared_ns"], 2 * MS)

    def test_preparing_is_not_free(self):
        db = sqlite3.connect(self.db)
        db.execute("UPDATE STEP_TIME SET startNs=startNs-1000000 WHERE stepId=7")
        db.commit()
        db.close()
        r = self.analyze()
        self.assertEqual(r["metrics"]["denominator_seconds"], 0.1)
        self.assertEqual(r["metrics"]["leading_unclassified_seconds"], 0.001)
        self.assertIn("coverage", [x["code"] for x in r["checks"]])

    def test_corrupt_csv_affects_full_and_partial_window(self):
        self.csv.write_text(self.csv.read_text().replace("21000", "22000"))
        with self.assertRaisesRegex(ValueError, "disagree"):
            self.analyze()
        with self.assertRaisesRegex(ValueError, "disagree"):
            self.analyze(None, None, "0", ".01")

    def test_db_only_inventory_and_analysis(self):
        self.csv.unlink()
        self.assertTrue(analysis.inventory(self.folder)["exports"][0]["has_official_tracks"])
        self.assertEqual(self.analyze()["validation"]["status"], "unavailable")

    def test_marker_and_metadata_not_executable_html(self):
        self.mapping["events"][1].update(module="<img src=x>", evidence="PRIVATE_EVIDENCE")
        view = render_report.render(self.analyze(self.mapping))
        self.assertIn("&lt;img src=x&gt;", view)
        self.assertNotIn("<img", view)
        self.assertNotIn("PRIVATE_EVIDENCE", view)
        self.assertNotIn("src=x>", view)


class Invariants(unittest.TestCase):
    def test_bucket_sweep_against_discrete_oracle(self):
        rng = random.Random(17)
        for _ in range(200):

            def pair():
                return sorted(rng.sample(range(32), 2))

            intervals = [pair() for _ in range(5)]
            ops = [fsdp.Op(*pair(), "shared", "all_gather") for _ in range(6)]
            lo, hi = pair()
            parts, _ = exposure.split_exposure(ops, intervals, lo, hi)
            for t in range(32):
                hits = [i for i, x in enumerate(ops) if x.start <= t < x.end]
                expected = []
                if lo <= t < hi and any(a <= t < b for a, b in intervals):
                    expected = hits if len(hits) == 1 else ["shared" if hits else "unmatched"]
                got = [key for key, ranges in parts.items() for a, b in ranges if a <= t < b]
                self.assertEqual(got, expected)

    def test_equal_lengths_wrong_positions(self):
        tracks = dict(
            COMPUTE=[(0, 2)], COMMUNICATION=[(3, 4)], COMM_NOT_OVERLAP_COMP=[(2, 3)], FREE=[(3, 4)]
        )
        with self.assertRaisesRegex(ValueError, "disagrees"):
            analysis.official_partition(tracks, 0, 4)

    def test_start_based_csv_not_used_to_slice(self):
        tracks = dict(
            COMPUTE=[(0, 6 * MS)],
            COMMUNICATION=[(4 * MS, 8 * MS)],
            COMM_NOT_OVERLAP_COMP=[(6 * MS, 8 * MS)],
            FREE=[(8 * MS, 10 * MS)],
        )
        record = {
            "Step": "1",
            "Computing": "6000",
            "Communication": "4000",
            "Communication(Not Overlapped)": "2000",
            "Overlapped": "2000",
            "Free": "0",
        }
        r = diagnostics.crosscheck(
            [dict(id=1, start_ns=0, end_ns=7 * MS)],
            0,
            MS,
            tracks,
            [record],
            analysis.official_partition,
            0,
        )
        self.assertEqual(r["checked"][0]["method"], "by_event_start")

    def test_duplicate_json_keys_and_bad_numbers(self):
        with self.assertRaises(ValueError):
            json.loads('{"a":1,"a":2}', object_pairs_hook=analysis.unique_object)
        for v in ("Infinity", "NaN", "1e100"):
            with self.assertRaises(ValueError):
                analysis.ns(v)

    def test_no_false_positive_collectives(self):
        for name in ("allgatherAicpuKernel", "hcom_allGatherV__1", "all_reduce", "notAllGather"):
            self.assertIsNone(fsdp.Op(1, 2, "g", name).kind)

    def test_rank_bubble(self):
        raw = {
            "Step": "7",
            "Stage": "9000",
            "Bubble": "1000",
            "Computing": "7000",
            "Communication(Not Overlapped)": "2000",
            "Free": "1000",
        }
        rows = [diagnostics.timing_row(i, raw) for i in (0, 1)]
        result = diagnostics.compare_ranks(rows, 7)
        self.assertEqual(result["rows"][0]["bubble_s"], 0.001)
        self.assertEqual(result["median_s"]["duration_s"], 0.009)


class Summaries(Fixture):
    def test_summary_incomplete_pairs_rejected(self):
        for steps in ([7, 8, 9, 10], [7, 7], []):
            with self.assertRaises(ValueError):
                step_summary.summarize(self.root / "A", 0, steps, self.root / "B")
        with self.assertRaises(ValueError):
            step_summary.summarize(self.root / "A", 1, [7], self.root / "B")

    def test_summary_only_medians(self):
        r = step_summary.summarize(self.root / "A", 0, [7, 8, 9], self.root / "B")
        self.assertAlmostEqual(r["paired_median_delta"]["duration_s"], -0.002)
        self.assertEqual(r["baseline"]["stats"]["duration_s"]["p95"], 0.104)
        self.assertEqual(r["baseline"]["stats"]["duration_s"]["median"], 0.102)
        self.assertIn("配对差", render_report.render(r))
        cluster = analysis.rank_summary(self.root / "A", None, 7)
        self.assertAlmostEqual(cluster["spread_s"], 0.008)
        self.assertIsNone(cluster["component_max"]["uncovered_communication"])
        self.assertEqual(cluster["component_max_ranks"]["uncovered_communication"], [0, 1])
        page = render_report.render({"rank_comparison": cluster})
        self.assertIn("未掩盖通信各 Rank 相同", page)
        self.assertIn("±5.200 ms", page)
        self.assertTrue(all(x["status"] == "within_range" for x in cluster["rows"]))

    def test_tied_rank_stage(self):
        cluster = analysis.rank_summary(self.root / "A", None, 8)
        page = render_report.render({"rank_comparison": cluster})
        self.assertIn("Stage 各 Rank 相同", page)
        self.assertNotIn("最长 Rank", page)
        self.assertNotIn("最短 Rank", page)

    def test_native_csv_bad_columns_or_totals(self):
        original = self.csv.read_text()
        for invalid in (
            original.replace("Overlapped,Communication", "Stage,Communication"),
            original.replace("43000", "59000"),
            original.replace("22000", "nan"),
        ):
            self.csv.write_text(invalid)
            with self.assertRaises(ValueError):
                step_summary.summarize(self.root / "A", 0, [7])

    def test_no_bubble_field_is_not_reported_as_measured_zero(self):
        import csv

        with self.csv.open() as f:
            rows = list(csv.reader(f))
        with self.csv.open("w", newline="") as f:
            csv.writer(f).writerows([row[:8] for row in rows])
        report = step_summary.summarize(self.root / "A", 0, [7, 8, 9], self.root / "B")
        self.assertNotIn("bubble_s", report["paired_median_delta"])
        self.assertIn("未记录", render_report.render(report))
