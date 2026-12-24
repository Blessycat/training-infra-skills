import csv
import importlib.util
import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyze_profile.py"
spec = importlib.util.spec_from_file_location("analysis", SCRIPT)
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


class MetricsTests(unittest.TestCase):
    def test_overlap_and_nested_tasks_are_not_double_counted(self):
        m, gaps = a.partition([(0, 6), (1, 4)], [(4, 8), (4, 8)], 0, 10)
        self.assertEqual(m["compute"]["percent"], 60)
        self.assertEqual(m["uncovered_communication"]["percent"], 20)
        self.assertEqual(m["free"]["percent"], 20)
        self.assertEqual(gaps, [(8, 10)])

    def test_clip_crossing_window(self):
        m, _ = a.partition([(-10, 5)], [(3, 100)], 0, 10)
        self.assertEqual(m["compute"]["percent"], 50)
        self.assertEqual(m["uncovered_communication"]["percent"], 50)
        self.assertEqual(m["free"]["percent"], 0)

    def test_no_tasks_in_valid_window_is_free(self):
        m, _ = a.partition([], [], 0, 10)
        self.assertEqual(m["free"]["percent"], 100)

    def test_threshold_boundaries(self):
        for pct, expected in [
            (9.999, "good"),
            (10, "good"),
            (10.001, "observe"),
            (20, "observe"),
            (20.001, "attention"),
        ]:
            self.assertEqual(a.status("uncovered_communication", pct), expected)
        self.assertEqual(a.status("free", 2.999), "good")
        self.assertEqual(a.status("free", 3), "attention")
        self.assertEqual(a.status("compute", 0), "no_reference")

    def test_absolute_timestamp_precision(self):
        self.assertEqual(a.ns("1700000000000000.450\t", 1000), 1700000000000000450)

    def test_scheduler_kernels_classified_as_communication(self):
        for name in [
            "allgatherAicpuKernel",
            "reduce_scatterAicpuKernel",
            "hcom_allGather__1",
            "alltoallvAicpuKernel",
            "hcclSend",
            "sendAicpuKernel",
        ]:
            self.assertIsNotNone(a.COMM_NAME.search(name), name)
        self.assertIsNone(a.COMM_NAME.search("aclnnIndex_IndexAiCpu_Index"))


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name) / "rank0_host" / "ASCEND_PROFILER_OUTPUT"
        self.folder.mkdir(parents=True)
        self.origin = 1700000000000000450
        db = sqlite3.connect(self.folder / "ascend_pytorch_profiler_0.db")
        db.execute("CREATE TABLE STEP_TIME(stepId INTEGER, startNs INTEGER, endNs INTEGER)")
        db.execute(
            "INSERT INTO STEP_TIME VALUES(?,?,?)", (30, self.origin, self.origin + 10_000_000_000)
        )
        db.execute("CREATE TABLE ENUM_OVERLAP_ANALYSIS_TYPE(id INTEGER,name TEXT)")
        db.executemany(
            "INSERT INTO ENUM_OVERLAP_ANALYSIS_TYPE VALUES(?,?)",
            enumerate(["COMPUTE", "COMMUNICATION", "COMM_NOT_OVERLAP_COMP", "FREE"]),
        )
        db.execute(
            "CREATE TABLE OVERLAP_ANALYSIS(deviceId INTEGER,startNs INTEGER,endNs INTEGER,type INTEGER)"
        )
        for lo, hi, kind in [(0, 6, 0), (4, 8, 1), (6, 8, 2), (8, 10, 3)]:
            db.execute(
                "INSERT INTO OVERLAP_ANALYSIS VALUES(0,?,?,?)",
                (self.origin + lo * 10**9, self.origin + hi * 10**9, kind),
            )
        db.commit()
        db.close()
        with (self.folder / "kernel_details.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Name", "Start Time(us)", "Duration(us)", "Accelerator Core"])
            w.writerow(["Matmul", str(a.Decimal(self.origin) / 1000), "6000000", "AI_CORE"])
            w.writerow(
                [
                    "allgatherAicpuKernel",
                    str(a.Decimal(self.origin + 4_000_000_000) / 1000),
                    "4000000",
                    "N/A",
                ]
            )

    def report(self, start="0", end="10"):
        return a.analyze(self.folder, start, end, "micro-step", "synthetic test")

    def test_end_to_end_missing_host_is_not_zero(self):
        r = self.report()
        self.assertEqual(r["metrics"]["compute"]["percent"], 60)
        self.assertEqual(r["metrics"]["uncovered_communication"]["percent"], 20)
        self.assertEqual(r["metrics"]["free"]["percent"], 20)
        self.assertEqual(r["phases"], [])
        self.assertTrue(any("unavailable" in w for w in r["warnings"]))
        json.dumps(r, allow_nan=False)

    def test_scheduler_lifetime_does_not_change_official_overlap(self):
        with (self.folder / "kernel_details.csv").open("a", newline="") as f:
            csv.writer(f).writerow(
                ["reduce_scatterAicpuKernel", str(a.Decimal(self.origin) / 1000), "10000000", "N/A"]
            )
        r = self.report()
        self.assertEqual(r["metrics"]["overlap_seconds"], 2)
        self.assertEqual(r["metrics"]["free"]["percent"], 20)

    def test_preparing_excluded_from_official_denominator(self):
        tracks = {
            "COMPUTE": [(1, 6)],
            "COMMUNICATION": [(4, 8)],
            "COMM_NOT_OVERLAP_COMP": [(6, 8)],
            "FREE": [(8, 10)],
        }
        m, _ = a.official_partition(tracks, 0, 10)
        self.assertAlmostEqual(m["compute"]["percent"], 500 / 9)
        self.assertEqual(m["leading_unclassified_seconds"], 1e-9)
        self.assertEqual(m["denominator_seconds"], 9e-9)

    def test_missing_official_tracks_not_silently_estimated(self):
        db = sqlite3.connect(self.folder / "ascend_pytorch_profiler_0.db")
        db.execute("DROP TABLE OVERLAP_ANALYSIS")
        db.commit()
        db.close()
        with self.assertRaisesRegex(ValueError, "Official OVERLAP_ANALYSIS"):
            self.report()

    def test_reject_capture_gap_or_outside_range(self):
        with self.assertRaisesRegex(ValueError, "unrecorded"):
            self.report("0", "11")
        db = sqlite3.connect(self.folder / "ascend_pytorch_profiler_0.db")
        db.execute("UPDATE STEP_TIME SET endNs=?", (self.origin + 4_000_000_000,))
        db.execute(
            "INSERT INTO STEP_TIME VALUES(31,?,?)",
            (self.origin + 6_000_000_000, self.origin + 10_000_000_000),
        )
        db.commit()
        db.close()
        with self.assertRaisesRegex(ValueError, "unrecorded"):
            self.report()

    def test_empty_export_not_reported_as_free(self):
        (self.folder / "kernel_details.csv").write_text("Name,Start Time(us),Duration(us)\n")
        with self.assertRaisesRegex(ValueError, "empty"):
            self.report()

    def test_origin_not_guessed_from_first_kernel(self):
        (self.folder / "ascend_pytorch_profiler_0.db").unlink()
        with self.assertRaisesRegex(ValueError, "origin"):
            self.report()

    def test_groups_require_evidence(self):
        db = sqlite3.connect(self.folder / "ascend_pytorch_profiler_0.db")
        db.execute("CREATE TABLE STRING_IDS(id INTEGER,value TEXT)")
        db.executemany(
            "INSERT INTO STRING_IDS VALUES(?,?)", [(1, "group_name_7"), (2, "hcom_allGather__1")]
        )
        db.execute(
            "CREATE TABLE COMMUNICATION_OP(startNs INTEGER,endNs INTEGER,groupName INTEGER,opName INTEGER)"
        )
        db.execute(
            "INSERT INTO COMMUNICATION_OP VALUES(?,?,1,2)", (self.origin, self.origin + 1000)
        )
        db.commit()
        db.close()
        r = self.report()
        self.assertEqual(r["communication_groups"][0]["label"], "未确认用途")
        with self.assertRaisesRegex(ValueError, "evidence"):
            a.analyze(self.folder, "0", "10", "capture", "", {"group_name_7": {"label": "EP"}})

    def test_multiple_microsteps_not_misreported_as_one_backward(self):
        db = sqlite3.connect(self.folder / "ascend_pytorch_profiler_0.db")
        db.execute("CREATE TABLE STRING_IDS(id INTEGER,value TEXT)")
        db.executemany(
            "INSERT INTO STRING_IDS VALUES(?,?)",
            [(1, "CheckpointFunction"), (2, "autograd::engine::evaluate_function: TestBackward")],
        )
        db.execute("CREATE TABLE PYTORCH_API(startNs TEXT,endNs TEXT,name INTEGER)")
        for lo, hi, name in [(0, 2, 1), (2, 4, 2), (5, 7, 1), (7, 9, 2)]:
            db.execute(
                "INSERT INTO PYTORCH_API VALUES(?,?,?)",
                (str(self.origin + lo * 10**9), str(self.origin + hi * 10**9), name),
            )
        db.commit()
        db.close()
        r = self.report()
        self.assertFalse(any("反向（" in p["name"] for p in r["phases"]))
        self.assertTrue(any("Multiple forward" in w for w in r["warnings"]))

    def test_malformed_group_map_is_controlled_error(self):
        for mapping in [
            [],
            "EP",
            {"group_name_7": "EP"},
            {"group_name_7": {"label": "EP", "evidence": []}},
        ]:
            with self.subTest(mapping=mapping):
                with self.assertRaisesRegex(ValueError, "group-map"):
                    a.analyze(self.folder, "0", "10", "capture", "", mapping)
        mapping_path = Path(self.tmp.name) / "bad-map.json"
        mapping_path.write_text(json.dumps({"group_name_7": "EP"}))
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                str(self.folder),
                "--start",
                "0",
                "--end",
                "10",
                "--group-map",
                str(mapping_path),
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("label and evidence", result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_inspect_is_read_only(self):
        before = (self.folder / "ascend_pytorch_profiler_0.db").read_bytes()
        r = a.inventory(Path(self.tmp.name))
        self.assertEqual(r["exports"][0]["rank"], 0)
        self.assertEqual(before, (self.folder / "ascend_pytorch_profiler_0.db").read_bytes())


if __name__ == "__main__":
    unittest.main()
