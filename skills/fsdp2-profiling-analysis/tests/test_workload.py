"""Synthetic integer-ns checks for Host correlations and device statistics."""

import sqlite3
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fsdp_profile import workload

MS = 1_000_000
LO = 1_790_000_000_000_000_003


class Workload(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.names = {1: "scope", 2: "aten::item", 3: "launch", 4: "kernel",
                      5: "[4,8]", 6: "BF16", 7: "[2,16]", 8: "FP32"}
        self.db.executescript("""
            CREATE TABLE PYTORCH_API(startNs TEXT, endNs TEXT, name INTEGER);
            CREATE TABLE CANN_API(startNs INTEGER, endNs INTEGER, name INTEGER, connectionId INTEGER);
            CREATE TABLE TASK(startNs INTEGER, endNs INTEGER, deviceId INTEGER,
                              globalTaskId INTEGER, connectionId INTEGER);
            CREATE TABLE COMPUTE_TASK_INFO(globalTaskId INTEGER, name INTEGER,
                                           inputShapes INTEGER, inputDataTypes INTEGER);
            CREATE TABLE OVERLAP_ANALYSIS(deviceId INTEGER);
            INSERT INTO OVERLAP_ANALYSIS VALUES (0);
        """)

    def collect(self, free=((10, 20), (30, 40))):
        return workload.collect(self.db, self.names, LO, LO + 100 * MS,
                                [(LO + a * MS, LO + b * MS) for a, b in free])

    def task(self, gid, a, b, shape=5, dtype=6, device=0):
        self.db.execute("INSERT INTO TASK VALUES(?,?,?,?,?)",
                        (LO + a * MS, LO + b * MS, device, gid, gid))
        self.db.execute("INSERT INTO COMPUTE_TASK_INFO VALUES(?,4,?,?)", (gid, shape, dtype))

    def launch(self, gid, a, b):
        self.db.execute("INSERT INTO CANN_API VALUES(?,?,3,?)", (LO + a * MS, LO + b * MS, gid))

    def test_api_intersection_unions_names_across_threads_and_clips(self):
        seq = [(11, 12, 1), (15, 36, 1), (-2, 16, 1), (40, 102, 2), (3, 10, 2), (13, 13, 2)]
        self.db.executemany("INSERT INTO PYTORCH_API VALUES(?,?,?)",
                            [(LO + a * MS, LO + b * MS, n) for a, b, n in seq])
        self.db.execute("INSERT INTO CANN_API VALUES(?,?,1,4)", (LO + 11 * MS, LO + 14 * MS))
        report = self.collect()
        parent, other, scalar = report["apis"]
        self.assertEqual(parent, dict(name="scope", source="PYTORCH_API", count=3,
                                     overlap_count=3, free_s=0.016, union_s=0.036))
        self.assertEqual((other["source"], other["free_s"]), ("CANN_API", 0.003))
        self.assertEqual((scalar["union_s"], scalar["free_s"]), (0.067, 0.0))
        self.assertEqual(report["gaps"][0]["api_evidence"][0]["free_s"], 0.010)
        self.assertEqual(report["gaps"][1]["api_evidence"][0]["free_s"], 0.006)

    def test_unsorted_chunks_and_nonadjacent_ties_need_no_database_sorter(self):
        for gid, (a, b) in enumerate(((40, 42), (22, 41), (45, 47), (20, 24), (40, 46)), 1):
            self.task(gid, a, b)
            self.launch(gid, a - 2, a - 1)
            self.db.execute("INSERT INTO PYTORCH_API VALUES(?,?,1)", (LO + a * MS, LO + b * MS))
        queries = []
        self.db.set_trace_callback(queries.append)
        with patch.object(workload, "_CHUNK", 2):
            r = self.collect()
        self.db.set_trace_callback(None)
        self.assertEqual(r["operators"][0]["union_s"], 0.027)
        self.assertEqual(r["operators"][0]["sum_s"], 0.033)
        self.assertEqual(r["apis"][0]["union_s"], 0.027)
        self.assertEqual(r["apis"][0]["free_s"], 0.010)
        self.assertEqual(r["next_tasks"][0]["count"], 1)
        self.assertIsNone(r["gaps"][1]["next_task"])
        for sql in queries:
            if sql.lstrip().startswith("SELECT"):
                plan = list(self.db.execute("EXPLAIN QUERY PLAN " + sql))
                self.assertNotIn("TEMP B-TREE", str(plan))
                self.assertNotIn("AUTOMATIC", str(plan))

    def test_launch_splits_only_linked_time_and_ignores_near_misses(self):
        self.task(1, 20, 26)
        self.launch(1, 18, 19)
        self.task(2, 40, 42)
        self.launch(2, 22, 24)
        self.task(3, 61, 62)
        self.launch(3, 58, 59)
        self.task(4, 20, 26, device=1)
        report = self.collect(((10, 20), (30, 40), (50, 60)))
        first, second, third = report["gaps"]
        self.assertEqual((first["next_task"], first["next_start_s"]), ("kernel", 0.02))
        self.assertEqual((first["launch_start_s"], first["launch_end_s"]), (0.018, 0.019))
        self.assertEqual(second["launch_in_free_s"], 0)
        self.assertIsNone(third["next_task"])
        self.assertEqual(report["next_tasks"], [
            dict(name="kernel", count=2, free_s=0.02, launch_count=2, launch_in_gap_count=1,
                 late_launch_count=0, pre_launch_free_s=0.008, launch_in_free_s=0.001,
                 post_launch_free_s=0.011)])
        self.assertEqual(report["operators"][0]["count"], 3)

    def test_tied_task_ambiguous_launch_and_reversed_clock(self):
        self.task(1, 20, 28)
        self.launch(1, 18, 19)
        self.task(2, 20, 25)
        self.task(3, 40, 43)
        self.launch(3, 41, 42)
        self.task(4, 60, 67)
        self.launch(4, 56, 57)
        self.launch(4, 56, 57)
        r = self.collect(((10, 20), (30, 40), (50, 60)))
        self.assertIsNone(r["gaps"][0]["next_task"])
        self.assertEqual(r["gaps"][1]["late_launch_count"], 1)
        self.assertIsNone(r["gaps"][2]["launch_start_s"])
        summary = r["next_tasks"][0]
        self.assertEqual((summary["count"], summary["launch_count"], summary["late_launch_count"]),
                         (2, 0, 1))
        self.assertEqual(summary["pre_launch_free_s"], 0)

    def test_indexed_launch_spans_device_start_and_half_open_right_edge(self):
        self.db.executescript("""
            DROP TABLE CANN_API;
            CREATE TABLE CANN_API(startNs INTEGER, endNs INTEGER, name INTEGER,
                                  connectionId INTEGER PRIMARY KEY);
        """)
        self.task(1, 20, 22)
        self.task(2, 100, 101)
        self.launch(1, 19, 21)
        self.launch(2, 99, 100)
        self.db.execute("PRAGMA query_only=ON")
        r = self.collect(((10, 20), (90, 102)))
        self.assertIsNone(r["gaps"][1]["next_task"])
        self.assertEqual(r["gaps"][0]["launch_in_free_s"], 0.001)
        linked = r["next_tasks"][0]
        self.assertEqual(linked["count"], 1)
        self.assertEqual(linked["pre_launch_free_s"], 0.009)
        self.assertEqual(linked["post_launch_free_s"], 0)

    def test_clipped_concurrent_tasks_and_joint_shape_dtype_distribution(self):
        self.task(1, -3, 3)
        self.task(2, 1, 6)
        self.task(3, 85, 120, shape=7, dtype=8)
        self.task(4, 100, 102)
        self.task(5, 50, 50)
        op = self.collect(())["operators"][0]
        self.assertEqual((op["count"], op["sum_s"], op["union_s"]), (3, 0.023, 0.021))
        self.assertEqual((op["mean_ms"], op["p95_ms"]), (23 / 3, 15))
        self.assertEqual((op["shape"], op["dtype"]), ("[4,8]", "BF16"))
        self.assertEqual((op["signature_count"], op["signature_variants"]), (2, 2))
        self.assertEqual(op["signatures"][0]["sum_s"], 0.008)
        self.assertEqual(op["signatures"][1]["sum_s"], 0.015)

    def test_exact_rank_percentile_and_all_gaps_in_summary(self):
        for i in range(1, 41):
            self.task(i, 2 * i, 2 * i + 1)
        self.db.execute("UPDATE TASK SET endNs=startNs+? WHERE globalTaskId <= 2", (2 * MS,))
        r = self.collect([(2 * i - 1, 2 * i) for i in range(1, 41)])
        self.assertEqual(r["operators"][0]["p95_ms"], 1.0)
        self.assertEqual(len(r["gaps"]), 20)
        self.assertEqual(r["next_tasks"][0]["count"], 40)
        self.assertEqual(r["free_bins"], [dict(label="1–10 ms", count=40, seconds=0.04)])

    def test_incomplete_and_ambiguous_schema(self):
        self.task(1, 20, 23)
        self.db.execute("INSERT INTO COMPUTE_TASK_INFO SELECT * FROM COMPUTE_TASK_INFO")
        self.assertEqual(self.collect()["operators"], [])
        self.db.executescript("""
            DROP TABLE COMPUTE_TASK_INFO;
            CREATE TABLE COMPUTE_TASK_INFO(globalTaskId INTEGER PRIMARY KEY,name INTEGER);
            INSERT INTO COMPUTE_TASK_INFO VALUES(1,4);
            DROP TABLE CANN_API;
            DROP TABLE PYTORCH_API;
        """)
        r = self.collect()
        self.assertEqual(r["apis"], [])
        self.assertIsNone(r["operators"][0]["shape"])
        self.assertIsNone(r["operators"][0]["dtype"])
        self.assertEqual(r["operators"][0]["signatures"], [])
        self.assertEqual(r["operators"][0]["signature_count"], 0)
        self.assertIsNone(r["gaps"][0]["launch_start_s"])
        self.assertEqual(r["gaps"][0]["next_task"], "kernel")
        self.db.execute("DROP TABLE OVERLAP_ANALYSIS")
        self.db.execute("INSERT INTO TASK VALUES(?,?,1,2,2)", (LO + 20 * MS, LO + 28 * MS))
        self.assertEqual(self.collect()["operators"], [])

    def test_free_union_and_partial_coverage_without_db(self):
        r = workload.collect(None, {}, LO, LO + 200 * MS,
                             [(LO - 1, LO + 2), (LO, LO + 3), (LO + 100 * MS, LO + 240 * MS)])
        self.assertEqual(r["apis"] + r["operators"] + r["next_tasks"], [])
        self.assertEqual([g["duration_s"] for g in r["gaps"]], [0.1, 3e-9])
        self.assertEqual(r["free_bins"][-1], dict(label="≥100 ms", count=1, seconds=0.1))
        self.assertTrue(all(not v for v in workload.collect(None, {}, 0, 1, []).values()))


if __name__ == "__main__":
    unittest.main()
