"""Communication diagnostics against synthetic SQLite exports."""

import json
import sqlite3
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fsdp_profile import ascend_links, communication

MS = 1_000_000


class Communication(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
            CREATE TABLE COMMUNICATION_OP (
                startNs INTEGER, endNs INTEGER, groupName INTEGER, opName INTEGER,
                connectionId INTEGER, opId INTEGER, count NUMERIC, dataType INTEGER
            );
            CREATE TABLE ENUM_HCCL_DATA_TYPE (id INTEGER, name TEXT);
            INSERT INTO ENUM_HCCL_DATA_TYPE VALUES (1,'FP16'),(2,'INT32');
            CREATE TABLE PYTORCH_API (
                startNs TEXT, endNs TEXT, globalTid INTEGER, name INTEGER, connectionId INTEGER
            );
            CREATE TABLE CONNECTION_IDS (id INTEGER, connectionId INTEGER);
        """)
        self.names = {
            1: "example", 2: "hcom_allGather__1", 3: "hcom_allGather__2",
            4: "hcom_allReduce__1", 5: "HcclAllGather", 6: "HcclAllreduce",
            7: "torch::autograd::AccumulateGrad", 8: "c10d::allreduce_",
            9: "CheckpointFunction", 10: "npu::npu_moe_init_routing_v2",
            11: "CheckpointFunctionBackward", 12: "other",
        }

    def read(self, lo=0, hi=1000, uncovered=None, **kwargs):
        ranges = [(lo, hi)] if uncovered is None else uncovered
        data = communication.collect(
            self.db, self.names, lo * MS, hi * MS,
            [(a * MS, b * MS) for a, b in ranges], **kwargs,
        )
        json.dumps(data, allow_nan=False)
        return data

    def op(self, start, end, name=2, cid=41, oid=0, n=73, dtype=2, group=1):
        self.db.execute(
            "INSERT INTO COMMUNICATION_OP VALUES(?,?,?,?,?,?,?,?)",
            (start * MS, end * MS, group, name, cid, oid, n, dtype),
        )

    def test_missing_tables_and_minimal_schema(self):
        self.db.execute("DROP TABLE COMMUNICATION_OP")
        self.assertEqual(self.read()["buckets"], [])
        self.assertEqual(self.read()["bandwidth"]["status"], "unavailable")
        self.db.executescript("""
            CREATE TABLE COMMUNICATION_OP(startNs,endNs,groupName,opName);
            INSERT INTO COMMUNICATION_OP VALUES(0,2000000,1,2);
        """)
        record = self.read()["buckets"][0]
        self.assertEqual(record["context_kind"], "unknown")
        self.assertIsNone(record["elements"])
        self.assertIsNone(record["dtype"])
        self.assertEqual(record["only_s"], 0.002)

    def test_solo_time_is_split_across_stage_boundaries(self):
        self.op(0, 200)
        self.op(50, 120, name=4, cid=42, oid=6)
        stages = [dict(kind="forward", start_ns=0, end_ns=100 * MS),
                  dict(kind="backward", start_ns=100 * MS, end_ns=200 * MS)]
        rows = self.read(uncovered=[(20, 70), (95, 160)], stages=stages)["buckets"]
        self.assertEqual(rows[0]["phase_only_s"], {"forward": .03, "backward": .04})
        for r in rows:
            self.assertAlmostEqual(sum(r["phase_only_s"].values()), r["only_s"])

    def test_bucket_union_and_exclusive_use_individual_instances(self):
        self.op(0, 100)
        self.op(50, 190, name=3, cid=42, oid=1)
        self.op(140, 200, name=4, cid=43, oid=2)
        rows = self.read(uncovered=[(0, 60), (55, 80), (120, 200)])["buckets"]
        a, b = rows
        self.assertEqual((a["count"], a["complete_count"]), (2, 2))
        self.assertEqual((a["median_ms"], a["p95_ms"], a["max_ms"]), (120, 140, 140))
        self.assertEqual((a["over_100ms_count"], a["over_100ms_s"]), (2, 0.24))
        self.assertEqual((a["uncovered_s"], a["only_s"]), (0.15, 0.07))
        self.assertEqual((b["uncovered_s"], b["only_s"]), (0.06, 0.01))
        self.assertEqual(a["example"]["name"], "hcom_allGather__2")
        self.assertEqual(a["example"]["only_s"], 0.02)
        self.assertEqual(self.read(uncovered=[])["buckets"][0]["uncovered_s"], 0)

    def test_crossing_window_and_nearest_rank_percentiles(self):
        self.op(0, 200)
        self.op(400, 850)
        self.op(900, 980)
        clipped = self.read(150, 700)["buckets"][0]
        self.assertEqual((clipped["count"], clipped["complete_count"]), (2, 0))
        self.assertIsNone(clipped["median_ms"])
        self.assertIsNone(clipped["p95_ms"])
        self.assertTrue(clipped["example"]["clipped"])
        self.assertEqual(clipped["only_s"], 0.35)
        self.db.execute("DELETE FROM COMMUNICATION_OP")
        for k in range(1, 21):
            self.op(5, k+5)
        stats = self.read()["buckets"][0]
        self.assertEqual((stats["median_ms"], stats["p95_ms"], stats["max_ms"]), (10.5, 19, 20))

    def test_size_dtype_group_and_context_are_distinct(self):
        self.op(510, 560, name=4)
        self.op(575, 599, name=4, cid=42)
        self.op(610, 660, name=4, cid=43, n=77)
        self.op(670, 690, name=4, cid=44, dtype=1)
        self.op(690, 720, name=4, cid=45, group=12)
        self.db.executescript("""
            INSERT INTO PYTORCH_API VALUES(300,500,9,7,NULL),(320,490,9,8,NULL),(380,400,9,6,0);
            INSERT INTO CONNECTION_IDS VALUES(0,41);
        """)
        rows = self.read()["buckets"]
        self.assertEqual(len(rows), 5)
        grad = next(r for r in rows if r["context_kind"] == "gradient")
        self.assertEqual((grad["group"], grad["elements"], grad["dtype"]), ("example", 73, "INT32"))
        self.assertEqual(grad["example"]["connection_id"], 41)
        self.assertEqual(grad["example"]["parents"], [self.names[7], self.names[8]])
        self.assertEqual(len([r for r in rows if r["dtype"] == "FP16"]), 1)
        self.db.execute("UPDATE PYTORCH_API SET globalTid=3 WHERE name=7")
        self.assertFalse(any(r["context_kind"] == "gradient" for r in self.read()["buckets"]))

    def test_framework_context_and_scoped_routing(self):
        self.op(5, 10)
        self.op(45, 60, cid=42)
        self.db.executescript("""
            INSERT INTO PYTORCH_API VALUES
                (10,600,2,9,NULL), (70,80,2,10,NULL), (100,110,2,5,0),
                (700,1050,2,11,NULL), (800,810,11,10,NULL), (900,910,2,5,4);
            INSERT INTO CONNECTION_IDS VALUES(0,41),(4,42);
        """)
        ops = ascend_links.operations(self.db, self.names, 0, MS * 1000, 0)
        launches = ascend_links.collect(self.db, ops, self.names, 0, [])[0]
        data = self.read(launches=launches)
        self.assertEqual(data, self.read())
        backward, forward = data["buckets"]
        self.assertEqual(forward["context_kind"], "checkpoint")
        self.assertEqual(forward["route_prior_count"], 1)
        self.assertEqual(forward["example"]["route_prior"], self.names[10])
        self.assertEqual(backward["context_kind"], "checkpoint_backward")
        self.assertEqual(backward["route_prior_count"], 0)
        self.db.execute("INSERT INTO PYTORCH_API VALUES(30,40,2,10,NULL)")
        self.assertEqual(self.read()["buckets"][1]["route_prior_count"], 0)
        self.db.execute("INSERT INTO CONNECTION_IDS VALUES(99,41)")
        self.assertEqual(self.read()["buckets"][1]["context_kind"], "unknown")

    def test_bandwidth_requires_valid_pairs_and_does_not_mix_transports(self):
        self.op(0, 300)
        self.op(600, 800, oid=2)
        self.db.executescript("""
            CREATE TABLE ENUM_HCCL_TRANSPORT_TYPE(id,name);
            INSERT INTO ENUM_HCCL_TRANSPORT_TYPE VALUES (3,'RDMA'),(4,'SDMA'),(5,'N/A');
            CREATE TABLE COMMUNICATION_TASK_INFO(opId,transportType,size,bandwidth);
            INSERT INTO COMMUNICATION_TASK_INFO VALUES
                (0,3,64,20),(0,3,32,10),(0,4,12,8),(0,5,8,4),
                (0,3,-1,1),(0,3,2,-1),(0,3,2,'inf'),(0,3,NULL,'NaN'),(2,3,4,20);
        """)
        bw = self.read(0, 400)["bandwidth"]
        self.assertEqual((bw["tasks"], bw["valid"]), (8, 3))
        self.assertEqual((bw["positive_size"], bw["positive_bandwidth"]), (6, 5))
        self.assertIsNone(bw["median_raw"])
        groups = {v["transport"]: v for v in bw["by_transport"]}
        self.assertEqual(groups["N/A"]["valid"], 0)
        self.assertEqual(groups["RDMA"]["median_raw"], 15)
        self.assertEqual(groups["RDMA"]["p95_raw"], 20)
        self.assertEqual(groups["SDMA"]["median_raw"], 8)
        self.assertEqual(self.read(100, 200)["bandwidth"]["tasks"], 0)
        self.db.execute("ALTER TABLE COMMUNICATION_TASK_INFO ADD COLUMN timestampNs")
        self.db.execute("UPDATE COMMUNICATION_TASK_INFO SET timestampNs=100000000 WHERE opId=0")
        self.assertEqual(self.read(100, 200)["bandwidth"]["tasks"], 8)
        self.assertEqual(self.read(0, 100)["bandwidth"]["tasks"], 0)

    def test_invalid_and_ambiguous_task_samples(self):
        self.op(0, 300)
        self.db.executescript("""
            CREATE TABLE COMMUNICATION_TASK_INFO(opId,size,bandwidth);
            INSERT INTO COMMUNICATION_TASK_INFO VALUES(0,-1,-1),(0,30,0),(0,NULL,0.4);
        """)
        bw = self.read()["bandwidth"]
        self.assertEqual((bw["tasks"], bw["valid"], bw["status"]), (3, 0, "no_valid_samples"))
        self.assertIsNone(bw["p95_raw"])
        self.op(2000, 3000, oid=0)
        self.assertEqual(self.read()["bandwidth"]["tasks"], 0)


if __name__ == "__main__":
    unittest.main()
