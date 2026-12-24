"""Unique launch, scheduler and same-thread framework scope are all required."""

import sqlite3
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fsdp_profile import signatures


class Signatures(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.names = {
            1: "aclnnFooBar_Kernel", 2: "aten::foo_bar", 3: "Enqueue@aclnnFooBar",
            4: "Dequeue@aclnnFooBar", 5: "launch", 6: "2,3;6", 7: "float;int",
        }
        self.op = dict(name=self.names[1], count=1, shape="N/A", dtype=None,
                       signatures=[dict(shape="N/A", dtype=None)])
        self.work = dict(operators=[self.op])
        self.db.executescript("""
            CREATE TABLE COMPUTE_TASK_INFO(globalTaskId INTEGER PRIMARY KEY, name INTEGER);
            CREATE TABLE TASK(globalTaskId INTEGER, connectionId INTEGER, startNs INTEGER,
                              endNs INTEGER, deviceId INTEGER);
            CREATE TABLE CANN_API(connectionId INTEGER, startNs INTEGER, endNs INTEGER,
                                  globalTid INTEGER, name INTEGER);
            CREATE TABLE PYTORCH_API(startNs TEXT, endNs TEXT, globalTid INTEGER, name INTEGER,
                                     connectionId INTEGER, inputShapes INTEGER, inputDtypes INTEGER);
            CREATE TABLE CONNECTION_IDS(id INTEGER,connectionId INTEGER);
            INSERT INTO COMPUTE_TASK_INFO VALUES(50,1);
            INSERT INTO TASK VALUES(50,60,9000000,12000000,0);
            INSERT INTO CANN_API VALUES(60,7000000,8000000,22,5);
            INSERT INTO PYTORCH_API VALUES(1000000,5000000,11,2,NULL,6,7),
                (2000000,3000000,11,3,0,NULL,NULL), (6000000,8500000,22,4,9,NULL,NULL);
            INSERT INTO CONNECTION_IDS VALUES(0,123),(9,123);
        """)

    def run_enrich(self):
        signatures.enrich(self.db, self.names, 0, 11000000, self.work)
        return self.op.get("framework_signatures")

    def test_cross_thread_queue_and_clipped_duration(self):
        self.db.execute("PRAGMA query_only=ON")
        self.assertEqual(self.run_enrich(), [dict(api="aten::foo_bar", shape="2,3", dtype="float",
                                                  count=1, sum_s=0.002, mean_ms=2)])
        self.assertEqual(self.op["signatures"], [dict(shape="N/A", dtype=None)])

    def test_shared_scheduler_index_is_not_a_second_enqueue(self):
        self.db.execute("UPDATE PYTORCH_API SET connectionId=0 WHERE name=4")
        self.assertEqual(self.run_enrich()[0]["count"], 1)

    def test_missing_or_conflicting_edges_remain_unknown(self):
        for sql in (
            "UPDATE PYTORCH_API SET globalTid=11 WHERE name=4",
            "UPDATE PYTORCH_API SET globalTid=22 WHERE name=2",
            "UPDATE CANN_API SET startNs=9100000,endNs=9200000",
            "UPDATE CONNECTION_IDS SET connectionId=456 WHERE id=0",
            "INSERT INTO CONNECTION_IDS VALUES(0,123)",
            "INSERT INTO CANN_API SELECT * FROM CANN_API",
            "INSERT INTO TASK SELECT * FROM TASK",
            "INSERT INTO PYTORCH_API SELECT * FROM PYTORCH_API WHERE name=2",
            "INSERT INTO PYTORCH_API SELECT * FROM PYTORCH_API WHERE name=3",
            "INSERT INTO PYTORCH_API SELECT * FROM PYTORCH_API WHERE name=4",
            "UPDATE PYTORCH_API SET inputDtypes=NULL",
            "DROP TABLE CONNECTION_IDS",
        ):
            with self.subTest(sql=sql):
                self.db.execute("SAVEPOINT fixture")
                self.db.execute(sql)
                self.assertIsNone(self.run_enrich())
                self.db.execute("ROLLBACK TO fixture")
                self.db.execute("RELEASE fixture")

    def test_no_scans_when_device_fields_are_present_or_over_budget(self):
        sql = []
        self.db.set_trace_callback(sql.append)
        self.op.update(shape="4,4", dtype="float")
        self.assertIsNone(self.run_enrich())
        self.op.update(shape=None, count=500000)
        self.assertIsNone(self.run_enrich())
        self.assertFalse(any(s.lstrip().startswith("SELECT") for s in sql))


if __name__ == "__main__":
    unittest.main()
