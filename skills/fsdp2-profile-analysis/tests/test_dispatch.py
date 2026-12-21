"""Verify cross-thread Ascend dispatch and prefetch observability with synthetic data."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import render_report
from fsdp_profile import exposure, fsdp, prefetch, windows
from test_backend import MS, Fixture


class Framework(Fixture):
    def setUp(self):
        super().setUp()
        self.update("""
        UPDATE CANN_API SET globalTid=99 WHERE connectionId IN (71,75);
        INSERT INTO STRING_IDS VALUES (401,'HcclAllGather'),(402,'HcclReduceScatter');
        INSERT INTO PYTORCH_API VALUES
            (1008000000,1009000000,5,401,0),
            (1081000000,1082000000,5,402,802);
        INSERT INTO CONNECTION_IDS VALUES (0,71),(0,987654),(802,75);
        """)

    def test_cross_thread_ag_rs_and_copy(self):
        fs = self.analyze()["fsdp2"]
        ag, rs = fs["events"][0], fs["events"][-1]
        self.assertEqual(fs["linked_events"], 2)
        self.assertEqual(ag["source"], "pytorch_connection_and_marker")
        self.assertEqual((ag["host_index"], ag["connection_id"]), (0, 71))
        self.assertEqual(rs["phase"], "backward")
        self.assertEqual(rs["source"], ag["source"])
        self.assertEqual(ag["host_lead_ns"], 15 * MS)
        self.assertEqual(ag["copy_gap_ns"], MS)
        self.assertNotIn("ag_end_minus_need_ns", ag)
        group = fs["prefetch_summary"]["groups"][0]
        self.assertEqual(group["ag_count"], 1)
        self.assertEqual(group["device_pairs"], 1)
        self.assertEqual(group["in_window_ns"], 13 * MS)
        self.assertEqual(group["union_ns"], 13 * MS)
        self.assertEqual(group["compute_overlap_ns"], 8 * MS)
        self.assertEqual(group["exclusive_ns"], 3 * MS)
        self.assertEqual(group["shared_exposed_ns"], 2 * MS)
        self.assertEqual(
            group["shared_with"],
            [dict(shared_ns=2 * MS, members=[dict(group="experts", op="hcom_alltoall")])],
        )
        self.assertEqual(group["unclassified_ns"], 0)
        self.assertEqual(
            ag["timeline"],
            [["compute", 8 * MS], ["exclusive", 2 * MS], ["shared", 2 * MS], ["exclusive", MS]],
        )
        self.assertEqual(ag["relative_start_ns"], 10 * MS)

    def test_html_preserves_rs_identity_and_sub_ms_precision(self):
        html = render_report.render(self.analyze())
        self.assertIn("hcom_reduceScatter__5", html)
        self.assertIn("<td>75</td><td>84</td><td>96</td>", html)
        self.assertEqual(render_report.number(0.0085), "0.0085")
        self.assertEqual(render_report.number(0.00000008), "0.00000008")
        self.assertIn("最后连续 1 ms", html)

    def test_ambiguous_index_conflict_or_wrong_clock(self):
        for sql in (
            "INSERT INTO CONNECTION_IDS VALUES(0,71)",
            "INSERT INTO CONNECTION_IDS VALUES(123,71)",
            "INSERT INTO CONNECTION_IDS VALUES(0,72)",
            "INSERT INTO PYTORCH_API SELECT * FROM PYTORCH_API WHERE connectionId=0",
            "UPDATE PYTORCH_API SET name=402 WHERE connectionId=0",
            "UPDATE PYTORCH_API SET globalTid=7 WHERE connectionId=0",
            "UPDATE PYTORCH_API SET startNs=1009999999,endNs=1010000001 WHERE connectionId=0",
            "UPDATE PYTORCH_API SET connectionId=-1 WHERE connectionId=0; UPDATE CONNECTION_IDS SET id=-1 WHERE id=0",
            "UPDATE COMMUNICATION_OP SET startNs=1007000000 WHERE connectionId=71",
            "UPDATE COMMUNICATION_OP SET connectionId=71 WHERE connectionId=91",
            "DROP TABLE CONNECTION_IDS",
        ):
            with self.subTest(sql=sql):
                before = self.db.read_bytes()
                self.update(sql)
                fs = self.analyze()["fsdp2"]
                self.assertIsNone(fs["events"][0]["module"])
                self.assertEqual(fs["prefetch_summary"]["matched_prefetch"], 0)
                self.db.write_bytes(before)

    def test_conflicting_routes_cannot_vote_by_order(self):
        self.update("""
        UPDATE CANN_API SET globalTid=21 WHERE connectionId=71;
        INSERT INTO STRING_IDS VALUES(403,'FSDP::all_gather (layers.5)');
        INSERT INTO PYTORCH_API VALUES (1007000000,1010000000,21,403,NULL);
        """)
        self.assertIsNone(self.analyze()["fsdp2"]["events"][0]["module"])

    def test_async_alltoall_context_is_not_an_fsdp_module(self):
        self.update("""
        INSERT INTO STRING_IDS VALUES (403,'HcclAlltoAllV'),(404,'_TokenExchange'),(405,'hcom_alltoallv__2');
        UPDATE COMMUNICATION_OP SET opName=405 WHERE connectionId=72;
        INSERT INTO PYTORCH_API VALUES (1018000000,1019000000,5,403,804),
                                        (1017000000,1020000000,5,404,NULL);
        INSERT INTO CONNECTION_IDS VALUES (804,72);
        UPDATE COMMUNICATION_OP SET endNs=1025000000 WHERE connectionId=72;
        """)
        r = self.analyze()
        self.assertEqual(
            r["alltoallv_context"],
            [
                dict(
                    group="experts",
                    parents=["_TokenExchange"],
                    count=1,
                    exclusive_ns=0,
                    in_micro_ns=0,
                    connections=[72],
                )
            ],
        )
        self.assertEqual(r["fsdp2"]["linked_events"], 2)
        self.assertNotIn("_TokenExchange", [x["module"] for x in r["fsdp2"]["layers"]])
        self.assertIn("_TokenExchange", render_report.render(r))
        self.update("UPDATE COMMUNICATION_OP SET endNs=1020000000 WHERE connectionId=71")
        self.assertEqual(self.analyze()["alltoallv_context"][0]["in_micro_ns"], 3 * MS)

    def test_unnamed_scope_unassigned_instead_of_root(self):
        self.update(
            "UPDATE STRING_IDS SET value='FSDP::all_gather' WHERE value LIKE 'FSDP::all_gather (layers.1)%'"
        )
        r = self.analyze()
        fs = r["fsdp2"]
        self.assertEqual((fs["linked_events"], fs["unnamed_scope_events"]), (1, 1))
        self.assertEqual(fs["events"][0]["module"], None)
        self.assertEqual(fs["exposure"]["linked_ns"], 6 * MS)
        self.assertEqual(sum(fs["exposure"].values()), 21 * MS)
        self.assertEqual(fs["micro_exposure"][0]["ag_ns"], 0)
        self.assertIn("缺少模块名", render_report.render(r))

    def test_explicit_backward_marker_and_repeated_requests(self):
        self.update("""
        UPDATE STRING_IDS SET value='FSDP::backward_prefetch for layers.1'
            WHERE value LIKE 'FSDP::forward_prefetch%';
        INSERT INTO PYTORCH_API SELECT 1001000000,1002000000,5,id,NULL FROM STRING_IDS
            WHERE value LIKE 'FSDP::backward_prefetch%';
        """)
        g = self.analyze()["fsdp2"]["prefetch_summary"]["groups"][0]
        self.assertEqual((g["direction"], g["marker_count"], g["ag_count"]), ("backward", 2, 1))

    def test_missing_or_invalid_copy_does_not_erase_ag(self):
        for sql in (
            "DROP TABLE TASK",
            "DROP TABLE COMPUTE_TASK_INFO",
            "UPDATE TASK SET deviceId=2",
            "UPDATE TASK SET startNs=1022000000",
            "INSERT INTO TASK SELECT * FROM TASK",
            "INSERT INTO COMPUTE_TASK_INFO SELECT * FROM COMPUTE_TASK_INFO",
            "UPDATE COMPUTE_TASK_INFO SET name=401",
            "INSERT INTO CONNECTION_IDS VALUES(999,702)",
            "DELETE FROM CONNECTION_IDS WHERE connectionId=702",
            "UPDATE PYTORCH_API SET connectionId=NULL WHERE connectionId=700",
            "UPDATE PYTORCH_API SET globalTid=2 WHERE connectionId=700",
        ):
            with self.subTest(sql=sql):
                before = self.db.read_bytes()
                self.update(sql)
                fs = self.analyze()["fsdp2"]
                ag = fs["events"][0]
                self.assertEqual(ag["module"], "layers.1")
                self.assertEqual(ag["host_lead_ns"], 15 * MS)
                self.assertNotIn("copy_gap_ns", ag)
                g = fs["prefetch_summary"]["groups"][0]
                self.assertEqual(g["device_pairs"], 0)
                self.assertIsNone(g["copy_gap_min_ns"])
                self.db.write_bytes(before)

    def test_multiple_gathers_issued_inside_one_scope(self):
        self.update("""
        INSERT INTO COMMUNICATION_OP SELECT startNs+1000000,endNs,groupName,opName,506,deviceId
            FROM COMMUNICATION_OP WHERE connectionId=71;
        INSERT INTO PYTORCH_API VALUES (1009000000,1010000000,5,401,507);
        INSERT INTO CONNECTION_IDS VALUES(507,506);
        """)
        g = self.analyze()["fsdp2"]["prefetch_summary"]["groups"][0]
        self.assertEqual((g["marker_count"], g["ag_count"], g["device_pairs"]), (1, 2, 0))
        self.assertLess(g["union_ns"], g["in_window_ns"])
        self.assertEqual(g["exclusive_ns"], 0)

    def test_cut_through_ag_and_device_copy(self):
        fs = self.analyze(None, None, "0.011", "0.026")["fsdp2"]
        self.assertEqual(fs["prefetch_summary"]["matched_prefetch"], 0)
        self.assertNotIn("copy_gap_ns", fs["events"][0])
        fs = self.analyze(None, None, "0", "0.024")["fsdp2"]
        self.assertEqual(fs["prefetch_summary"]["matched_prefetch"], 1)
        self.assertNotIn("copy_gap_ns", fs["events"][0])
        self.assertNotIn("ag_end_minus_need_ns", fs["events"][0])

    def test_repeated_fqn_with_separate_scope_and_distinct_trigger(self):
        self.update("""
        INSERT INTO STRING_IDS VALUES (405,'FSDP::pre_forward (layers.1)');
        INSERT INTO PYTORCH_API VALUES (1020000000,1022000000,5,405,NULL);
        INSERT INTO PYTORCH_API SELECT 1020100000,1021900000,5,id,NULL
             FROM STRING_IDS WHERE value LIKE 'FSDP::all_gather (layers.1)%';
        INSERT INTO PYTORCH_API VALUES (1020200000,1020300000,5,401,9011);
        INSERT INTO CONNECTION_IDS VALUES(9011,9022);
        INSERT INTO COMMUNICATION_OP SELECT 1022000000,1023000000,groupName,opName,9022,0
            FROM COMMUNICATION_OP WHERE connectionId=71;
        """)
        r = self.analyze()
        f = r["fsdp2"]
        self.assertEqual(len(f["repeated_calls"]), 1)
        first, second = (f["events"][i] for i in f["repeated_calls"][0])
        self.assertEqual((first["call_index"], second["call_index"]), (1, 2))
        self.assertEqual((first["trigger"], second["trigger"]), ("forward_prefetch", "pre_forward"))
        self.assertIn("repeated_ag", [c["code"] for c in r["checks"]])
        self.assertIn("<td>2/2</td>", render_report.render(r))

    def test_forward_hook_inside_backward_is_not_a_new_microstep(self):
        self.update("""
        INSERT INTO STRING_IDS VALUES(405,'FSDP::pre_forward (layers.1)'),(406,'CheckpointFunctionBackward');
        INSERT INTO PYTORCH_API VALUES (1026000000,1031000000,5,405,NULL),(1025000000,1033000000,5,406,NULL);
        INSERT INTO PYTORCH_API SELECT 1027000000,1029000000,5,id,NULL
             FROM STRING_IDS WHERE value LIKE 'FSDP::all_gather (layers.1)%';
        INSERT INTO PYTORCH_API VALUES (1027000000,1028000000,5,401,9011);
        INSERT INTO CONNECTION_IDS VALUES(9011,9022);
        INSERT INTO COMMUNICATION_OP SELECT 1030000000,1031000000,groupName,opName,9022,0
             FROM COMMUNICATION_OP WHERE connectionId=71;
        """)
        r = self.analyze()
        self.assertEqual(len(r["micro_steps"]), 2)
        f = r["fsdp2"]
        ag = next(x for x in f["events"] if x.get("connection_id") == 9022)
        self.assertEqual(
            (ag["host_micro"], ag["host_phase"], ag["phase"]), (1, "backward", "forward")
        )
        self.assertEqual(
            ag["parents"],
            ["autograd::engine::evaluate_function: LinearBackward", "CheckpointFunctionBackward"],
        )
        self.assertFalse(f["repeated_calls"])
        self.assertIn("CheckpointFunctionBackward", render_report.render(r))

    def test_additional_section_strings_are_escaped(self):
        r = self.analyze()
        untrusted = "<script>unexpected()</script>"
        r["fsdp2"]["events"][0]["module"] = untrusted
        r["segments"][0]["buckets"][0]["members"][0]["op"] = untrusted
        r["fsdp2"]["prefetch_summary"]["groups"][0]["shared_with"][0]["members"][0]["op"] = (
            untrusted
        )
        out = render_report.render(r)
        self.assertNotIn("<script", out)
        self.assertGreaterEqual(out.count("&lt;script&gt;"), 3)

    def test_gap_carries_no_implicit_training_label(self):
        self.update("""
        UPDATE PYTORCH_API SET endNs=1094000000 WHERE startNs=1093000000;
        INSERT INTO PYTORCH_API SELECT 1096000000,1097000000,5,id,NULL
            FROM STRING_IDS WHERE value LIKE 'Optimizer.step%';
        """)
        r = self.analyze()
        self.assertEqual(sum(x["exposed_ns"] for x in r["segments"]), 21 * MS)
        gap = [x for x in r["segments"] if x["kind"] == "between_optimizers"]
        self.assertEqual(len(gap), 1)
        self.assertEqual(gap[0]["exposed_ns"], 2 * MS)
        self.assertIn("between_optimizers", [x["code"] for x in r["checks"]])
        self.assertIn("两次优化器调用之间", render_report.render(r))


class TimeWindows(unittest.TestCase):
    def test_reentry_and_step_boundaries(self):
        steps = [dict(start_ns=0, end_ns=8), dict(start_ns=8, end_ns=20)]
        a = fsdp.Marker(1, 2, 1, "all_gather", "block")
        b = fsdp.Marker(4, 5, 1, "all_gather_copy_out", "block")
        c = fsdp.Marker(10, 12, 1, "all_gather_copy_out", "block")
        self.assertEqual(prefetch.pair_copies([b, a], steps), {a: b})
        for seq in (
            [a, c],
            [a, b, b],
            [a, a, b],
            [a, fsdp.Marker(5, 6, 3, b.kind, "block")],
            [a, fsdp.Marker(6, 7, 1, b.kind, "block", "8")],
        ):
            self.assertEqual(prefetch.pair_copies(seq, steps), {})
        self.assertEqual(prefetch.pair_copies([a, b], []), {})

    def test_step_boundary_prevents_misleading_gap(self):
        steps = [dict(start_ns=0, end_ns=10), dict(start_ns=10, end_ns=20)]
        tracks = {"FREE": [(0, 20)]}
        result = windows.summarize(
            [], [(1, 4, "O"), (12, 15, "O")], steps, tracks, [], [], 0, 20, 0, {}
        )
        self.assertNotIn("between_optimizers", [x["kind"] for x in result])
        self.assertEqual(sum(x["free_ns"] for x in result), 20)

    def test_overlap_is_ambiguous_and_does_not_double_count(self):
        tracks = {"COMM_NOT_OVERLAP_COMP": [(1, 9)]}
        result = windows.summarize(
            [(1, 1, 4, 8)], [(5, 7, "O")], [], tracks, [], [(1, 9)], 0, 10, 0, {}
        )
        self.assertEqual(sum(x["exposed_ns"] for x in result), 8)
        self.assertEqual(
            [x["kind"] for x in result],
            ["outside", "forward", "backward", "ambiguous", "backward", "outside"],
        )
        self.assertEqual(sum(x["unclassified_ns"] for x in result), 2)

    def test_same_group_is_still_distinct_instances(self):
        ops = [
            fsdp.Op(1, 7, "a", "all_gather"),
            fsdp.Op(2, 8, "a", "all_gather"),
            fsdp.Op(3, 5, "b", "other"),
        ]
        spans, partners = exposure.split_exposure(ops, [(0, 9)], 0, 9)
        self.assertEqual(sum(b - a for a, b in spans["shared"]), 5)
        self.assertEqual(sum(partners[0].values()), 5)
        self.assertEqual(partners[0][(("a", "all_gather"), ("b", "other"))], 2)
