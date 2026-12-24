"""Counterexamples for decisions inferred from one device window."""

import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fsdp_profile import memory, tuning


def sample(comm=21, free=2, **extra):
    times = dict(compute=100 - comm - free, uncovered_communication=comm, free=free)
    return dict(metrics={k: dict(seconds=v) for k, v in times.items()}, **extra)


def ag(module, side="forward", gap=10000, tail=4000, **extra):
    return dict(kind="AG", module=module, prefetch=side, copy_gap_ns=gap,
                exclusive_ns=9000, exclusive_tail_ns=tail, **extra)


def decision(section, feature):
    return next(state for name, state, _ in section["features"] if name == feature)


class TuningTests(unittest.TestCase):
    def test_reassess_one_window(self):
        for comm, free, ctx, expected in [
            (20, 2.99, {}, None), (10, 3, {}, "host"), (20.01, 3, {}, "comm"),
            (21, 22, {}, "host"), (48, 3, {"compute_limited": True}, "compute"),
            (48, 3, {"compute_limited": True, "oom": True}, "memory"),
            (1, 1, {"memory_limited": True}, "memory"),
        ]:
            with self.subTest(comm=comm, free=free, ctx=ctx):
                report = sample(comm, free, tuning={"primary": "old"})
                self.assertEqual(tuning.assess(report, ctx)["primary"], expected)
        self.assertIsNone(tuning.assess({})["primary"])
        self.assertEqual(tuning.assess(sample(10))["metrics"]["uncovered_communication"]["status"], "good")

    def test_step_summary_and_cluster_do_not_average_percentages(self):
        rows = [dict(rank=1, duration_s=90, compute=90, uncovered_communication=0, free=0),
                dict(rank=2, duration_s=10, compute=0, uncovered_communication=10, free=0)]
        summary = dict(source_kind="step_summary", baseline=dict(rows=rows), candidate=dict(rows=rows[1:]))
        self.assertEqual(tuning.assess(summary)["metrics"]["compute"]["pct"], 90)
        cluster = tuning.assess(dict(rank_comparison=dict(rows=rows)))
        self.assertEqual(cluster["metrics"]["compute"]["pct"], 100)
        self.assertIsNone(cluster["primary"])

    def test_prefetch_pairs_are_directional_and_complete(self):
        events = [ag("A"), ag("A", gap=0), ag("B", gap=9999), ag("C", gap=10001),
                  ag("D", gap=None), ag("E", tail=0), ag(None), ag("F", clipped=True),
                  ag("G", "backward"), dict(ag("H"), kind="RS")]
        pf = tuning.prefetch(dict(fsdp2=dict(events=events)))
        f = pf["forward"]
        self.assertEqual((f["count"], f["pairs"], f["close"], f["close_modules"]), (6, 5, 3, 2))
        self.assertAlmostEqual(f["tail_s"], .000012)
        self.assertEqual(pf["backward"]["close"], 1)

    def test_prefetch_depth_headroom_and_direction(self):
        for side in ("forward", "backward"):
            events = [ag(name, side) for name in ("block.1", "block.2", "block.3")]
            report = sample(fsdp2=dict(events=events))
            key = side + "_depth"
            ctx = {key: 1, "backend": "mindspeed", "free_memory_ok": True}
            def result(options):
                return tuning.assess(report, options)["areas"]["comm"]
            self.assertEqual(result(ctx)["setting"], "--parallel.num_to_" + side + "_prefetch 2")
            self.assertEqual(result(dict(ctx, backend="torchturbo"))["setting"],
                             "--tt_" + side + "_prefetch_depth 2")
            self.assertIsNone(result(dict(ctx, backend="other"))["setting"])
            for change in ({key: 0}, {key: 2}, {"oom": True}, {"free_memory_ok": False},
                           {"memory_limited": True}):
                self.assertIsNone(result({**ctx, **change})["action"])
            self.assertIsNone(result({})["action"])
            self.assertIsNone(tuning.assess(sample(20, fsdp2=report["fsdp2"]), ctx)["areas"]["comm"]["action"])
            for row in events:
                row["copy_gap_ns"] = 10001
            self.assertIsNone(result(ctx)["action"])

    def test_legacy_combinations_never_prove_per_call_exclusivity(self):
        op = dict(group="g", op="hcom_allReduce")
        other = dict(group="g", op="hcom_allGather")
        report = sample(attribution=dict(buckets=[dict(seconds=9, members=[op, other]),
                                                  dict(seconds=2, members=[op])]))
        rows = tuning.assess(report)["communications"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["combination_s"], 2)
        self.assertNotIn("only_s", rows[0])
        self.assertEqual(rows[0]["role"], "unknown")

    def test_ep_requires_confirmed_exchange_and_compatible_settings(self):
        pair = dict(group="g", op="hcom_allToAllV")
        bucket = dict(pair, only_s=2, elements=42, route_prior_count=10)
        report = sample(communication=dict(buckets=[bucket]))
        mapping = dict(pair, elements=42, label="专家分发", kind="ep")
        self.assertEqual(tuning.assess(report)["communications"][0]["role"], "candidate")
        for key, prereq, option in [("mc2", "ep_gemm_heavy", "mc2"),
                                    ("fused_dispatcher", "ep_fragmented", "fused")]:
            ctx = dict(backend="mindspeed", business=[mapping], features={key: False},
                       expert_imbalance=False, **{prereq: True})
            def result(options):
                return tuning.assess(report, options)["areas"]["comm"]
            self.assertEqual(result(ctx)["setting"], "--parallel.ep_dispatcher " + option)
            self.assertIsNone(result(dict(ctx, backend="torchturbo"))["setting"])
            for change in ({"features": {}}, {"features": {key: True}}, {"business": []},
                           {"business": [dict(mapping, elements=43)]}, {"expert_imbalance": True},
                           {"business": [dict(mapping, kind="route")]}, {prereq: False}):
                self.assertIsNone(result({**ctx, **change})["action"])
            bucket["only_s"] = 0
            self.assertIsNone(result(ctx)["action"])
            bucket["only_s"] = 2

    def test_compute_hotspot_is_not_proof(self):
        name = "aclnnSort_Example_AiCPU"
        ops = [dict(name=n, count=3, union_s=s, sum_s=s) for n, s in
               [("hcom_allGather", 80), ("DenseAttentionExample", 40), (name, 7)]]
        report = sample(4, workload=dict(operators=ops))
        base = tuning.assess(report)
        self.assertIsNone(base["primary"])
        self.assertEqual(base["operators"][0]["name"], "DenseAttentionExample")
        self.assertIsNone(base["areas"]["compute"]["action"])
        with self.assertRaises(ValueError):
            tuning.assess(report, dict(op_verified="hcom_allGather"))
        ctx = dict(op_verified=name, bounded_sort=True)
        self.assertIn("FP32", tuning.assess(report, ctx)["areas"]["compute"]["action"])
        for options in (dict(op_verified=name), dict(bounded_sort=True), dict(ctx, compute_limited=False)):
            self.assertIsNone(tuning.assess(report, options)["areas"]["compute"]["action"])

    def test_probe_is_not_a_measured_host_cause(self):
        report = sample(10, 25, workload=dict(apis=[dict(name="ProfilerStep#3", free_s=25),
                                                        dict(name="OpLaunch", free_s=5)]))
        check = tuning.assess(report)["areas"]["host"]["check"]
        self.assertIn("OpLaunch", check)
        self.assertNotIn("ProfilerStep", check)
        ctx = dict(host_verified_api="OpLaunch", host_probe="registration",
                   host_region="load_registry", ops_cached=False)
        result = tuning.assess(report, ctx)["areas"]["host"]
        self.assertIn("load_registry", result["check"])
        self.assertIsNone(result["action"])

    def test_aggregate_business_without_counting_concurrent_time(self):
        payload = dict(group="expert", op="hcom_allGather", count=9, elements=42, only_s=3,
                       uncovered_s=15, dtype="INT64")
        rows = [dict(payload, context_kind=k, phase_only_s={k: 3}) for k in ("forward","backward")]
        rows.append(dict(payload, elements=7, only_s=2))
        ctx = dict(business=[dict(group="expert", op="hcom_allGather", elements=42,
                                  label="Token counts", kind="route")])
        result = tuning.assess(sample(25, communication=dict(buckets=rows)), ctx)
        x, y = result["business"]
        self.assertEqual((x["count"],x["only_s"],y["role"]),(18,6,"unknown"))
        self.assertEqual(x["phase_only_s"], {"forward":3, "backward":3})
        self.assertIn("32.00%", result["summary"])

    def test_setting_depends_on_backend_and_effective_feature(self):
        ctx = dict(op_verified="RmsNorm", features={"rmsnorm":False})
        ops = [dict(name="RmsNorm", count=6, union_s=2)]
        self.assertEqual(tuning.compute(dict(ctx, backend="mindspeed"), ops)["setting"],
                         "--optimization.use_fused_rmsnorm true")
        self.assertIsNone(tuning.compute(dict(ctx, backend="other"), ops)["setting"])

    def test_compute_switches_follow_the_verified_path(self):
        for name, key in [("Softmax", "flash_attention"), ("Rsqrt", "rmsnorm"),
                          ("Rotary", "rope"), ("SparseIndex", "model_fusion"),
                          ("GEMM", "grouped_matmul")]:
            ops = [dict(name=name, union_s=.5)]
            ctx = dict(op_verified=name, ep_fragmented=True, expert_imbalance=False)
            self.assertIsNone(tuning.compute(ctx, ops)["action"])
            self.assertIsNone(tuning.compute(dict(ctx, features={key: True}), ops)["action"])
            self.assertTrue(tuning.compute(dict(ctx, features={key: False}), ops)["action"])
        for name in ("MegaMoe", "GroupedMatmul"):
            ctx = dict(op_verified=name, features={"grouped_matmul": False}, ep_fragmented=True)
            self.assertIsNone(tuning.compute(ctx, [dict(name=name, union_s=5)])["action"])

    def test_host_needs_free_and_a_verified_cause(self):
        api = dict(name="Register", free_s=.04)
        def host(free=4, **ctx):
            report = sample(2, free, workload=dict(apis=[api]))
            return tuning.assess(report, ctx)["areas"]["host"]
        self.assertIsNone(host()["action"])
        cfg = dict(task_queue=1, launch_blocking=False, queue_starved=True)
        self.assertEqual(host(**cfg)["setting"], "TASK_QUEUE_ENABLE=2")
        for change in (dict(task_queue=2), dict(queue_starved=False), dict(launch_blocking=True)):
            self.assertIsNone(host(**{**cfg, **change})["action"])
        self.assertIsNone(host(2, **cfg)["action"])
        self.assertIn("NUMA", host(cpu_affinity=False, cpu_contention=True)["action"])
        self.assertIsNone(host(cpu_affinity=False)["action"])
        cfg = dict(host_cause="registration", host_verified_api="Register")
        self.assertIn("缓存", host(**cfg, ops_cached=False)["action"])
        self.assertIsNone(host(**cfg, ops_cached=True)["action"])
        for cause in ("sync", "small_ops"):
            self.assertIn("Register", host(host_cause=cause, host_verified_api="Register")["action"])
        api["free_s"] = 0
        with self.assertRaises(ValueError):
            host(**cfg)

    def test_memory_actions_require_a_limit_and_matching_source(self):
        for src, key in [("activation", "recompute"), ("experts", "ep_fsdp"), ("optimizer", "swap")]:
            ctx = dict(memory_source=src, features={key: False})
            self.assertIsNone(tuning.memory(ctx)["action"])
            self.assertTrue(tuning.memory(dict(ctx, memory_limited=True))["action"])
            self.assertIsNone(tuning.memory(dict(ctx, oom=True, features={key: True}))["action"])
        ctx = dict(oom=True, memory_source="logits", backend="mindspeed", features={"chunk_loss": False})
        self.assertIsNone(tuning.memory(dict(ctx, stage="sft"))["action"])
        self.assertIn("chunk_loss", tuning.memory(dict(ctx, stage="pt"))["setting"])
        offload = dict(memory_limited=True, memory_source="activation", features={"async_offload": False})
        self.assertIsNone(tuning.memory(offload)["action"])
        offload["features"]["recompute"] = True
        self.assertIn("卸载", tuning.memory(offload)["action"])
        self.assertEqual(decision(tuning.memory(offload), "激活重计算"), "复核范围")

    def test_repeated_same_module_is_insufficient(self):
        for events in ([ag("A")], [ag("A"), ag("A")]):
            report = sample(fsdp2=dict(events=events))
            ctx = dict(forward_depth=1, backend="mindspeed", free_memory_ok=True)
            self.assertIsNone(tuning.assess(report, ctx)["areas"]["comm"]["action"])

    def test_grouped_gemm_requires_known_expert_balance(self):
        ctx = dict(op_verified="GEMM", features={"grouped_matmul": False}, ep_fragmented=True)
        ops = [dict(name="GEMM", union_s=5)]
        self.assertIsNone(tuning.compute(ctx, ops)["action"])
        self.assertIsNone(tuning.compute(dict(ctx, expert_imbalance=True), ops)["action"])
        self.assertTrue(tuning.compute(dict(ctx, expert_imbalance=False), ops)["action"])


class ComponentMemoryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.csv = self.folder / "memory_record.csv"
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)

    def collect(self):
        return memory.collect(self.db, {7: "Runtime"}, self.folder, 1, 1000, 2000)

    def test_window_device_and_component_peaks_are_independent(self):
        self.csv.write_text(
            "Timestamp(us),Device,Component,Total Allocated(MiB),Total Reserved(MiB)\n"
            "0.999,1,Runtime,80,80\n1.000,npu:1,Runtime,6,7\n"
            "1.999,NPU 1,Runtime,3,8\n2.000,1,Runtime,81,81\n"
            "1.100,0,Runtime,90,90\n1.500,1,PTA,N/A,5\n"
            "1.001,1,Runtime,-1,42\n1.100,1,Runtime,NaN,97\n", encoding="utf-8-sig")
        result = self.collect()
        rows = {row["component"]: row for row in result["peaks"]}
        self.assertEqual(set(rows), {"Runtime", "PTA"})
        rt = rows["Runtime"]
        self.assertEqual((rt["samples"], rt["allocated"], rt["reserved"], rt["unit"]), (2, 6, 8, "MiB"))
        self.assertEqual(rt["allocated_at_s"], 0)
        self.assertAlmostEqual(rt["reserved_at_s"], 999e-9, places=12)
        self.assertIsNone(rows["PTA"]["allocated"])
        assessed = tuning.assess(sample(1, memory=result))
        self.assertIsNone(assessed["primary"])
        self.assertEqual(assessed["areas"]["memory"]["state"], "仅有组件采样")

    def test_invalid_component_and_contradictory_counters(self):
        for bad in ("1.700,1,,9,10", "1.700,1,Runtime,77,20"):
            with self.subTest(row=bad):
                self.csv.write_text(
                    "Timestamp(us),Device,Component,Total Allocated(MiB),Total Reserved(MiB)\n"
                    + bad + "\n", encoding="utf-8")
                self.assertEqual(self.collect()["peaks"], [])

    def test_ambiguous_csv_units_do_not_suppress_db_observations(self):
        self.csv.write_text(
            "Timestamp(us),Device,Component,Total Allocated(MB),Total Reserved(B)\n"
            "1,1,Runtime,3,7\n", encoding="utf-8")
        self.db.execute("CREATE TABLE NPU_OP_MEM(timestampNs,component,deviceId,totalAllocate,totalReserve)")
        self.db.executemany("INSERT INTO NPU_OP_MEM VALUES (?,?,?,?,?)",
                            [(999, 7, 1, 5, 7), (1000, 7, 1, 2, 3),
                             (1500, 7, 2, 8, 9), (2000, 7, 1, 9, 10)])
        result = self.collect()
        self.assertTrue(result["notes"])
        self.assertEqual(len(result["peaks"]), 1)
        row = result["peaks"][0]
        self.assertEqual((row["component"], row["unit"], row["samples"], row["allocated"]),
                         ("Runtime", "B", 1, 2))


if __name__ == "__main__":
    unittest.main()
