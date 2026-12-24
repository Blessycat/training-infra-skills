import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from fsdp_profile.runtime import load_context


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "facts.json"
        self.identity = dict(rank=1, step=4, start_ns=9007199254740993, end_ns=9007199254741993)
        self.base = dict(self.identity, provenance="PRIVATE SOURCE")
        self.report = dict(rank=1, window={k: v for k, v in self.identity.items() if k != "rank"})
        self.pair = dict(group="group_name_2", op="hcom_allGather")
        self.row = dict(self.pair, label="专家路由", kind="route", evidence="PRIVATE CALLSITE")
        self.report["communication"] = dict(buckets=[
            dict(self.pair, elements=384, dtype="INT32"),
            dict(self.pair, elements=512, dtype="BF16"),
        ])

    def parse(self, data):
        self.path.write_text(json.dumps(data), encoding="utf-8")
        return load_context(self.path, self.report)

    def test_optional_and_redacted(self):
        self.assertEqual(load_context(None, self.report), {})
        self.assertEqual(self.parse(self.base), self.identity)
        data = dict(self.identity, evidence="PRIVATE", backend="mindspeed", features={"rope": False},
                    bounded_sort=True, ops_cached=False, task_queue=0, host_verified_api="sync",
                    mfu_pct=50.4, memory_peak_gib=33, capacity_gib=64, forward_depth=0,
                    business=[dict(self.row, elements=384, dtype="INT32")])
        public = self.parse(data)
        self.assertNotIn("PRIVATE", json.dumps(public))
        self.assertEqual(public["features"], {"rope": False})
        self.assertEqual(public["business"][0]["label"], "专家路由")
        self.assertFalse(public["ops_cached"])
        self.assertNotIn("sp", public)

    def test_identity_required_even_with_same_step(self):
        for key in self.identity:
            with self.subTest(key=key):
                for change in (self.base[key] + 1, str(self.base[key]), True):
                    with self.assertRaises(ValueError):
                        self.parse({**self.base, key: change})
                with self.assertRaises(ValueError):
                    self.parse({k: v for k, v in self.base.items() if k != key})

    def test_subwindow_and_legacy_step(self):
        self.report["window"]["step"] = None
        data = dict(self.base)
        del data["step"]
        self.assertNotIn("step", self.parse(data))
        with self.assertRaises(ValueError):
            self.parse(self.base)
        self.report["window"] = {"step": 4}
        self.assertEqual(self.parse(dict(rank=1, step=4, evidence="trace")), dict(rank=1, step=4))
        self.report["window"] = {}
        with self.assertRaises(ValueError):
            self.parse(self.base)

    def test_invalid_data(self):
        cases = [
            [], self.identity, dict(self.base, provenance=" "), dict(self.base, extra=True),
            dict(self.base, features={"flash_attention": 1}), dict(self.base, features={"fa": True}),
            dict(self.base, task_queue=3), dict(self.base, task_queue=False),
            dict(self.base, cpu_contention="yes"), dict(self.base, world_size=1),
            dict(self.base, world_size=2, sp=4), dict(self.base, ep=0), dict(self.base, cp=1.0),
            dict(self.base, mfu_pct=101), dict(self.base, memory_peak_gib=-1),
            dict(self.base, memory_peak_gib=64, reserved_peak_gib=32),
            dict(self.base, stable_step_ms=0), dict(self.base, tokens_per_s=float("nan")),
            dict(self.base, memory_peak_gib=float("inf")), dict(self.base, capacity_gib=True),
            dict(self.base, host_cause="unknown"), dict(self.base, backend=[]),
            dict(self.base, host_verified_api=""), dict(self.base, bounded_sort=1),
        ]
        for data in cases:
            with self.subTest(data=data), self.assertRaises(ValueError):
                self.parse(data)
        self.path.write_text('{"step": 4, "step": 4}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            load_context(self.path, self.report)

    def test_business_selectors(self):
        one, two = dict(self.row, elements=384), dict(self.row, elements=512)
        self.assertEqual(len(self.parse(dict(self.base, business=[one, two]))["business"]), 2)
        for rows in ([one, self.row], [one, one], [dict(one, dtype="BF16")],
                     [dict(one, evidence="")], [dict(one, group="absent")],
                     [dict(one, op="absent")], [dict(one, kind="guess")],
                     [dict(one, elements=True)], [dict(one, dtype=123)], {}):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.parse(dict(self.base, business=rows))

    def test_legacy_groups_and_missing_dtype(self):
        self.report["communication_groups"] = [
            {"group": self.pair["group"], "operations": [{"name": self.pair["op"]}]}]
        data = dict(self.base, business=[dict(self.row, elements=384, dtype="INT32")])
        self.report["communication"]["buckets"] = [dict(self.pair, elements=384, dtype=None)]
        self.assertEqual(self.parse(data)["business"][0]["elements"], 384)
        del self.report["communication"]
        self.assertEqual(self.parse(data)["business"][0]["dtype"], "INT32")


if __name__ == "__main__":
    unittest.main()
