"""No training stack or accelerator needed for these public workflows."""

import gzip
import json
import subprocess
import sys
import tempfile
import unittest
from io import StringIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import make_demo
import render_report
import trace_markers
from fsdp_profile.trace_stream import Reader

SKILL = Path(__file__).resolve().parents[1]


def event(name, a, b, pid=10, tid=3):
    return dict(name=name, ts=a, dur=b - a, pid=pid, tid=tid, ph="X")


class ChromeTrace(unittest.TestCase):
    def test_stream_boundaries_and_top_level_metadata(self):
        events = [event('FSDP::all_gather (模块"1)', 1, 3), event("FSDP::pre_forward", 4, 5)]
        wrapped = '{"a":-5.15e-4,"traceEvents":' + json.dumps(events) + ',"b":12345,"c":{"a":[]}}'
        for size in range(1, 90):
            self.assertEqual(list(Reader(StringIO(wrapped), size).events()), events)
            self.assertEqual(list(Reader(StringIO(json.dumps(events)), size).events()), events)
        for bad in (
            '{"traceEvents":[{}],"traceEvents":[{}]}',
            "[{},]",
            "[{}] []",
            '{"traceEvents":[{}],}',
            '{"traceEvents":[{}]',
            '{"meta":1}',
            "[]",
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                list(Reader(StringIO(bad), 2).events())

    def test_each_truncation_and_oversized_event(self):
        data = json.dumps({"traceEvents": [event("FSDP::pre_forward", 0, 1)], "more": 1234})
        for i in range(len(data)):
            with self.assertRaises(ValueError):
                list(Reader(StringIO(data[:i]), 7).events())
        with self.assertRaises(ValueError):
            list(Reader(StringIO(data), 3, max_item=18).events())

    def test_clip_repeated_markers_and_distinguish_copy_out(self):
        data = [
            event("ProfilerStep#8", 10, 40),
            event("FSDP::all_gather (layers.1) [pg=4]", 0, 20),
            event("FSDP::all_gather (layers.1) [pg=4]", 15, 25),
            event("FSDP::all_gather_copy_out (layers.1)", 29, 45),
            event("FSDP::backward_prefetch for layers.1", 21, 36),
            event("FSDP::post_backward_reduce", 1, 2),
            event("hcom_allGather__1", 10, 40),
        ]
        report = trace_markers.trace_report(data, step=8)
        self.assertNotIn("metrics", report)
        records = report["fsdp2"]["host_markers"]
        self.assertEqual(len(records), 3)
        self.assertEqual(records[0]["mesh_size"], 4)
        self.assertEqual(records[0]["count"], 2)
        self.assertEqual(records[0]["sum_s"], 20e-6)
        self.assertEqual(records[0]["union_s"], 15e-6)
        self.assertIn("仅有框架标记", render_report.render(report))
        self.assertIn("Step 8", render_report.render(report))

    def test_multiple_processes_and_ambiguous_step(self):
        data = [event("FSDP::pre_forward (l)", 10, 20, p) for p in (4, 5)]
        with self.assertRaisesRegex(ValueError, "Multiple host"):
            trace_markers.trace_report(data)
        r = trace_markers.trace_report(data, pid=4)
        self.assertEqual(r["pid"], "4")
        with self.assertRaises(ValueError):
            trace_markers.trace_report(
                data + [event("ProfilerStep#1", 10, 20, 4)] * 2, pid=4, step=1
            )

    def test_unlabelled_compute_does_not_become_official(self):
        e = [event("Computing", 1, 5), event("Free", 5, 6)]
        with self.assertRaisesRegex(ValueError, "Overlap Analysis"):
            trace_markers.trace_report(e, overlap_pid=10)
        with self.assertRaisesRegex(ValueError, "supported"):
            trace_markers.trace_report(e)

    def test_explicit_ascend_thread(self):
        e = [
            dict(name="thread_name", pid=10, tid=3, ph="M", args={"name": "Overlap Analysis"}),
            event("Computing", 0, 6),
            event("Communication", 4, 8),
            event("Communication(Not Overlapped)", 6, 8),
            event("Free", 8, 10),
            event("Computing", 0, 10, tid=2),
            event("Computing", 0, 10, pid=11),
        ]
        r = trace_markers.trace_report(e, overlap_pid="10", start_us=5, end_us=9)
        self.assertEqual(r["metrics"]["uncovered_communication"]["percent"], 50)
        self.assertEqual(r["metrics"]["overlap_seconds"], 0.000001)
        self.assertIn("Overlap PID 10", render_report.render(r))

    def test_official_trace_missing_a_category(self):
        events = [
            dict(name="process_name", pid=10, ph="M", args={"name": "Overlap Analysis"}),
            event("Computing", 0, 10),
        ]
        with self.assertRaisesRegex(ValueError, "four explicit tracks"):
            trace_markers.trace_report(events, overlap_pid=10)

    def test_unsupported_input(self):
        for e in (
            [event("FSDP::all_gather", 10, 9)],
            [dict(ph="B", name="FSDP::all_gather")],
            [event("FSDP::unrelated", 10, 12)],
        ):
            with self.assertRaises(ValueError):
                trace_markers.trace_report(e)


class Workflow(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cwd = Path(tmp.name)
        self.demo = self.cwd / "demo with space"
        make_demo.build(self.demo)

    def run_script(self, name, *args, fail=False):
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                str(Path(__file__).resolve().parents[1] / "scripts" / name),
                *map(str, args),
            ],
            capture_output=True,
            text=True,
            cwd=self.cwd,
        )
        self.assertEqual(result.returncode, 2 if fail else 0, result.stderr)
        if fail:
            self.assertNotIn("Traceback", result.stderr)
            self.assertEqual(result.stdout, "")
        return result.stdout

    def test_cli_all_routes_and_renderers(self):
        a = self.demo / "A"
        inventory = json.loads(self.run_script("analyze_profile.py", a, "--inspect"))
        self.assertEqual(len(inventory["exports"]), 2)
        for name, args, key in [
            (
                "analyze_profile.py",
                [
                    a,
                    "--rank",
                    0,
                    "--step",
                    7,
                    "--layer-map",
                    self.demo / "layers-step7.json",
                    "--group-map",
                    self.demo / "groups.json",
                ],
                "fsdp2",
            ),
            ("analyze_profile.py", [a, "--cluster", "--step", 7], "rank_comparison"),
            (
                "step_summary.py",
                [a, "--rank", 0, "--steps", 7, 8, 9, "--candidate", self.demo / "B"],
                "paired_median_delta",
            ),
            ("trace_markers.py", [self.demo / "host.json.gz", "--step", 7], "fsdp2"),
        ]:
            result = self.run_script(name, *args)
            self.assertIn(key, json.loads(result))
            dest = self.cwd / "result.json"
            dest.write_text(result)
            rendered = self.run_script("render_report.py", dest, "--standalone")
            self.assertTrue(rendered.startswith("<!doctype html>"))
            self.assertNotIn("<script", rendered)
            self.assertNotIn("#ROOT", rendered)
            self.assertNotIn(str(self.cwd), rendered)
            self.assertIn("</html>", rendered)

    def test_wrong_mode_and_invalid_map_fail_cleanly(self):
        root = self.demo / "A"
        for args in (
            ["--rank", 0, "--step", 7, "--start", "0"],
            ["--step", 7],
            ["--cluster", "--step", 7, "--rank", 1],
            ["--rank", 0, "--step", 7, "--layer-map", "missing.json"],
            ["--rank", 0, "--step", 7, "--group-map", self.demo / "layers-step7.json"],
        ):
            self.run_script("analyze_profile.py", root, *args, fail=True)
        self.run_script("step_summary.py", root, "--rank", 0, "--steps", 7, 7, fail=True)

    def test_truncated_json_or_gzip_rejected(self):
        file = self.cwd / "trace.json"
        payload = json.dumps([event("FSDP::all_gather", 1, 3)]).encode()
        file.write_bytes(payload[:-1])
        self.run_script("trace_markers.py", file, fail=True)
        gz = self.cwd / "trace.json.gz"
        gz.write_bytes(gzip.compress(payload)[:-3])
        self.run_script("trace_markers.py", gz, fail=True)
        file.write_text('{"traceEvents":[{"ph":"X","name":"FSDP::pre_forward","ts":NaN}]}')
        self.run_script("trace_markers.py", file, fail=True)

    def test_refuse_demo_overwrite(self):
        with self.assertRaises(FileExistsError):
            make_demo.build(self.demo)
